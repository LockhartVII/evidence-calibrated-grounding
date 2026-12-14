import math
import os
from collections import OrderedDict, defaultdict
from glob import glob
from typing import Dict, List, Optional

import nncore
import cv2
import torch
import torchvision.transforms.functional as TVF
from nncore.dataset import DATASETS, Dataset
from nncore.ops import temporal_iou

try:
    from .eval import vtg_eval
except ImportError:
    from eval import vtg_eval


def _pad_boundaries(batch_boundaries: List[torch.Tensor], pad_value=float("inf")) -> torch.Tensor:
    max_n = max(v.size(0) for v in batch_boundaries)
    out = batch_boundaries[0].new_full((len(batch_boundaries), max_n, 2), pad_value)
    for i, bnd in enumerate(batch_boundaries):
        out[i, : bnd.size(0), :] = bnd
    return out


@DATASETS.register()
class GroundingOnline(Dataset):
    def __init__(
        self,
        label_path,
        video_root,
        min_video_len=-1,
        max_video_len=-1,
        fps=1,
        unit=0.1,
        group_by_video=False,
        max_queries_per_video=0,
        sampling_mode="legacy",
        train_window_mode="random",
        raw_sample_stride=8,
        raw_window_num_frames=2048,
        overlap_thresh=0.5,
        window_overlap_ratio=0.25,
        max_window_trials=50,
        decode_in_dataloader=False,
        image_size=224,
        frames_per_window=4,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ):
        super().__init__()
        assert fps is not None
        self.label_path = label_path
        self.video_root = video_root
        self.fps = fps
        self.unit = unit
        self.min_video_len = min_video_len
        self.max_video_len = max_video_len
        self.group_by_video = group_by_video
        self.max_queries_per_video = max_queries_per_video
        self.sampling_mode = sampling_mode
        self.train_window_mode = train_window_mode
        self.raw_sample_stride = int(raw_sample_stride)
        self.raw_window_num_frames = int(raw_window_num_frames)
        self.overlap_thresh = float(overlap_thresh)
        self.window_overlap_ratio = float(window_overlap_ratio)
        self.max_window_trials = int(max_window_trials)
        self.decode_in_dataloader = bool(decode_in_dataloader)
        self.image_size = int(image_size)
        self.frames_per_window = int(frames_per_window)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self._decord = None
        if self.decode_in_dataloader:
            try:
                import decord  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "decode_in_dataloader=True requires decord in the training environment."
                ) from exc
            self._decord = decord

        label = nncore.load(label_path)
        flat_label = []
        for anno in label:
            if min_video_len > 0 and float(anno["duration"]) < min_video_len:
                continue
            if max_video_len > 0 and float(anno["duration"]) > max_video_len:
                continue
            if "tacos" in label_path:
                anno["vid"] = f"{anno['vid']}-cam-002"
            flat_label.append(anno)

        self.flat_label = flat_label
        self.video_index = self._index_video_files(video_root)
        self.video_meta: Dict[str, Dict[str, float]] = {}

        if self.sampling_mode == "fixed_window":
            self.window_size = self.raw_window_num_frames // self.raw_sample_stride
            self.window_stride = max(1, int(round(self.window_size * (1 - self.window_overlap_ratio))))
            self.grouped_label = self._group_labels_by_video(flat_label)
            if group_by_video and self.train_window_mode == "sliding_group":
                self.label = self._build_fixed_window_train_groups()
            else:
                self.label = self._build_fixed_window_labels() if not group_by_video else self.grouped_label
        else:
            self.grouped_label = self._group_labels_by_video(flat_label)
            self.label = self.grouped_label if group_by_video else flat_label

    def _group_labels_by_video(self, labels):
        grouped = OrderedDict()
        for anno in labels:
            grouped.setdefault(anno["vid"], []).append(anno)

        samples = []
        for vid, annos in grouped.items():
            if self.max_queries_per_video is not None and self.max_queries_per_video > 0:
                for st in range(0, len(annos), self.max_queries_per_video):
                    samples.append(annos[st : st + self.max_queries_per_video])
            else:
                samples.append(annos)
        return samples

    def _group_all_labels_by_video(self, labels):
        grouped = OrderedDict()
        for anno in labels:
            grouped.setdefault(anno["vid"], []).append(anno)
        return list(grouped.values())

    def _get_video_meta(self, vid: str) -> Dict[str, float]:
        if vid in self.video_meta:
            return self.video_meta[vid]
        if vid not in self.video_index:
            raise FileNotFoundError(f"Video file for vid={vid} not found under {self.video_root}")
        cap = cv2.VideoCapture(self.video_index[vid])
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video metadata for vid={vid}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if fps <= 0:
            fps = 30.0
        if total_frames <= 0:
            duration = 0.0
            for anno in self.flat_label:
                if anno["vid"] == vid:
                    duration = float(anno["duration"])
                    break
            total_frames = max(1, int(round(fps * duration)))
        self.video_meta[vid] = {"fps": fps, "total_frames": total_frames}
        return self.video_meta[vid]

    def _window_overlap_ratio(self, start_sec: float, end_sec: float, gt_start: float, gt_end: float) -> float:
        inter = max(0.0, min(end_sec, gt_end) - max(start_sec, gt_start))
        gt_len = max(1e-6, gt_end - gt_start)
        return inter / gt_len

    def _sampled_points_count(self, total_frames: int, start_frame: int) -> int:
        end_frame = min(total_frames, start_frame + self.raw_window_num_frames)
        if start_frame >= end_frame:
            return 1
        return max(1, int(math.ceil((end_frame - start_frame) / self.raw_sample_stride)))

    def _window_payload(self, sample, start_frame: int, window_id: Optional[int] = None):
        vid = sample["vid"]
        meta = self._get_video_meta(vid)
        fps = meta["fps"]
        total_frames = meta["total_frames"]
        valid_points = self._sampled_points_count(total_frames, start_frame)
        valid_chunks = max(1, int(math.ceil(valid_points / self.frames_per_window)))
        start_sec = start_frame / fps
        end_frame = min(total_frames, start_frame + self.raw_window_num_frames)
        window_duration = max(1, end_frame - start_frame) / fps
        out = {
            "query": sample.get("query", sample.get("title", "")),
            "video_path": self.video_index[vid],
            "duration": float(window_duration),
            "label": sample,
            "video_fps": float(fps),
            "window_start_frame": int(start_frame),
            "window_start_sec": float(start_sec),
            "window_valid_chunks": int(valid_chunks),
            "window_num_points": int(self.window_size),
            "raw_sample_stride": int(self.raw_sample_stride),
        }
        if window_id is not None:
            out["window_id"] = int(window_id)
        if "relevant_windows" in sample:
            gt = self._bind_boundary(sample)
            gt[:, 0] = (gt[:, 0] - start_sec).clamp(min=0, max=float(window_duration))
            gt[:, 1] = (gt[:, 1] - start_sec).clamp(min=0, max=float(window_duration))
            out["boundary"] = gt
        return out

    def _build_fixed_window_labels(self):
        samples = []
        for sample_group in self.grouped_label:
            vid = sample_group[0]["vid"]
            meta = self._get_video_meta(vid)
            total_frames = meta["total_frames"]
            max_start_frame = max(0, total_frames - self.raw_window_num_frames)
            starts = [0]
            if max_start_frame > 0:
                raw_stride = self.window_stride * self.raw_sample_stride
                starts = list(range(0, max_start_frame + 1, raw_stride))
                if starts[-1] != max_start_frame:
                    starts.append(max_start_frame)
            for anno in sample_group:
                for window_id, start_idx in enumerate(starts):
                    start_frame = start_idx
                    samples.append(self._window_payload(anno, start_frame, window_id=window_id))
        return samples

    def _fixed_window_starts_for_video(self, vid: str):
        meta = self._get_video_meta(vid)
        total_frames = meta["total_frames"]
        max_start_frame = max(0, total_frames - self.raw_window_num_frames)
        starts = [0]
        if max_start_frame > 0:
            raw_stride = self.window_stride * self.raw_sample_stride
            starts = list(range(0, max_start_frame + 1, raw_stride))
            if starts[-1] != max_start_frame:
                starts.append(max_start_frame)
        return starts

    def _build_fixed_window_train_groups(self):
        groups = []
        max_q = int(self.max_queries_per_video or 0)
        for sample_group in self._group_all_labels_by_video(self.flat_label):
            vid = sample_group[0]["vid"]
            meta = self._get_video_meta(vid)
            fps = meta["fps"]
            total_frames = meta["total_frames"]
            starts = self._fixed_window_starts_for_video(vid)
            window_samples = [[] for _ in starts]
            fallback = {}

            for sample in sample_group:
                gt_start, gt_end = sample["relevant_windows"][0]
                best_idx = 0
                best_ratio = -1.0
                matched = False
                for idx, start_frame in enumerate(starts):
                    start_sec = start_frame / fps
                    end_sec = min(total_frames, start_frame + self.raw_window_num_frames) / fps
                    ratio = self._window_overlap_ratio(start_sec, end_sec, float(gt_start), float(gt_end))
                    if ratio > best_ratio:
                        best_idx = idx
                        best_ratio = ratio
                    if ratio >= self.overlap_thresh:
                        window_samples[idx].append(sample)
                        matched = True
                if not matched:
                    fallback.setdefault(best_idx, []).append(sample)

            for idx, items in fallback.items():
                window_samples[idx].extend(items)

            for start_frame, items in zip(starts, window_samples):
                if not items:
                    continue
                if max_q > 0:
                    for st in range(0, len(items), max_q):
                        groups.append(
                            {
                                "samples": items[st : st + max_q],
                                "window_start_frame": int(start_frame),
                            }
                        )
                else:
                    groups.append({"samples": items, "window_start_frame": int(start_frame)})
        return groups

    def _transform_frames(self, frames: torch.Tensor) -> torch.Tensor:
        # Keep this identical to OnlineVideoPreprocessor._transform_frames.
        frames = frames.permute(0, 3, 1, 2).float() / 255.0
        frames = TVF.resize(frames, self.image_size, antialias=True)
        frames = TVF.center_crop(frames, [self.image_size, self.image_size])
        frames = (frames - self.mean.to(frames.device)) / self.std.to(frames.device)
        return frames

    @torch.no_grad()
    def _build_fixed_window_tensor(self, video_path: str, start_frame: int, num_points: int, raw_sample_stride: int) -> torch.Tensor:
        if self._decord is None:
            raise RuntimeError("decord is not initialized; set decode_in_dataloader=True")

        vr = self._decord.VideoReader(video_path, num_threads=1)
        total_frames = len(vr)
        if total_frames <= 0:
            raise RuntimeError(f"Decoded empty video: {video_path}")

        idx = start_frame + torch.arange(num_points, dtype=torch.long) * int(raw_sample_stride)
        idx = idx.clamp(0, total_frames - 1)
        sampled = vr.get_batch(idx.tolist())
        sampled = torch.from_numpy(sampled.asnumpy())
        sampled = self._transform_frames(sampled)

        rem = sampled.size(0) % self.frames_per_window
        if rem != 0:
            pad_n = self.frames_per_window - rem
            sampled = torch.cat([sampled, sampled[-1:].expand(pad_n, -1, -1, -1)], dim=0)

        sampled = sampled.view(-1, self.frames_per_window, 3, self.image_size, self.image_size)
        return sampled.permute(0, 2, 1, 3, 4).contiguous()

    def _index_video_files(self, root: str) -> Dict[str, str]:
        exts = ("*.mp4", "*.MP4", "*.mkv", "*.avi", "*.mov", "*.webm")
        files: List[str] = []
        for ext in exts:
            files.extend(glob(os.path.join(root, ext)))
        index = {}
        for path in files:
            stem = os.path.splitext(os.path.basename(path))[0]
            index[stem] = path
        return index

    def __len__(self):
        return len(self.label)

    def _bind_boundary(self, sample):
        boundary = torch.tensor(sample["relevant_windows"], dtype=torch.float32)
        boundary = boundary.clamp(min=0, max=float(sample["duration"]))

        # fix swapped boundaries
        inds = boundary[:, 1] - boundary[:, 0] < 0
        for idx in inds.nonzero()[:, 0]:
            boundary[idx] = boundary[idx].roll(1)

        # keep minimum segment size
        inds = boundary[:, 1] - boundary[:, 0] < 1 / self.fps
        for idx in inds.nonzero()[:, 0]:
            center = boundary[idx].sum() / 2
            center = center.clamp(min=0.5 / self.fps, max=float(sample["duration"]) - 0.5 / self.fps)
            boundary[idx, 0] = center - 0.5 / self.fps
            boundary[idx, 1] = center + 0.5 / self.fps
        return boundary

    def _sample_train_window(self, samples):
        vid = samples[0]["vid"]
        meta = self._get_video_meta(vid)
        fps = meta["fps"]
        total_frames = meta["total_frames"]
        max_start_frame = max(0, total_frames - self.raw_window_num_frames)
        max_start_index = max_start_frame // self.raw_sample_stride
        candidates = []
        best_valid = []
        for _ in range(self.max_window_trials):
            if max_start_index == 0:
                start_frame = 0
            else:
                start_idx = int(torch.randint(0, max_start_index + 1, (1,)).item())
                start_frame = start_idx * self.raw_sample_stride
            start_sec = start_frame / fps
            end_sec = min(total_frames, start_frame + self.raw_window_num_frames) / fps
            valid = []
            for sample in samples:
                gt_start, gt_end = sample["relevant_windows"][0]
                ratio = self._window_overlap_ratio(start_sec, end_sec, float(gt_start), float(gt_end))
                if ratio >= self.overlap_thresh:
                    valid.append(sample)
            if valid:
                return start_frame, valid
            candidates.append(start_frame)

        # Fallback: choose the start frame that yields the most valid queries or
        # the best possible overlap. Some long TACoS segments are longer than
        # half a window, so overlap_thresh=0.5 can be unreachable.
        best_start = 0
        best_count = -1
        best_score = -1.0
        best_overlap_samples = []

        def _clip_start(start_frame):
            start_frame = max(0, min(int(start_frame), max_start_frame))
            if self.raw_sample_stride > 1:
                start_frame = (start_frame // self.raw_sample_stride) * self.raw_sample_stride
            return max(0, min(start_frame, max_start_frame))

        probe_starts = set(candidates or [0])
        for sample in samples:
            gt_start, gt_end = sample["relevant_windows"][0]
            gt_start_frame = int(round(float(gt_start) * fps))
            gt_end_frame = int(round(float(gt_end) * fps))
            gt_center_frame = (gt_start_frame + gt_end_frame) // 2
            probe_starts.add(_clip_start(gt_center_frame - self.raw_window_num_frames // 2))
            probe_starts.add(_clip_start(gt_start_frame))
            probe_starts.add(_clip_start(gt_end_frame - self.raw_window_num_frames))

        for start_frame in probe_starts:
            start_sec = start_frame / fps
            end_sec = min(total_frames, start_frame + self.raw_window_num_frames) / fps
            valid = []
            score = 0.0
            overlap_samples = []
            for sample in samples:
                gt_start, gt_end = sample["relevant_windows"][0]
                ratio = self._window_overlap_ratio(start_sec, end_sec, float(gt_start), float(gt_end))
                if ratio >= self.overlap_thresh:
                    valid.append(sample)
                if ratio > score:
                    score = ratio
                    overlap_samples = [sample]
                elif ratio == score and ratio > 0:
                    overlap_samples.append(sample)
            if len(valid) > best_count or (len(valid) == best_count and score > best_score):
                best_start = start_frame
                best_count = len(valid)
                best_score = score
                best_valid = valid
                best_overlap_samples = overlap_samples
        return best_start, best_valid if best_valid else best_overlap_samples

    def __getitem__(self, idx):
        sample = self.label[idx]
        if self.sampling_mode == "fixed_window":
            if self.group_by_video:
                return self._get_fixed_window_video_group(sample)
            if self.decode_in_dataloader:
                sample = dict(sample)
                sample["video_windows"] = self._build_fixed_window_tensor(
                    sample["video_path"],
                    start_frame=int(sample["window_start_frame"]),
                    num_points=int(sample["window_num_points"]),
                    raw_sample_stride=int(sample["raw_sample_stride"]),
                )
            return sample
        if self.group_by_video:
            return self._get_video_group(sample)

        vid = sample["vid"]
        if vid not in self.video_index:
            raise FileNotFoundError(f"Video file for vid={vid} not found under {self.video_root}")

        query = sample.get("query", sample.get("title", ""))
        out = {
            "query": query,
            "video_path": self.video_index[vid],
            "duration": float(sample["duration"]),
            "label": sample,
        }
        if "relevant_windows" in sample:
            out["boundary"] = self._bind_boundary(sample)
        return out

    def _get_fixed_window_video_group(self, samples):
        if isinstance(samples, dict):
            fixed_start_frame = int(samples["window_start_frame"])
            samples = samples["samples"]
        else:
            fixed_start_frame = None
        if len(samples) == 0:
            raise RuntimeError("Empty video group is not supported")
        if fixed_start_frame is None:
            start_frame, valid_samples = self._sample_train_window(samples)
        else:
            start_frame, valid_samples = fixed_start_frame, samples
        if len(valid_samples) == 0:
            raise RuntimeError(f"No valid query found for sampled fixed window on vid={samples[0]['vid']}")
        payloads = [self._window_payload(sample, start_frame) for sample in valid_samples]
        out = {
            "query": [p["query"] for p in payloads],
            "video_path": [p["video_path"] for p in payloads],
            "duration": [p["duration"] for p in payloads],
            "label": [p["label"] for p in payloads],
            "boundary": [p["boundary"] for p in payloads],
            "window_start_frame": [p["window_start_frame"] for p in payloads],
            "window_start_sec": [p["window_start_sec"] for p in payloads],
            "window_valid_chunks": [p["window_valid_chunks"] for p in payloads],
            "window_num_points": [p["window_num_points"] for p in payloads],
            "raw_sample_stride": [p["raw_sample_stride"] for p in payloads],
            "video_fps": [p["video_fps"] for p in payloads],
        }
        if self.decode_in_dataloader:
            out["video_windows"] = self._build_fixed_window_tensor(
                payloads[0]["video_path"],
                start_frame=int(start_frame),
                num_points=int(payloads[0]["window_num_points"]),
                raw_sample_stride=int(payloads[0]["raw_sample_stride"]),
            )
        return out

    def _get_video_group(self, samples):
        if len(samples) == 0:
            raise RuntimeError("Empty video group is not supported")

        vid = samples[0]["vid"]
        if vid not in self.video_index:
            raise FileNotFoundError(f"Video file for vid={vid} not found under {self.video_root}")

        video_path = self.video_index[vid]
        return {
            "query": [s.get("query", s.get("title", "")) for s in samples],
            "video_path": [video_path for _ in samples],
            "duration": [float(s["duration"]) for s in samples],
            "label": samples,
            "boundary": [self._bind_boundary(s) for s in samples] if "relevant_windows" in samples[0] else None,
        }

    @staticmethod
    def collate_fn(batch):
        if isinstance(batch[0]["query"], list):
            queries, video_paths, durations, labels, boundaries = [], [], [], [], []
            win_start_frames, win_start_secs, win_valid_chunks, win_num_points, raw_sample_strides, video_fps = [], [], [], [], [], []
            video_windows, query_to_video = [], []
            has_boundary = batch[0].get("boundary", None) is not None
            for item in batch:
                video_idx = len(video_windows)
                if "video_windows" in item:
                    video_windows.append(item["video_windows"])
                    query_to_video.extend([video_idx] * len(item["query"]))
                queries.extend(item["query"])
                video_paths.extend(item["video_path"])
                durations.extend(item["duration"])
                labels.extend(item["label"])
                if has_boundary:
                    boundaries.extend(item["boundary"])
                if "window_start_frame" in item:
                    win_start_frames.extend(item["window_start_frame"])
                    win_start_secs.extend(item["window_start_sec"])
                    win_valid_chunks.extend(item["window_valid_chunks"])
                    win_num_points.extend(item["window_num_points"])
                    raw_sample_strides.extend(item["raw_sample_stride"])
                    video_fps.extend(item["video_fps"])
            out = {
                "query": queries,
                "video_path": video_paths,
                "duration": torch.tensor(durations, dtype=torch.float32),
                "label": labels,
            }
            if has_boundary:
                out["boundary"] = _pad_boundaries(boundaries, pad_value=float("inf"))
            if win_start_frames:
                out["window_start_frame"] = torch.tensor(win_start_frames, dtype=torch.long)
                out["window_start_sec"] = torch.tensor(win_start_secs, dtype=torch.float32)
                out["window_valid_chunks"] = torch.tensor(win_valid_chunks, dtype=torch.long)
                out["window_num_points"] = torch.tensor(win_num_points, dtype=torch.long)
                out["raw_sample_stride"] = torch.tensor(raw_sample_strides, dtype=torch.long)
                out["video_fps"] = torch.tensor(video_fps, dtype=torch.float32)
            if video_windows:
                out["video_windows"] = torch.stack(video_windows, dim=0)
                out["query_to_video"] = torch.tensor(query_to_video, dtype=torch.long)
            return out

        out = {
            "query": [v["query"] for v in batch],
            "video_path": [v["video_path"] for v in batch],
            "duration": torch.tensor([v["duration"] for v in batch], dtype=torch.float32),
            "label": [v["label"] for v in batch],
        }
        if "boundary" in batch[0]:
            out["boundary"] = _pad_boundaries([v["boundary"] for v in batch], pad_value=float("inf"))
        for key in ("window_start_frame", "window_start_sec", "window_valid_chunks", "window_num_points", "raw_sample_stride", "window_id", "video_fps"):
            if key in batch[0]:
                dtype = torch.float32 if key.endswith("_sec") or key.endswith("_fps") else torch.long
                out[key] = torch.tensor([v[key] for v in batch], dtype=dtype)
        if "video_windows" in batch[0]:
            out["video_windows"] = torch.stack([v["video_windows"] for v in batch], dim=0)
            out["query_to_video"] = torch.arange(len(batch), dtype=torch.long)
        return out

    def evaluate(self, blobs, nms_cfg=dict(type="normal", thres=0.7), dump_template=None, logger=None):
        grouped = defaultdict(list)
        for blob in blobs:
            grouped[blob["label"]["qid"]].append(blob)

        out = []
        for qid, parts in grouped.items():
            base_label = parts[0]["label"]
            pred = dict(vid=base_label["vid"], qid=qid)

            if "boundary" in parts[0]:
                all_bnd = []
                for part in parts:
                    bnd = part["boundary"].clone()
                    if "window_start_sec" in part:
                        bnd[:, :2] += float(part["window_start_sec"])
                    all_bnd.append(bnd)
                bnd = torch.cat(all_bnd, dim=0)
                if nms_cfg is not None:
                    assert nms_cfg["type"] in ("normal", "linear", "gaussian")
                    inds = bnd[:, 1] <= base_label["duration"]
                    bnd[:, :2] = bnd[:, :2].clamp(min=0, max=base_label["duration"])

                    if self.unit is not None and self.unit > 0:
                        bnd[inds, :2] = torch.round(bnd[inds, :2] / self.unit) * self.unit

                    for i in range(bnd.size(0)):
                        max_idx = bnd[i:, -1].argmax(dim=0)
                        bnd = nncore.swap_element(bnd, i, max_idx + i)
                        iou = temporal_iou(bnd[i, None, :-1], bnd[i + 1 :, :-1])[0]
                        if nms_cfg["type"] == "normal":
                            bnd[i + 1 :, -1][iou >= nms_cfg["thres"]] = 0
                        elif nms_cfg["type"] == "linear":
                            bnd[i + 1 :, -1] *= 1 - iou
                        else:
                            bnd[i + 1 :, -1] *= (-iou.pow(2) / nms_cfg["sigma"]).exp()
                    _, inds = bnd[:, -1].sort(descending=True)
                    bnd = bnd[inds]
                pred["pred_relevant_windows"] = bnd.tolist()

            if "saliency" in parts[0]:
                pred["pred_saliency_scores"] = parts[0]["saliency"].tolist()

            out.append(pred)

        if dump_template is not None:
            out_path = dump_template.format("val" if "val" in self.label_path else "test")
            if logger is not None:
                logger.info(f"Dumping inference outputs to {out_path}...")
            nncore.dump(out, out_path)
            return

        label = nncore.load(self.label_path)
        return vtg_eval(out, label)["brief"]
