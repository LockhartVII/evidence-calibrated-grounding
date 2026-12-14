import random
import time
from typing import List

import torch
import torch.nn as nn
from nncore.nn import MODELS

from .diagnostics import tensor_stats
from .model import R2Tuning
from .online_backbone import (
    OnlineTextBackbone,
    OnlineVideoBackbone,
    OnlineVideoPreprocessor,
    VideoPreprocessConfig,
)


def _pad_kltc(feats: List[torch.Tensor], pad_value: float = float("inf")) -> torch.Tensor:
    """
    feats[i] shape: (K, L_i, C)
    return: (B, K, L_max, C)
    """
    bsz = len(feats)
    k, c = feats[0].size(0), feats[0].size(2)
    max_l = max(v.size(1) for v in feats)
    out = feats[0].new_full((bsz, k, max_l, c), pad_value)
    for i, v in enumerate(feats):
        out[i, :, : v.size(1), :] = v
    return out


def _check_output_coords_finite(out):
    if not isinstance(out, dict):
        return
    checks = []
    if torch.is_tensor(out.get("out_coord", None)):
        checks.append(("out_coord", out["out_coord"]))
    for i, aux in enumerate(out.get("aux_outputs", []) or []):
        if isinstance(aux, dict) and torch.is_tensor(aux.get("out_coord", None)):
            checks.append((f"aux_outputs[{i}].out_coord", aux["out_coord"]))
    for name, tensor in checks:
        if not torch.isfinite(tensor).all():
            raise RuntimeError("Non-finite backend coordinate: " + tensor_stats(name, tensor))


def _check_tensor_finite(name: str, tensor: torch.Tensor, context: str = ""):
    if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
        suffix = f" | {context}" if context else ""
        raise RuntimeError("Non-finite tensor: " + tensor_stats(name, tensor) + suffix)


def _check_tensor_no_nan(name: str, tensor: torch.Tensor, context: str = ""):
    if torch.is_tensor(tensor) and torch.isnan(tensor).any():
        suffix = f" | {context}" if context else ""
        raise RuntimeError("NaN tensor: " + tensor_stats(name, tensor) + suffix)


def _is_boundary_loss_key(name: str) -> bool:
    """Losses allowed to update the video adapter and clip projector."""
    return name.startswith((
        "loss_oracle_reg",
        "loss_oracle_iou",
        "loss_reconstr_reg",
        "loss_reconstr_iou",
    ))


def _is_text_adapter_loss_key(name: str) -> bool:
    """Losses allowed to update the online text side adapter."""
    return name.startswith(("loss_text_prop_contrast",))


def _clone_rng_state():
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return torch.get_rng_state(), cuda_states


def _restore_rng_state(state):
    cpu_state, cuda_states = state
    torch.set_rng_state(cpu_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


def _set_requires_grad(module: nn.Module, requires_grad: bool):
    states = []
    for param in module.parameters():
        states.append((param, param.requires_grad))
        param.requires_grad = requires_grad
    return states


def _restore_requires_grad(states):
    for param, requires_grad in states:
        param.requires_grad = requires_grad


@MODELS.register()
class OnlineR2Tuning(nn.Module):
    """
    Online wrapper:
    raw (query text + video path) -> frozen backbones -> grounding backend (unchanged).
    """

    def __init__(
        self,
        text_checkpoint,
        video_checkpoint,
        tokenizer_name="bert-large-uncased",
        tokenizer_local_files_only=False,
        sampling_mode="legacy",
        sample_fps=1.0,
        window_sec=2.0,
        raw_sample_stride=8,
        window_num_points=256,
        frames_per_window=4,
        image_size=224,
        video_chunk_size=8,
        empty_cache_per_video=False,
        video_pool_batch=True,
        use_tia=False,
        tia_adapter_index=None,
        tia_adapter_mlp_ratio=0.25,
        tia_adapter_style="serial",
        tia_adapter_variant="plain",
        tia_side_final_fusion=False,
        tia_checkpoint=True,
        anchor_loss_weight=0.0,
        use_text_adapter=False,
        text_adapter_index=None,
        text_adapter_mlp_ratio=0.25,
        text_adapter_style="side",
        text_adapter_variant="plain",
        text_side_final_fusion=False,
        text_anchor_loss_weight=0.0,
        backend_cfg=None,
    ):
        super().__init__()
        if backend_cfg is None:
            raise ValueError("backend_cfg must be provided for OnlineR2Tuning")

        self.text_backbone = OnlineTextBackbone(
            checkpoint_path=text_checkpoint,
            tokenizer_name=tokenizer_name,
            local_files_only=tokenizer_local_files_only,
            use_adapter=use_text_adapter,
            adapter_index=text_adapter_index,
            adapter_mlp_ratio=text_adapter_mlp_ratio,
            adapter_style=text_adapter_style,
            adapter_variant=text_adapter_variant,
            side_final_fusion=text_side_final_fusion,
        )
        self.video_backbone = OnlineVideoBackbone(
            video_checkpoint,
            use_tia=use_tia,
            adapter_index=tia_adapter_index,
            adapter_mlp_ratio=tia_adapter_mlp_ratio,
            adapter_style=tia_adapter_style,
            adapter_variant=tia_adapter_variant,
            side_final_fusion=tia_side_final_fusion,
            tia_checkpoint=tia_checkpoint,
        )
        self.video_preprocess = OnlineVideoPreprocessor(
            VideoPreprocessConfig(
                image_size=image_size,
                sampling_mode=sampling_mode,
                window_sec=window_sec,
                sample_fps=sample_fps,
                raw_sample_stride=raw_sample_stride,
                window_num_points=window_num_points,
                frames_per_window=frames_per_window,
            )
        )
        self.sampling_mode = sampling_mode
        self.sample_fps = sample_fps
        self.raw_sample_stride = raw_sample_stride
        self.window_num_points = window_num_points
        self.frames_per_window = frames_per_window
        self.video_chunk_size = int(video_chunk_size) if video_chunk_size is not None else 0
        self.empty_cache_per_video = bool(empty_cache_per_video)
        self.video_pool_batch = bool(video_pool_batch)
        self.anchor_loss_weight = float(anchor_loss_weight)
        self.text_anchor_loss_weight = float(text_anchor_loss_weight)
        self.backend = R2Tuning(**backend_cfg)

    def train(self, mode=True):
        super().train(mode=mode)
        if getattr(self.text_backbone, "use_adapter", False):
            self.text_backbone.train(mode)
        else:
            self.text_backbone.eval()
        if getattr(self.video_backbone, "use_tia", False):
            self.video_backbone.train(mode)
        else:
            self.video_backbone.eval()
        return self

    def _encode_text(self, queries: List[str], device: torch.device) -> List[torch.Tensor]:
        return self.text_backbone.encode_batch(queries, device=device)

    @torch.no_grad()
    def clamp_adapter_gates_(self):
        self.video_backbone.clamp_adapter_gates_()
        self.text_backbone.clamp_adapter_gates_()

    def get_adapter_gate_stats(self):
        stats = {}
        stats.update(self.video_backbone.get_adapter_gate_stats())
        stats.update(self.text_backbone.get_adapter_gate_stats())
        return stats

    @torch.no_grad()
    def _encode_video(
        self,
        video_paths: List[str],
        durations: torch.Tensor,
        device: torch.device,
        window_start_frames: torch.Tensor = None,
        window_num_points: torch.Tensor = None,
        raw_sample_strides: torch.Tensor = None,
        window_valid_chunks: torch.Tensor = None,
    ) -> List[torch.Tensor]:
        if window_start_frames is not None:
            return self._encode_video_fixed_window(
                video_paths,
                window_start_frames,
                window_num_points,
                raw_sample_strides,
                window_valid_chunks,
                device,
            )
        if self.video_pool_batch:
            return self._encode_video_pooled(video_paths, durations, device)

        cache = {}
        all_feats: List[torch.Tensor] = []
        for i, path in enumerate(video_paths):
            if path not in cache:
                windows = self.video_preprocess.build_windows(path, float(durations[i].item()))
                windows = windows.to(device)
                pooled = self.video_backbone.extract_window_features(
                    windows, chunk_size=self.video_chunk_size
                ).detach().cpu()  # (T, 5, 768)
                cache[path] = pooled
                del windows, pooled
                if self.empty_cache_per_video and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            all_feats.append(cache[path])
        return all_feats

    @staticmethod
    def _apply_valid_chunk_mask(feat: torch.Tensor, valid_chunks: int) -> torch.Tensor:
        # Fixed-window decoding uses edge padding for short videos. Keep those
        # features finite and pass a separate valid mask to the backend.
        return feat

    @torch.no_grad()
    def _encode_video_fixed_window(
        self,
        video_paths: List[str],
        window_start_frames: torch.Tensor,
        window_num_points: torch.Tensor,
        raw_sample_strides: torch.Tensor,
        window_valid_chunks: torch.Tensor,
        device: torch.device,
    ) -> List[torch.Tensor]:
        keys = []
        unique_specs = []
        seen = set()
        for i, path in enumerate(video_paths):
            spec = (
                path,
                int(window_start_frames[i].item()),
                int(window_num_points[i].item()),
                int(raw_sample_strides[i].item()),
                int(window_valid_chunks[i].item()),
            )
            keys.append(spec)
            if spec not in seen:
                seen.add(spec)
                unique_specs.append(spec)

        windows_list: List[torch.Tensor] = []
        counts: List[int] = []
        for path, start_frame, num_points, stride, _valid_chunks in unique_specs:
            windows = self.video_preprocess.build_fixed_window(
                path,
                start_frame=start_frame,
                num_points=num_points,
                raw_sample_stride=stride,
            )
            windows_list.append(windows)
            counts.append(windows.size(0))

        all_windows = torch.cat(windows_list, dim=0).to(device)
        all_feats = self.video_backbone.extract_window_features(
            all_windows,
            chunk_size=self.video_chunk_size,
        )
        split_feats = torch.split(all_feats, counts, dim=0)

        cache = {}
        for spec, feat in zip(unique_specs, split_feats):
            valid_chunks = spec[-1]
            cache[spec] = self._apply_valid_chunk_mask(feat, valid_chunks)

        del all_windows, all_feats, windows_list, split_feats
        if self.empty_cache_per_video and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return [cache[key] for key in keys]

    @torch.no_grad()
    def _encode_video_pooled(
        self,
        video_paths: List[str],
        durations: torch.Tensor,
        device: torch.device,
    ) -> List[torch.Tensor]:
        """
        Batch windows from all unique videos before running the frozen video tower.

        This changes only execution scheduling: each individual 2-second window is
        built by the same preprocessor and encoded by the same backbone path.
        """
        unique_paths: List[str] = []
        unique_durations: List[float] = []
        seen = set()
        for path, duration in zip(video_paths, durations):
            if path in seen:
                continue
            seen.add(path)
            unique_paths.append(path)
            unique_durations.append(float(duration.item()))

        windows_list: List[torch.Tensor] = []
        counts: List[int] = []
        for path, duration in zip(unique_paths, unique_durations):
            windows = self.video_preprocess.build_windows(path, duration)
            windows_list.append(windows)
            counts.append(windows.size(0))

        all_windows = torch.cat(windows_list, dim=0).to(device)
        all_feats = self.video_backbone.extract_window_features(
            all_windows,
            chunk_size=self.video_chunk_size,
        )  # (sum_T, 5, 768), kept on CPU by the backbone wrapper

        split_feats = torch.split(all_feats, counts, dim=0)
        cache = {path: feat for path, feat in zip(unique_paths, split_feats)}
        all_feats_ordered = [cache[path] for path in video_paths]

        del all_windows, all_feats, windows_list, split_feats
        if self.empty_cache_per_video and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return all_feats_ordered

    def _encode_video_from_dataloader_windows(
        self,
        video_windows: torch.Tensor,
        query_to_video: torch.Tensor,
        window_valid_chunks: torch.Tensor,
        device: torch.device,
    ):
        """
        Args:
            video_windows: (V, T, 3, f4, H, W), already decoded and normalized by DataLoader workers.
            query_to_video: (B,), maps each query row to one of V unique video windows.
            window_valid_chunks: (B,), valid chunk count for each query row.
        Returns:
            (B, 5, T, 768), padded to the longest video in the batch.
        """
        if video_windows.dim() != 6:
            raise RuntimeError(f"Expected video_windows with shape (V,T,3,F,H,W), got {tuple(video_windows.shape)}")
        num_videos, num_chunks = video_windows.shape[:2]

        query_index = query_to_video.detach().cpu().long()
        if window_valid_chunks is None:
            valid_per_video = torch.full((num_videos,), num_chunks, dtype=torch.long)
        else:
            valid_per_video = torch.full((num_videos,), num_chunks, dtype=torch.long)
            seen = torch.zeros(num_videos, dtype=torch.bool)
            valid_chunks_cpu = window_valid_chunks.detach().cpu().long()
            for query_i, video_i in enumerate(query_index.tolist()):
                if video_i < 0 or video_i >= num_videos:
                    raise RuntimeError(f"query_to_video index out of range: {video_i} for num_videos={num_videos}")
                if not bool(seen[video_i]):
                    valid_per_video[video_i] = valid_chunks_cpu[query_i].clamp(min=1, max=num_chunks)
                    seen[video_i] = True

        chunks_to_encode = []
        chunk_counts = []
        for video_i in range(num_videos):
            valid_t = int(valid_per_video[video_i].item())
            chunk_counts.append(valid_t)
            chunks_to_encode.append(video_windows[video_i, :valid_t])

        flat_windows = torch.cat(chunks_to_encode, dim=0).to(device, non_blocking=True)
        flat_feats = self.video_backbone.extract_window_features(
            flat_windows,
            chunk_size=self.video_chunk_size,
            group_counts=chunk_counts,
        )  # (sum(valid_T), 4, 768)

        feat_k = flat_feats.size(1)
        feat_c = flat_feats.size(2)
        unique_feats = flat_feats.new_zeros((num_videos, num_chunks, feat_k, feat_c))
        cursor = 0
        for video_i, valid_t in enumerate(chunk_counts):
            unique_feats[video_i, :valid_t] = flat_feats[cursor : cursor + valid_t]
            cursor += valid_t

        query_feats = unique_feats.index_select(0, query_index.to(unique_feats.device))
        query_feats = query_feats.permute(0, 2, 1, 3).contiguous().to(device, non_blocking=True)
        stats = {
            "video_encoded_chunks": int(sum(chunk_counts)),
            "video_total_chunks": int(num_videos * num_chunks),
            "video_valid_ratio": float(sum(chunk_counts) / max(1, num_videos * num_chunks)),
        }
        del flat_windows, flat_feats, unique_feats, chunks_to_encode
        if self.empty_cache_per_video and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return query_feats, stats

    def _build_saliency_from_boundaries(self, boundaries: torch.Tensor, num_clips: int, clip_rate: float):
        saliency = torch.zeros(num_clips, dtype=torch.float32)
        valid = boundaries[~torch.isinf(boundaries).any(dim=-1)]
        if valid.numel() > 0:
            inds = valid * clip_rate
            pos = []
            for bnd in inds.tolist():
                left = max(0, int(torch.ceil(torch.tensor(bnd[0])).item()))
                right = min(num_clips, int(torch.ceil(torch.tensor(bnd[1])).item()))
                pos.extend(list(range(left, right)))
            if pos:
                saliency[pos] = 1.0
        if saliency.nonzero().numel() == 0:
            saliency[0] = 1.0

        pos_idx = saliency.nonzero()[:, 0].tolist()
        neg_idx = (1 - saliency).nonzero()[:, 0].tolist()
        pos_clip = torch.LongTensor([random.choice(pos_idx)])
        pos_clip2 = torch.LongTensor([random.choice(pos_idx)])
        if len(neg_idx) == 0:
            neg_clip = pos_clip.clone()
            neg_clip2 = pos_clip2.clone()
        else:
            neg_clip = torch.LongTensor([random.choice(neg_idx)])
            neg_clip2 = torch.LongTensor([random.choice(neg_idx)])
        return saliency, pos_clip, pos_clip2, neg_clip, neg_clip2

    def _inject_online_features(self, data, mode: str):
        device = next(self.backend.parameters()).device

        queries = data["query"]
        durations = data["duration"].to(device)
        raw_sample_strides = data.get("raw_sample_stride", None)
        window_valid_chunks = data.get("window_valid_chunks", None)
        timing = {}

        if "video_windows" not in data or "query_to_video" not in data:
            raise RuntimeError(
                "Online fixed-window training now requires decode_in_dataloader=True "
                "so batches contain video_windows and query_to_video."
            )

        start = time.time()
        if hasattr(self.text_backbone, "reset_anchor_losses"):
            self.text_backbone.reset_anchor_losses()
        txt_list = self._encode_text(queries, device=device)  # each: (5, L, 1024)
        text_anchor_loss_raw = None
        if hasattr(self.text_backbone, "get_anchor_loss"):
            text_anchor_loss_raw = self.text_backbone.get_anchor_loss()
        if text_anchor_loss_raw is not None:
            data["_text_anchor_loss_raw"] = text_anchor_loss_raw
            data["_text_anchor_loss_weighted"] = text_anchor_loss_raw * self.text_anchor_loss_weight
        timing["encode_text_sec"] = time.time() - start

        start = time.time()
        vid_feats, video_stats = self._encode_video_from_dataloader_windows(
            data["video_windows"],
            data["query_to_video"],
            window_valid_chunks,
            device=device,
        )
        anchor_loss_raw = self.video_backbone.get_anchor_loss()
        if anchor_loss_raw is not None:
            data["_anchor_loss_raw"] = anchor_loss_raw
            data["_anchor_loss_weighted"] = anchor_loss_raw * self.anchor_loss_weight
        timing["video_backbone_sec"] = time.time() - start
        timing.update(video_stats)

        txt_feats = _pad_kltc(txt_list).to(device)

        # grounding backend consumes last 4 levels exactly as offline pipeline.
        data["txt_feats"] = txt_feats[:, -4:, :, :]
        data["visual_feats_interm_pooled"] = vid_feats[:, -4:, :, :]
        batch_context = ""
        if window_valid_chunks is not None:
            batch_context = (
                f"valid_chunks={window_valid_chunks.detach().cpu().tolist()} "
                f"durations={durations.detach().cpu().tolist()}"
            )
        # Text padding is represented as +inf and later masked by the backend.
        # It is legal here; only NaN would indicate a real text-tower failure.
        _check_tensor_no_nan("txt_feats", data["txt_feats"], batch_context)
        _check_tensor_finite("visual_feats_interm_pooled", data["visual_feats_interm_pooled"], batch_context)
        if window_valid_chunks is not None:
            t_max = data["visual_feats_interm_pooled"].size(2)
            valid_mask = torch.zeros((len(queries), t_max), dtype=torch.long, device=device)
            for i in range(len(queries)):
                valid_t = min(int(window_valid_chunks[i].item()), t_max)
                valid_mask[i, :valid_t] = 1
            data["video_valid_mask"] = valid_mask

        if mode != "test":
            bsz = data["visual_feats_interm_pooled"].size(0)
            t_max = data["visual_feats_interm_pooled"].size(2)
            saliency = torch.zeros((bsz, t_max), dtype=torch.float32, device=device)
            pos_clip = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            pos_clip2 = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            neg_clip = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            neg_clip2 = torch.zeros((bsz, 1), dtype=torch.long, device=device)

            for i in range(bsz):
                if window_valid_chunks is not None:
                    t_i = int(window_valid_chunks[i].item())
                else:
                    t_i = data["visual_feats_interm_pooled"].size(2)
                if raw_sample_strides is not None and "video_fps" in data:
                    clip_rate = float(data["video_fps"][i].item()) / (
                        self.frames_per_window * float(raw_sample_strides[i].item())
                    )
                else:
                    clip_rate = self.sample_fps
                s, p1, p2, n1, n2 = self._build_saliency_from_boundaries(
                    data["boundary"][i], t_i, clip_rate
                )
                saliency[i, :t_i] = s.to(device)
                pos_clip[i] = p1.to(device)
                pos_clip2[i] = p2.to(device)
                neg_clip[i] = n1.to(device)
                neg_clip2[i] = n2.to(device)

            data["saliency"] = saliency
            data["pos_clip"] = pos_clip
            data["pos_clip2"] = pos_clip2
            data["neg_clip"] = neg_clip
            data["neg_clip2"] = neg_clip2

        data["_online_timing"] = timing
        return data

    def forward(self, data, mode="test"):
        if "cached_video_feats" in data:
            return self.forward_with_cached_video_features(
                data,
                data["cached_video_feats"],
                mode=mode,
            )

        data = self._inject_online_features(data, mode=mode)
        start = time.time()
        # Keep the expensive video tower under outer AMP, but run the grounding
        # decoder/loss/matcher in FP32. The matcher assumes finite positive
        # segment widths; half precision can occasionally produce invalid
        # coordinates before Hungarian matching.
        data["txt_feats"] = data["txt_feats"].float()
        data["visual_feats_interm_pooled"] = data["visual_feats_interm_pooled"].float()
        with torch.cuda.amp.autocast(enabled=False):
            if mode == "train":
                use_text_adapter = getattr(self.text_backbone, "use_adapter", False)
                rng_state = _clone_rng_state()

                boundary_data = data.copy()
                if use_text_adapter:
                    boundary_data["txt_feats"] = data["txt_feats"].detach()
                boundary_out = self.backend(boundary_data, mode=mode)

                out = {}
                for key, value in boundary_out.items():
                    if not key.startswith("loss_") or _is_boundary_loss_key(key):
                        out[key] = value

                if use_text_adapter:
                    # One pass lets only IoU-aware classification update the
                    # text side adapter. The final detached pass keeps all other
                    # scoring losses training the grounding backend without moving
                    # online text/video adapters.
                    _restore_rng_state(rng_state)
                    text_data = data.copy()
                    text_data["visual_feats_interm_pooled"] = data["visual_feats_interm_pooled"].detach()
                    backend_grad_states = _set_requires_grad(self.backend, False)
                    try:
                        text_out = self.backend(text_data, mode=mode)
                    finally:
                        _restore_requires_grad(backend_grad_states)
                    for key, value in text_out.items():
                        if key.startswith("loss_") and _is_text_adapter_loss_key(key):
                            out[key] = value

                    _restore_rng_state(rng_state)
                    scoring_data = data.copy()
                    scoring_data["visual_feats_interm_pooled"] = data["visual_feats_interm_pooled"].detach()
                    scoring_data["txt_feats"] = data["txt_feats"].detach()
                    scoring_out = self.backend(scoring_data, mode=mode)
                    for key, value in scoring_out.items():
                        if (
                            key.startswith("loss_")
                            and not _is_boundary_loss_key(key)
                            and not _is_text_adapter_loss_key(key)
                        ):
                            out[key] = value
                else:
                    # Run the lightweight grounding backend again with detached video
                    # features. This keeps classification/scoring/alignment losses
                    # training the backend while preventing those losses from
                    # updating the online video adapter and clip projector.
                    _restore_rng_state(rng_state)
                    detached_data = data.copy()
                    detached_data["visual_feats_interm_pooled"] = data["visual_feats_interm_pooled"].detach()
                    scoring_out = self.backend(detached_data, mode=mode)
                    for key, value in scoring_out.items():
                        if key.startswith("loss_") and not _is_boundary_loss_key(key):
                            out[key] = value

                if hasattr(self.backend, "loss") and hasattr(self.backend.loss, "step"):
                    # Extra backend passes are only gradient-routing passes;
                    # keep loss.step aligned with one optimizer iteration.
                    self.backend.loss.step -= 2 if use_text_adapter else 1
            else:
                out = self.backend(data, mode=mode)
        _check_output_coords_finite(out)
        if isinstance(out, dict):
            anchor_loss_weighted = data.get("_anchor_loss_weighted", None)
            if mode != "test" and anchor_loss_weighted is not None and self.anchor_loss_weight > 0:
                out["loss_anchor"] = anchor_loss_weighted
            text_anchor_loss_weighted = data.get("_text_anchor_loss_weighted", None)
            if mode != "test" and text_anchor_loss_weighted is not None and self.text_anchor_loss_weight > 0:
                out["loss_text_anchor"] = text_anchor_loss_weighted
            timing = dict(data.get("_online_timing", {}))
            timing["backend_sec"] = time.time() - start
            anchor_loss_raw = data.get("_anchor_loss_raw", None)
            if anchor_loss_raw is not None:
                timing["anchor_loss_raw"] = float(anchor_loss_raw.detach().float().item())
                timing["anchor_loss_weighted"] = float(data["_anchor_loss_weighted"].detach().float().item())
            text_anchor_loss_raw = data.get("_text_anchor_loss_raw", None)
            if text_anchor_loss_raw is not None:
                timing["text_anchor_loss_raw"] = float(text_anchor_loss_raw.detach().float().item())
                timing["text_anchor_loss_weighted"] = float(data["_text_anchor_loss_weighted"].detach().float().item())
            out["_timing"] = timing
        return out

    def forward_with_cached_video_features(self, data, cached_video_feats: torch.Tensor, mode="test"):
        device = next(self.backend.parameters()).device
        queries = data["query"]
        if mode == "test" and len(queries) != 1:
            # The grounding backend inference path currently asserts b == 1.
            raise RuntimeError(f"Cached full-video eval expects one query at a time, got {len(queries)}")

        with torch.no_grad():
            txt_list = self._encode_text(queries, device=device)
        txt_feats = _pad_kltc(txt_list).to(device)[:, -4:, :, :].float()

        if cached_video_feats.dim() != 3:
            raise RuntimeError(
                "cached_video_feats must have shape (K,T,C), "
                f"got {tuple(cached_video_feats.shape)}"
            )
        video_feats = cached_video_feats.unsqueeze(0).to(device, non_blocking=True).float()
        if len(queries) > 1:
            video_feats = video_feats.expand(len(queries), -1, -1, -1).contiguous()
        _check_tensor_no_nan("cached_txt_feats", txt_feats)
        _check_tensor_finite("cached_visual_feats_interm_pooled", video_feats)

        backend_data = data.copy()
        backend_data["txt_feats"] = txt_feats
        backend_data["visual_feats_interm_pooled"] = video_feats
        backend_data["video_valid_mask"] = torch.ones(
            (len(queries), video_feats.size(2)),
            dtype=torch.long,
            device=device,
        )
        if mode != "test":
            boundaries = data["boundary"].to(device)
            bsz, t_max = len(queries), video_feats.size(2)
            saliency = torch.zeros((bsz, t_max), dtype=torch.float32, device=device)
            pos_clip = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            pos_clip2 = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            neg_clip = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            neg_clip2 = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            video_fps = data.get("video_fps", None)
            raw_sample_stride = data.get("raw_sample_stride", None)
            for i in range(bsz):
                if video_fps is not None and raw_sample_stride is not None:
                    clip_rate = float(video_fps[i].item()) / (
                        self.frames_per_window * float(raw_sample_stride[i].item())
                    )
                else:
                    clip_rate = self.sample_fps
                s, p1, p2, n1, n2 = self._build_saliency_from_boundaries(
                    boundaries[i],
                    t_max,
                    clip_rate,
                )
                saliency[i] = s.to(device)
                pos_clip[i] = p1.to(device)
                pos_clip2[i] = p2.to(device)
                neg_clip[i] = n1.to(device)
                neg_clip2[i] = n2.to(device)
            backend_data["saliency"] = saliency
            backend_data["pos_clip"] = pos_clip
            backend_data["pos_clip2"] = pos_clip2
            backend_data["neg_clip"] = neg_clip
            backend_data["neg_clip2"] = neg_clip2

        with torch.cuda.amp.autocast(enabled=False):
            out = self.backend(backend_data, mode=mode)
        if isinstance(out, dict):
            out["_timing"] = dict(data.get("_online_timing", {}))
        return out
