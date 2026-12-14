"""Evaluate a trained THEMIS checkpoint on a configured video split."""

import argparse
from pathlib import Path

import nncore
import torch
from torch.utils.data import DataLoader

from datasets import GroundingOnline
from models import OnlineR2Tuning


def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("state_dict_ema", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions = []
    for batch in loader:
        # The video encoder transfers only valid chunks from each window.
        for key, value in batch.items():
            if torch.is_tensor(value) and key != "video_windows":
                batch[key] = value.to(device)
        result = model(batch, mode="test")["_out"]
        record = {"label": result["label"]}
        for key in ("boundary", "saliency"):
            if key in result:
                record[key] = result[key].cpu()
        if "window_start_sec" in batch:
            record["window_start_sec"] = batch["window_start_sec"][0].item()
        predictions.append(record)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    cfg = nncore.Config.from_file(args.config)
    model_cfg = dict(cfg.model)
    model_cfg.pop("type")
    model = OnlineR2Tuning(**model_cfg)
    load_weights(model, args.checkpoint)
    model.to(args.device)

    data_cfg = dict(cfg.data.val)
    data_cfg.pop("type")
    data_cfg.pop("loader")
    dataset = GroundingOnline(**data_cfg)
    loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn,
                        num_workers=args.workers)
    predictions = predict(model, loader, args.device)
    print(dataset.evaluate(predictions, nms_cfg=cfg.eval.nms_cfg))


if __name__ == "__main__":
    main()
