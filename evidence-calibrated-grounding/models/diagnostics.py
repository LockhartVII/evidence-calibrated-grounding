import torch


def tensor_stats(name, tensor):
    t = tensor.detach().float()
    finite = torch.isfinite(t)
    if finite.any():
        vals = t[finite]
        return (
            f"{name}: shape={tuple(tensor.shape)} "
            f"dtype={tensor.dtype} "
            f"finite={int(finite.sum().item())}/{tensor.numel()} "
            f"nan={int(torch.isnan(t).sum().item())} "
            f"inf={int(torch.isinf(t).sum().item())} "
            f"min={float(vals.min().item()):.6g} "
            f"max={float(vals.max().item()):.6g}"
        )
    return (
        f"{name}: shape={tuple(tensor.shape)} "
        f"dtype={tensor.dtype} "
        f"finite=0/{tensor.numel()} "
        f"nan={int(torch.isnan(t).sum().item())} "
        f"inf={int(torch.isinf(t).sum().item())}"
    )
