import torch
from torch.nn import functional as F


def video_loss(proposals, gt, reconstruction, anchor, anchor_weight=0.5):
    """Eq. 7 for [B,N,2] start/end proposals and one [B,2] target per query."""
    left, right = proposals.float().unbind(-1)
    start, end = gt.float()[:, None].unbind(-1)
    intersection = (torch.minimum(right, end) - torch.maximum(left, start)).relu()
    union = (right - left + end - start - intersection).clamp_min(1e-6)
    span = (torch.maximum(right, end) - torch.minimum(left, start)).clamp_min(1e-6)
    iou = intersection / union
    giou = iou - (span - union) / span
    error = (left - start).abs() + (right - end).abs() + 1 - giou
    oracle = iou.argmax(1, keepdim=True)
    return error.gather(1, oracle).mean() + reconstruction + anchor_weight * anchor


def close_score_loss(features, query, iou, scores, temperature=0.1, max_gap=0.20):
    """CSRL on proposal features [B,N,D] and pooled text [B,D] (Eqs. 8–9)."""
    sim = (
        F.cosine_similarity(features.float(), query.float()[:, None], dim=-1)
        / temperature
    )
    pos, neg = iou >= 0.5, iou < 0.3
    scores = scores.detach()
    top = scores.argmax(1, keepdim=True)
    oracle = iou.argmax(1, keepdim=True)
    gap = (scores.gather(1, top) - scores.gather(1, oracle)).squeeze(1)
    valid = pos.any(1) & neg.any(1)
    active = valid & ~pos.gather(1, top).squeeze(1) & (gap > 0) & (gap <= max_gap)
    logits = sim[active]
    all_terms = logits.masked_fill(~(pos | neg)[active], -torch.inf).logsumexp(1)
    positives = logits.masked_fill(~pos[active], -torch.inf).logsumexp(1)
    return ((all_terms - positives) * gap[active]).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def targets(coord, matched, *, exponential=True):
    """Each [B,N,2] proposal (center, width) is paired with its best-IoU GT (start, end)."""
    center, width = coord.float().unbind(-1)
    width = width.clamp_min(1e-6)
    left, right = center - width / 2, center + width / 2
    start, end = matched.float().unbind(-1)
    length = (end - start).clamp_min(1e-6)
    overlap = (torch.minimum(right, end) - torch.maximum(left, start)).clamp_min(0)
    iou = (overlap / (width + length - overlap).clamp_min(1e-6)).clamp(0, 1)
    ds, de = (left - start).abs() / length, (right - end).abs() / length
    log_ratio = (width / length).log()
    dc = (center - (start + end) / 2).abs() / length
    penalty = 0.40 * log_ratio.relu() + 0.12 * (ds + de) / 2 + 0.08 * dc
    quality = iou * (-penalty).exp() if exponential else (iou - penalty).clamp(0, 1)
    parts = torch.stack(((-ds).exp(), (-de).exp(), (-log_ratio.abs()).exp(), iou), -1)
    return quality, parts


def _pairs(pred, target, gap=0.04, margin=0.08):
    dy = target.unsqueeze(-1) - target.unsqueeze(-2)
    dq = pred.unsqueeze(-1) - pred.unsqueeze(-2)
    return dy * (margin - dq).relu(), dy > gap


def quality_loss(quality, coord, matched):
    """Eq. 13 over all ordered pairs within each query."""
    target, _ = targets(coord, matched)
    errors, valid = _pairs(quality, target)
    return F.l1_loss(quality, target) + 0.1 * errors[
        valid
    ].sum() / valid.sum().clamp_min(1)
