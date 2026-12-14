import torch


def modulate(video, text, projection, gate):
    """Apply query-conditioned scale modulation at one grounding level."""
    query = text.amax(dim=1, keepdim=True)
    scale = torch.tanh(projection(query))
    return video + gate.clamp(0.0, 1.0) * scale * video
