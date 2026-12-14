from torch import nn, stack
from torchvision.ops import roi_align


class ROIAlign(nn.Module):
    """Temporal RoIAlign on [B, C, T] with [batch index, start, end] regions."""

    def __init__(self, feature_dim, ratio=0):
        super().__init__()
        self.feature_dim = feature_dim
        self.ratio = ratio

    def forward(self, features, rois):
        batch, start, end = rois.to(features).unbind(-1)
        # A single row makes bilinear interpolation linear along time.
        boxes = stack((batch, start, start.new_zeros(start.shape),
                       end, end.new_ones(end.shape)), dim=-1)
        pooled = roi_align(features.unsqueeze(2), boxes, (1, self.feature_dim),
                           sampling_ratio=self.ratio, aligned=False)
        return pooled.squeeze(2)
