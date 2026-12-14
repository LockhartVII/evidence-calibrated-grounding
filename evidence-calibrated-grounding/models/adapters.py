import math
from typing import Dict

import torch
from torch import nn


class AdaptFormerAdapter(nn.Module):
    """Residual bottleneck with spatial, temporal or phrase convolutions."""

    def __init__(
        self,
        embed_dims: int = 1408,
        mlp_ratio: float = 0.25,
        dropout: float = 0.0,
        adapter_scalar: float = 1.0,
        variant: str = "plain",
        branch_gate_max: float = 0.2,
    ):
        super().__init__()
        if variant not in ("plain", "video_st", "text_phrase"):
            raise ValueError(f"Unsupported adapter variant={variant!r}")
        hidden_dims = int(embed_dims * mlp_ratio)
        self.variant = variant
        self.hidden_dims = hidden_dims
        self.branch_gate_max = float(branch_gate_max)
        self.norm = nn.LayerNorm(embed_dims)
        self.down_proj = nn.Linear(embed_dims, hidden_dims)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.up_proj = nn.Linear(hidden_dims, embed_dims)
        self.scale = adapter_scalar
        if self.variant == "video_st":
            self.spatial_dwconv = nn.Conv2d(
                hidden_dims, hidden_dims, kernel_size=3, padding=1, groups=hidden_dims
            )
            self.temporal_dwconv = nn.Conv1d(
                hidden_dims, hidden_dims, kernel_size=3, padding=1, groups=hidden_dims
            )
            # Exact-zero residual branches; values are projected to [0, 0.2]
            # after every optimizer step.
            self.lambda_spatial = nn.Parameter(torch.zeros(1))
            self.lambda_temporal = nn.Parameter(torch.zeros(1))
        elif self.variant == "text_phrase":
            self.phrase_dwconv = nn.Conv1d(
                hidden_dims, hidden_dims, kernel_size=3, padding=1, groups=hidden_dims
            )
            self.lambda_phrase = nn.Parameter(torch.zeros(1))
        self._anchor_loss_sum = None
        self._anchor_loss_count = 0
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def _add_video_local_residual(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Apply local spatial and temporal evidence without changing CLS tokens."""
        if h is None or w is None or h <= 0 or w <= 0:
            return x
        patch_tokens = h * w
        patches = x[:, 1:]
        if patches.size(1) == 0 or patches.size(1) % patch_tokens != 0:
            return x

        bsz, _, channels = patches.shape
        t_len = patches.size(1) // patch_tokens
        patches = patches.view(bsz, t_len, h, w, channels)
        spatial_input = patches.permute(0, 1, 4, 2, 3).reshape(
            bsz * t_len, channels, h, w
        )
        spatial = self.spatial_dwconv(spatial_input).view(
            bsz, t_len, channels, h, w
        ).permute(0, 1, 3, 4, 2)

        temporal_input = patches.mean(dim=(2, 3)).transpose(1, 2)
        temporal = self.temporal_dwconv(temporal_input).transpose(1, 2)
        temporal = temporal[:, :, None, None, :]

        patches = (
            patches
            + self.lambda_spatial * spatial
            + self.lambda_temporal * temporal
        )
        return torch.cat((x[:, :1], patches.reshape(bsz, -1, channels)), dim=1)

    def _add_text_phrase_residual(
        self, x: torch.Tensor, token_mask: torch.Tensor = None
    ) -> torch.Tensor:
        if token_mask is None:
            token_mask = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        mask = token_mask.to(dtype=x.dtype, device=x.device).unsqueeze(-1)
        phrase = self.phrase_dwconv((x * mask).transpose(1, 2)).transpose(1, 2)
        return x + self.lambda_phrase * phrase * mask

    def forward(
        self,
        x: torch.Tensor,
        h: int = None,
        w: int = None,
        token_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.down_proj(x)
        x = self.act(x)
        if self.variant == "video_st":
            x = self._add_video_local_residual(x, h=h, w=w)
        elif self.variant == "text_phrase":
            x = self._add_text_phrase_residual(x, token_mask=token_mask)
        x = self.dropout(x)
        x = self.up_proj(x)
        out = residual + x * self.scale
        anchor_loss = (out.float() - residual.detach().float()).pow(2).mean()
        if self._anchor_loss_sum is None:
            self._anchor_loss_sum = anchor_loss
        else:
            self._anchor_loss_sum = self._anchor_loss_sum + anchor_loss
        self._anchor_loss_count += 1
        return out

    def reset_anchor_loss(self):
        self._anchor_loss_sum = None
        self._anchor_loss_count = 0

    def get_anchor_loss(self):
        if self._anchor_loss_sum is None or self._anchor_loss_count == 0:
            return None
        return self._anchor_loss_sum / float(self._anchor_loss_count)

    @torch.no_grad()
    def clamp_branch_gates_(self):
        for name in ("lambda_spatial", "lambda_temporal", "lambda_phrase"):
            gate = getattr(self, name, None)
            if gate is not None:
                gate.clamp_(0.0, self.branch_gate_max)

    def gate_stats(self) -> Dict[str, float]:
        stats = {}
        for name in ("lambda_spatial", "lambda_temporal", "lambda_phrase"):
            gate = getattr(self, name, None)
            if gate is not None:
                stats[name] = float(gate.detach().float().item())
        return stats
