import torch
from torch import nn


class ShallowDeepDecoupledHead(nn.Module):

    def __init__(
        self,
        roi_size,
        dims,
        hidden_dim=None,
        edge_bins=4,
        dropout=0.1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or dims
        self.roi_size = roi_size
        self.dims = dims
        self.edge_bins = edge_bins

        branch_dim = dims * 6
        gate_dim = dims * 4

        self.shallow_norm = nn.LayerNorm(branch_dim)
        self.deep_norm = nn.LayerNorm(branch_dim)
        self.gate_norm = nn.LayerNorm(gate_dim)

        self.shallow_mlp = nn.Sequential(
            nn.Linear(branch_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.deep_mlp = nn.Sequential(
            nn.Linear(branch_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def _split_features(self, roi_features, context_features):
        b, n, _ = roi_features.shape
        roi_seq = roi_features.view(b, n, self.roi_size, self.dims)
        ctx_seq = context_features.view(b, n, self.roi_size, self.dims)
        edge_bins = min(self.edge_bins, max(1, self.roi_size // 2))

        inside = roi_seq.mean(dim=2)
        boundary = torch.cat((roi_seq[:, :, :edge_bins], roi_seq[:, :, -edge_bins:]), dim=2).mean(dim=2)
        outside = ctx_seq.mean(dim=2)
        return inside, boundary, outside

    def forward(
        self,
        shallow_roi_features,
        deep_roi_features,
        shallow_context_features,
        deep_context_features,
        pooled_query,
    ):
        shallow_inside, shallow_boundary, shallow_outside = self._split_features(
            shallow_roi_features, shallow_context_features
        )
        deep_inside, deep_boundary, deep_outside = self._split_features(
            deep_roi_features, deep_context_features
        )

        if pooled_query.dim() == 3 and pooled_query.size(1) == 1:
            pooled_query = pooled_query.squeeze(1)
        elif pooled_query.dim() > 2:
            pooled_query = pooled_query.reshape(pooled_query.size(0), -1, pooled_query.size(-1)).mean(dim=1)
        pooled_query = pooled_query.unsqueeze(1).expand_as(shallow_inside)

        shallow_feat = torch.cat(
            (
                shallow_inside,
                shallow_boundary,
                shallow_outside,
                shallow_inside - shallow_boundary,
                shallow_inside - shallow_outside,
                shallow_inside - pooled_query,
            ),
            dim=-1,
        )
        deep_feat = torch.cat(
            (
                deep_inside,
                deep_boundary,
                deep_outside,
                deep_inside - deep_boundary,
                deep_inside - deep_outside,
                deep_inside - pooled_query,
            ),
            dim=-1,
        )

        shallow_logit = self.shallow_mlp(self.shallow_norm(shallow_feat))
        deep_logit = self.deep_mlp(self.deep_norm(deep_feat))

        gate_feat = torch.cat(
            (
                shallow_inside,
                deep_inside,
                shallow_inside - deep_inside,
                pooled_query,
            ),
            dim=-1,
        )
        gate = self.gate_mlp(self.gate_norm(gate_feat))

        fused_logit = gate * shallow_logit + (1.0 - gate) * deep_logit
        pred_score = torch.sigmoid(fused_logit)

        return {
            "pred_score": pred_score,
            "pred_gate": gate,
            "shallow_score": torch.sigmoid(shallow_logit),
            "deep_score": torch.sigmoid(deep_logit),
        }


class ShallowDeepDualCalibrationHead(nn.Module):

    def __init__(
        self,
        hidden_dim=32,
        dropout=0.1,
        highlight_scale=0.15,
        moment_scale=0.35,
        detach_highlight_inputs=True,
    ):
        super().__init__()
        self.highlight_scale = highlight_scale
        self.moment_scale = moment_scale
        self.detach_highlight_inputs = detach_highlight_inputs

        self.moment_norm = nn.LayerNorm(6)
        self.moment_gate = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.moment_delta = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

        self.highlight_norm = nn.LayerNorm(4)
        self.highlight_gate = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.highlight_delta = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    @staticmethod
    def _safe_logit(x, eps=1e-6):
        x = x.clamp(min=eps, max=1 - eps)
        return torch.log(x / (1 - x))

    def calibrate_moment(
        self,
        base_quality,
        cls_prob,
        sdd_score,
        sdd_gate,
        shallow_score,
        deep_score,
    ):
        base_logit = self._safe_logit(base_quality)
        sdd_logit = self._safe_logit(sdd_score)
        cls_logit = self._safe_logit(cls_prob)
        feat = torch.stack(
            (
                base_logit,
                sdd_logit,
                cls_logit,
                sdd_gate,
                shallow_score - deep_score,
                sdd_score - base_quality,
            ),
            dim=-1,
        )
        feat = self.moment_norm(feat)
        gate = self.moment_gate(feat)
        delta = self.moment_delta(feat)
        calibrated_logit = base_logit.unsqueeze(-1) + gate * delta * self.moment_scale
        calibrated_score = torch.sigmoid(calibrated_logit)
        return {
            "moment_score": calibrated_score,
            "moment_gate": gate,
            "moment_delta": delta,
        }

    def calibrate_highlight(
        self,
        base_saliency,
        shallow_temporal_features,
        deep_temporal_features,
        pooled_query,
    ):
        if pooled_query.dim() == 3 and pooled_query.size(1) == 1:
            pooled_query = pooled_query.squeeze(1)
        elif pooled_query.dim() > 2:
            pooled_query = pooled_query.reshape(pooled_query.size(0), -1, pooled_query.size(-1)).mean(dim=1)

        if self.detach_highlight_inputs:
            shallow_temporal_features = shallow_temporal_features.detach()
            deep_temporal_features = deep_temporal_features.detach()
            pooled_query = pooled_query.detach()
            base_saliency = base_saliency.detach()

        q = pooled_query.unsqueeze(1)
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        shallow = shallow_temporal_features / shallow_temporal_features.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        deep = deep_temporal_features / deep_temporal_features.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        shallow_sim = (q * shallow).sum(dim=-1)
        deep_sim = (q * deep).sum(dim=-1)
        feat = torch.stack(
            (
                base_saliency,
                shallow_sim,
                deep_sim,
                shallow_sim - deep_sim,
            ),
            dim=-1,
        )
        feat = self.highlight_norm(feat)
        gate = self.highlight_gate(feat)
        delta = self.highlight_delta(feat)
        residual = gate * delta * self.highlight_scale
        return {
            "highlight_residual": residual.squeeze(-1),
            "highlight_gate": gate.squeeze(-1),
            "highlight_delta": delta.squeeze(-1),
        }


class QualityBoundaryDisambiguationHead(nn.Module):

    def __init__(
        self,
        roi_size,
        dims,
        quality_hidden_dim=None,
        calibration_hidden_dim=32,
        decomp_hidden_dim=None,
        refine_hidden_dim=None,
        quality_aggregate_type='mean',
        quality_aggregate_hidden_dim=64,
        edge_bins=4,
        dropout=0.1,
        moment_scale=0.30,
        fusion_scale=0.35,
        boundary_scale=0.12,
        boundary_contrast_scale=0.0,
        quality_gate_scale=0.0,
    ):
        super().__init__()
        hidden_dim = quality_hidden_dim or dims
        decomp_hidden_dim = decomp_hidden_dim or hidden_dim
        refine_hidden_dim = refine_hidden_dim or decomp_hidden_dim
        aggregate_hidden_dim = quality_aggregate_hidden_dim or max(16, decomp_hidden_dim // 2)
        self.quality_head = ShallowDeepDecoupledHead(
            roi_size=roi_size,
            dims=dims,
            hidden_dim=hidden_dim,
            edge_bins=edge_bins,
            dropout=dropout,
        )
        self.roi_size = roi_size
        self.dims = dims
        self.edge_bins = edge_bins
        self.quality_aggregate_type = quality_aggregate_type
        self.fusion_scale = fusion_scale
        self.boundary_scale = boundary_scale
        self.boundary_contrast_scale = boundary_contrast_scale
        self.quality_gate_scale = quality_gate_scale

        self.geometry_dim = 8
        branch_dim = dims * 6
        self.start_norm = nn.LayerNorm(branch_dim)
        self.end_norm = nn.LayerNorm(branch_dim)
        self.len_norm = nn.LayerNorm(branch_dim)
        self.cover_norm = nn.LayerNorm(branch_dim)

        self.start_head = nn.Sequential(
            nn.Linear(branch_dim, decomp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(decomp_hidden_dim, 1),
        )
        self.end_head = nn.Sequential(
            nn.Linear(branch_dim, decomp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(decomp_hidden_dim, 1),
        )
        self.len_head = nn.Sequential(
            nn.Linear(branch_dim, decomp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(decomp_hidden_dim, 1),
        )
        self.cover_head = nn.Sequential(
            nn.Linear(branch_dim, decomp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(decomp_hidden_dim, 1),
        )

        self.fusion_norm = nn.LayerNorm(7)
        self.fusion_head = nn.Sequential(
            nn.Linear(7, max(16, decomp_hidden_dim // 4)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(max(16, decomp_hidden_dim // 4), 1),
            nn.Tanh(),
        )
        self.refine_gate_head = nn.Sequential(
            nn.Linear(7, max(16, refine_hidden_dim // 4)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(max(16, refine_hidden_dim // 4), 1),
        )
        self.start_residual_head = nn.Sequential(
            nn.Linear(branch_dim, refine_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(refine_hidden_dim, 1),
        )
        self.end_residual_head = nn.Sequential(
            nn.Linear(branch_dim, refine_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(refine_hidden_dim, 1),
        )
        if self.quality_aggregate_type == 'evidence_mlp':
            quality_feat_dim = 7 + 4 + self.geometry_dim
            self.quality_agg_norm = nn.LayerNorm(quality_feat_dim)
            self.quality_agg_head = nn.Sequential(
                nn.Linear(quality_feat_dim, aggregate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(aggregate_hidden_dim, 1),
                nn.Tanh(),
            )
            # Safe residual initialization: loading a baseline checkpoint without
            # these keys keeps the enhanced branch at zero contribution at start.
            nn.init.zeros_(self.quality_agg_head[-2].weight)
            nn.init.zeros_(self.quality_agg_head[-2].bias)
        self.calibration_head = ShallowDeepDualCalibrationHead(
            hidden_dim=calibration_hidden_dim,
            dropout=dropout,
            highlight_scale=0.0,
            moment_scale=moment_scale,
            detach_highlight_inputs=True,
        )

    @staticmethod
    def _safe_logit(x, eps=1e-6):
        x = x.clamp(min=eps, max=1 - eps)
        return torch.log(x / (1 - x))

    @staticmethod
    def _cw_to_t1t2(coord):
        center = coord[..., 0]
        width = coord[..., 1].clamp(min=1e-6)
        start = center - 0.5 * width
        end = center + 0.5 * width
        return torch.stack((start, end), dim=-1)

    @staticmethod
    def _t1t2_to_cw(segments):
        start = segments[..., 0]
        end = segments[..., 1]
        center = (start + end) * 0.5
        width = (end - start).clamp(min=1e-6)
        return torch.stack((center, width), dim=-1)

    def _split_local_windows(self, roi_features, context_features):
        b, n, _ = roi_features.shape
        roi_seq = roi_features.view(b, n, self.roi_size, self.dims)
        ctx_seq = context_features.view(b, n, self.roi_size, self.dims)
        edge_bins = min(self.edge_bins, max(1, self.roi_size // 2))

        start_local = roi_seq[:, :, :edge_bins].mean(dim=2)
        end_local = roi_seq[:, :, -edge_bins:].mean(dim=2)
        if self.roi_size > 2 * edge_bins:
            interior = roi_seq[:, :, edge_bins:-edge_bins].mean(dim=2)
        else:
            interior = roi_seq.mean(dim=2)
        outside = ctx_seq.mean(dim=2)
        return start_local, interior, end_local, outside

    @staticmethod
    def _expand_query(pooled_query, target):
        if pooled_query.dim() == 3 and pooled_query.size(1) == 1:
            pooled_query = pooled_query.squeeze(1)
        elif pooled_query.dim() > 2:
            pooled_query = pooled_query.reshape(pooled_query.size(0), -1, pooled_query.size(-1)).mean(dim=1)
        return pooled_query.unsqueeze(1).expand_as(target)

    @staticmethod
    def _geometry_features(base_coord):
        center = base_coord[..., 0:1]
        width = base_coord[..., 1:2].clamp(min=1e-6)
        start = (center - 0.5 * width).clamp(min=0.0, max=1.0)
        end = (center + 0.5 * width).clamp(min=0.0, max=1.0)
        left_margin = start
        right_margin = (1.0 - end).clamp(min=0.0, max=1.0)
        edge_balance = left_margin - right_margin
        center_offset = (center - 0.5).abs()
        return torch.cat(
            (
                center,
                width,
                start,
                end,
                left_margin,
                right_margin,
                edge_balance,
                center_offset,
            ),
            dim=-1,
        )

    def forward(
        self,
        shallow_roi_features,
        deep_roi_features,
        shallow_context_features,
        deep_context_features,
        pooled_query,
        base_coord=None,
    ):
        base_output = self.quality_head(
            shallow_roi_features=shallow_roi_features,
            deep_roi_features=deep_roi_features,
            shallow_context_features=shallow_context_features,
            deep_context_features=deep_context_features,
            pooled_query=pooled_query,
        )

        shallow_start, shallow_mid, shallow_end, shallow_out = self._split_local_windows(
            shallow_roi_features, shallow_context_features
        )
        deep_start, deep_mid, deep_end, deep_out = self._split_local_windows(
            deep_roi_features, deep_context_features
        )
        pooled_query = self._expand_query(pooled_query, shallow_start)

        start_contrast = deep_start - deep_mid
        end_contrast = deep_end - deep_mid
        if self.boundary_contrast_scale != 0.0:
            start_contrast = start_contrast + self.boundary_contrast_scale * (deep_start - deep_out)
            end_contrast = end_contrast + self.boundary_contrast_scale * (deep_end - deep_out)

        start_feat = torch.cat(
            (
                shallow_start,
                deep_start,
                deep_mid,
                start_contrast,
                shallow_start - pooled_query,
                deep_start - pooled_query,
            ),
            dim=-1,
        )
        end_feat = torch.cat(
            (
                shallow_end,
                deep_end,
                deep_mid,
                end_contrast,
                shallow_end - pooled_query,
                deep_end - pooled_query,
            ),
            dim=-1,
        )
        len_feat = torch.cat(
            (
                shallow_mid,
                deep_mid,
                deep_out,
                deep_end - deep_start,
                deep_mid - pooled_query,
                deep_mid - deep_out,
            ),
            dim=-1,
        )
        cover_feat = torch.cat(
            (
                shallow_mid,
                deep_mid,
                shallow_out,
                deep_out,
                deep_mid - pooled_query,
                deep_mid - deep_out,
            ),
            dim=-1,
        )

        start_logit = self.start_head(self.start_norm(start_feat))
        end_logit = self.end_head(self.end_norm(end_feat))
        len_logit = self.len_head(self.len_norm(len_feat))
        cover_logit = self.cover_head(self.cover_norm(cover_feat))

        geometry_feat = None
        if base_coord is not None:
            geometry_feat = self._geometry_features(base_coord.float())
        else:
            geometry_feat = start_logit.new_zeros(start_logit.shape[:-1] + (self.geometry_dim,))

        base_logit = self._safe_logit(base_output["pred_score"])
        fusion_feat = torch.cat(
            (
                base_logit,
                start_logit,
                end_logit,
                len_logit,
                cover_logit,
                base_output["pred_gate"],
                base_output["shallow_score"] - base_output["deep_score"],
            ),
            dim=-1,
        )
        fusion_delta = self.fusion_head(self.fusion_norm(fusion_feat))
        if self.quality_aggregate_type == 'evidence_mlp':
            quality_feat = torch.cat(
                (
                    fusion_feat,
                    start_logit - end_logit,
                    len_logit - cover_logit,
                    (start_logit - end_logit).abs(),
                    (len_logit - cover_logit).abs(),
                    geometry_feat,
                ),
                dim=-1,
            )
            quality_logit = self.quality_agg_head(self.quality_agg_norm(quality_feat))
        else:
            quality_logit = (start_logit + end_logit + len_logit + cover_logit) * 0.25
        if self.quality_gate_scale != 0.0:
            pred_score = torch.sigmoid(
                base_logit + self.fusion_scale * fusion_delta + self.quality_gate_scale * quality_logit
            )
        else:
            pred_score = torch.sigmoid(base_logit + self.fusion_scale * fusion_delta)

        residual_gate = torch.sigmoid(self.refine_gate_head(self.fusion_norm(fusion_feat)))
        if self.quality_gate_scale != 0.0:
            residual_gate = residual_gate * torch.sigmoid(self.quality_gate_scale * quality_logit)
        delta_s = torch.tanh(self.start_residual_head(self.start_norm(start_feat)))
        delta_e = torch.tanh(self.end_residual_head(self.end_norm(end_feat)))

        refined_coord = None
        if base_coord is not None:
            base_t1t2 = self._cw_to_t1t2(base_coord)
            base_width = base_coord[..., 1:2].clamp(min=1e-4)
            delta_s = delta_s * self.boundary_scale * base_width
            delta_e = delta_e * self.boundary_scale * base_width
            refined_start = (base_t1t2[..., 0:1] + residual_gate * delta_s).clamp(min=0.0, max=1.0)
            refined_end = (base_t1t2[..., 1:2] + residual_gate * delta_e).clamp(min=0.0, max=1.0)
            refined_end = torch.maximum(refined_end, refined_start + 1e-4)
            refined_start = torch.minimum(refined_start, refined_end - 1e-4)
            refined_t1t2 = torch.cat((refined_start, refined_end), dim=-1)
            refined_coord = self._t1t2_to_cw(refined_t1t2)

        base_output.update(
            {
                "pred_score": pred_score,
                "pred_q_start": torch.sigmoid(start_logit),
                "pred_q_end": torch.sigmoid(end_logit),
                "pred_q_len": torch.sigmoid(len_logit),
                "pred_q_cover": torch.sigmoid(cover_logit),
                "pred_quality_gate": torch.sigmoid(quality_logit),
                "pred_qbdc_residual": fusion_delta,
                "pred_refine_gate": residual_gate,
                "pred_delta_s": delta_s,
                "pred_delta_e": delta_e,
                "boundary_start_feat": deep_start,
                "boundary_end_feat": deep_end,
                "boundary_mid_feat": deep_mid,
            }
        )
        if refined_coord is not None:
            base_output["refined_coord"] = refined_coord
        return base_output

    def calibrate_moment(
        self,
        base_quality,
        cls_prob,
        qbdc_score,
        qbdc_gate,
        shallow_score,
        deep_score,
    ):
        return self.calibration_head.calibrate_moment(
            base_quality=base_quality,
            cls_prob=cls_prob,
            sdd_score=qbdc_score,
            sdd_gate=qbdc_gate,
            shallow_score=shallow_score,
            deep_score=deep_score,
        )


def _logit(p):
    return torch.logit(p.float(), eps=1e-6)


class QBDC(nn.Module):
    """Calibrate proposals after temporal RoIAlign, before NMS."""

    def __init__(self, dataset="charades", dims=256, roi_size=16):
        super().__init__()
        fusion, moment, self.quality_mix, self.moment_mix, self.bias = {
            "charades": (0.28, 0.28, 0.18, 0.12, 0.0),
            "tacos": (0.24, 0.32, 0.22, 0.16, 0.0),
        }[dataset]
        self.qbdc_head = QualityBoundaryDisambiguationHead(
            roi_size=roi_size,
            dims=dims,
            edge_bins=4,
            dropout=0.1,
            quality_aggregate_type="mean",
            quality_aggregate_hidden_dim=96,
            fusion_scale=fusion,
            moment_scale=moment,
            quality_gate_scale=0.0,
            boundary_scale=0.0,
        )

    def forward(
        self,
        shallow,
        deep,
        shallow_context,
        deep_context,
        query,
        coord,
        actionness,
        cls_prob,
    ):
        """Inputs are pooled features, normalized center/width and two probabilities."""
        head = self.qbdc_head
        shape = (*coord.shape[:2], head.roi_size * head.dims)
        if any(
            x.shape != shape for x in (shallow, deep, shallow_context, deep_context)
        ):
            raise ValueError(f"Expected flattened RoIs of shape {shape}")
        if actionness.shape != coord.shape[:2] or cls_prob.shape != actionness.shape:
            raise ValueError("Expected probabilities of shape [batch, proposals]")
        if coord.shape[-1] != 2 or query.shape != (shape[0], head.dims):
            raise ValueError("Expected coordinates [B,N,2] and pooled query [B,D]")

        out = head(
            shallow.float(),
            deep.float(),
            shallow_context.float() - shallow.float(),
            deep_context.float() - deep.float(),
            query.float(),
            coord.float(),
        )
        quality = out["pred_score"].squeeze(-1)
        moment = head.calibrate_moment(
            actionness.float(),
            cls_prob.float(),
            quality,
            out["pred_gate"].squeeze(-1),
            out["shallow_score"].squeeze(-1),
            out["deep_score"].squeeze(-1),
        )["moment_score"].squeeze(-1)
        mixed = torch.sigmoid(
            (1 - self.quality_mix) * _logit(actionness)
            + self.quality_mix * _logit(quality)
            + self.bias
        )
        calibrated = torch.sigmoid(
            (1 - self.moment_mix) * _logit(mixed) + self.moment_mix * _logit(moment)
        )
        score = torch.sigmoid(_logit(cls_prob) + _logit(calibrated))
        return dict(
            score=score,
            actionness=calibrated,
            quality=quality,
            moment=moment,
            components=torch.cat(
                [out["pred_q_" + k] for k in ("start", "end", "len", "cover")], -1
            ),
        )


class ActionnessCalibration(nn.Module):
    """Single-step calibration in Eq. 12, given the head's proposal quality."""

    def __init__(self, mix=0.17, bias=-0.02):
        super().__init__()
        self.mix = mix
        self.bias = nn.Parameter(torch.tensor(float(bias)))

    def forward(self, quality, actionness, cls_prob):
        """All inputs are probabilities of shape [B,N]."""
        if quality.shape != actionness.shape or quality.shape != cls_prob.shape:
            raise ValueError("Expected matching probability shapes")
        logits = (
            (1 - self.mix) * _logit(actionness) + self.mix * _logit(quality) + self.bias
        )
        return cls_prob * logits.sigmoid()
