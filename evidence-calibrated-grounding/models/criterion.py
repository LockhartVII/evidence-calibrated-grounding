# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import LOSSES, Parameter, build_loss
from .matcher import build_matcher
from .segment_ops import segment_cw_to_t1t2, segment_iou, segment_t1t2_to_cw, segment_giou
import einops
from .dn_components import accuracy

@LOSSES.register()
class SampledNCELoss(nn.Module):

    def __init__(self,
                 temperature=0.07,
                 max_scale=100,
                 learnable=False,
                 direction=('row', 'col'),
                 loss_weight=1.0):
        super(SampledNCELoss, self).__init__()

        scale = torch.Tensor([math.log(1 / temperature)])

        if learnable:
            self.scale = Parameter(scale)
        else:
            self.register_buffer('scale', scale)

        self.temperature = temperature
        self.max_scale = max_scale
        self.learnable = learnable
        self.direction = (direction, ) if isinstance(direction, str) else direction
        self.loss_weight = loss_weight

    def extra_repr(self):
        return ('temperature={}, max_scale={}, learnable={}, direction={}, loss_weight={}'
                .format(self.temperature, self.max_scale, self.learnable, self.direction,
                        self.loss_weight))

    def forward(self, i_sim, video_emb, video_msk, saliency, pos_clip):
        batch_size = video_emb.size(0)
        batch_inds = torch.arange(batch_size, device=video_emb.device)
        video_msk = video_msk.bool()
        pos_clip = pos_clip.long()

        pos_scores = saliency[batch_inds, pos_clip].unsqueeze(-1)
        loss_msk = (saliency <= pos_scores) & video_msk

        # Padding-aware NCE: select valid candidates before log_softmax.
        # This avoids log_softmax over all -inf rows/columns when fixed-window
        # batches contain heavily padded videos.
        scale = self.scale.exp().clamp(max=self.max_scale)
        i_sim = i_sim * scale

        loss = i_sim.sum() * 0.0

        if 'row' in self.direction:
            row_terms = []
            for b in range(batch_size):
                t = int(pos_clip[b].item())
                row_mask = loss_msk[b]
                if t >= row_mask.numel() or (not row_mask[t]) or int(row_mask.sum().item()) < 2:
                    continue
                target = int((row_mask.nonzero(as_tuple=False).squeeze(1) == t).nonzero(as_tuple=False)[0].item())
                row_terms.append(-F.log_softmax(i_sim[b, row_mask], dim=0)[target])
            if row_terms:
                loss = loss + torch.stack(row_terms).mean()

        if 'col' in self.direction:
            col_terms = []
            for b in range(batch_size):
                t = int(pos_clip[b].item())
                if t >= i_sim.size(1):
                    continue
                col_mask = loss_msk[:, t]
                if (not col_mask[b]) or int(col_mask.sum().item()) < 2:
                    continue
                target = int((col_mask.nonzero(as_tuple=False).squeeze(1) == b).nonzero(as_tuple=False)[0].item())
                col_terms.append(-F.log_softmax(i_sim[col_mask, t], dim=0)[target])
            if col_terms:
                loss = loss + torch.stack(col_terms).mean()

        loss = loss * self.loss_weight
        return loss

@LOSSES.register()
class BundleLoss(nn.Module):

    def __init__(self,
                 loss_cls=None,
                 loss_reg=None,
                 loss_actionness=None,
                 loss_qbdc=None,
                 loss_qbdc_moment=None,
                 loss_sal=None,
                 loss_video_cal=None,
                 loss_layer_cal=None,
                 rank_actionness_weight=0.0,
                 rank_actionness_start_epoch=0,
                 rank_actionness_margin=0.2,
                 rank_actionness_topk_neg=3,
                 rank_actionness_temperature=0.2,
                 rank_actionness_pos_iou_thr=0.5,
                 rank_actionness_neg_iou_thr=0.3,
                 focal_actionness_gamma=0.0,
                 focal_actionness_start_epoch=0,
                 cls_iou_aux_weight=0.0,
                 cls_iou_aux_start_epoch=0,
                 cls_iou_aux_pos_iou_thr=0.5,
                 cls_iou_aux_neg_iou_thr=0.3,
                 cls_iou_rank_weight=0.0,
                 cls_iou_rank_margin=0.2,
                 text_prop_contrast_weight=0.0,
                 text_prop_contrast_start_epoch=0,
                 text_prop_contrast_temperature=0.1,
                 text_prop_contrast_pos_iou_thr=0.5,
                 text_prop_contrast_neg_iou_thr=0.3,
                 text_prop_contrast_rank_fail_only=False,
                 text_prop_contrast_stop_epoch=-1,
                 text_prop_contrast_gap_max=0.2,
                 text_prop_contrast_hard_gamma=1.0,
                 qbdc_target='iou_len_boundary_center',
                 qbdc_overlong_weight=0.40,
                 qbdc_boundary_weight=0.12,
                 qbdc_center_weight=0.08,
                 qbdc_pairwise_weight=0.0,
                 qbdc_pairwise_margin=0.08,
                 qbdc_pairwise_min_gap=0.04,
                 qbdc_pairwise_topk=5,
                 qbdc_moment_pairwise_weight=0.0,
                 qbdc_moment_pairwise_margin=0.08,
                 qbdc_moment_pairwise_min_gap=0.04,
                 qbdc_moment_pairwise_topk=5,
                 qbdc_decomp_weight=0.0,
                 oracle_loss_weight=1.0):
        super(BundleLoss, self).__init__()

        self._loss_cls = build_loss(loss_cls)
        self._loss_reg = build_loss(loss_reg)
        self._loss_actionness = build_loss(loss_actionness)
        self._loss_qbdc = build_loss(loss_qbdc)
        self._loss_qbdc_moment = build_loss(loss_qbdc_moment)
        self._loss_sal = build_loss(loss_sal)
        self._loss_video_cal = build_loss(loss_video_cal)
        self._loss_layer_cal = build_loss(loss_layer_cal)


        weight_cls = loss_cls['loss_weight'] if loss_cls is not None else 0
        weight_reg = loss_reg['loss_weight'] if loss_reg is not None else 0
        self.matcher = build_matcher(cost_class=weight_cls, cost_seg=weight_reg, cost_iou=weight_reg)

        self.rank_actionness_weight = float(rank_actionness_weight)
        self.rank_actionness_start_epoch = int(rank_actionness_start_epoch)
        self.rank_actionness_margin = float(rank_actionness_margin)
        self.rank_actionness_topk_neg = int(rank_actionness_topk_neg)
        self.rank_actionness_temperature = float(rank_actionness_temperature)
        self.rank_actionness_pos_iou_thr = float(rank_actionness_pos_iou_thr)
        self.rank_actionness_neg_iou_thr = float(rank_actionness_neg_iou_thr)
        self.focal_actionness_gamma = float(focal_actionness_gamma)
        self.focal_actionness_start_epoch = int(focal_actionness_start_epoch)
        self.actionness_loss_weight = loss_actionness['loss_weight'] if loss_actionness is not None else 1.0
        self.cls_iou_aux_weight = float(cls_iou_aux_weight)
        self.cls_iou_aux_start_epoch = int(cls_iou_aux_start_epoch)
        self.cls_iou_aux_pos_iou_thr = float(cls_iou_aux_pos_iou_thr)
        self.cls_iou_aux_neg_iou_thr = float(cls_iou_aux_neg_iou_thr)
        self.cls_iou_rank_weight = float(cls_iou_rank_weight)
        self.cls_iou_rank_margin = float(cls_iou_rank_margin)
        self.text_prop_contrast_weight = float(text_prop_contrast_weight)
        self.text_prop_contrast_start_epoch = int(text_prop_contrast_start_epoch)
        self.text_prop_contrast_temperature = float(text_prop_contrast_temperature)
        self.text_prop_contrast_pos_iou_thr = float(text_prop_contrast_pos_iou_thr)
        self.text_prop_contrast_neg_iou_thr = float(text_prop_contrast_neg_iou_thr)
        self.text_prop_contrast_rank_fail_only = bool(text_prop_contrast_rank_fail_only)
        self.text_prop_contrast_stop_epoch = int(text_prop_contrast_stop_epoch)
        self.text_prop_contrast_gap_max = float(text_prop_contrast_gap_max)
        self.text_prop_contrast_hard_gamma = float(text_prop_contrast_hard_gamma)
        self.qbdc_target = qbdc_target
        self.qbdc_overlong_weight = float(qbdc_overlong_weight)
        self.qbdc_boundary_weight = float(qbdc_boundary_weight)
        self.qbdc_center_weight = float(qbdc_center_weight)
        self.qbdc_pairwise_weight = float(qbdc_pairwise_weight)
        self.qbdc_pairwise_margin = float(qbdc_pairwise_margin)
        self.qbdc_pairwise_min_gap = float(qbdc_pairwise_min_gap)
        self.qbdc_pairwise_topk = int(qbdc_pairwise_topk)
        self.qbdc_moment_pairwise_weight = float(qbdc_moment_pairwise_weight)
        self.qbdc_moment_pairwise_margin = float(qbdc_moment_pairwise_margin)
        self.qbdc_moment_pairwise_min_gap = float(qbdc_moment_pairwise_min_gap)
        self.qbdc_moment_pairwise_topk = int(qbdc_moment_pairwise_topk)
        self.qbdc_decomp_weight = float(qbdc_decomp_weight)
        self.oracle_loss_weight = float(oracle_loss_weight)

        # foreground and background classification
        self.foreground_label = 0
        self.background_label = 1
        self.eos_coef = 0.03
        empty_weight = torch.ones(2)
        empty_weight[-1] = self.eos_coef  # lower weight for background (index 1, foreground index 0)
        self.register_buffer('empty_weight', empty_weight)

        self.step = 0

    @staticmethod
    def _data_epoch(data):
        epoch = data.get('_epoch', 0)
        if torch.is_tensor(epoch):
            return int(epoch.detach().cpu().item())
        return int(epoch)

    def loss_rank_actionness(self, pred_actionness, gt_iou, data):
        """Listwise InfoNCE ranking for actionness proposal scores."""
        zero = pred_actionness.sum() * 0.0
        if (
            self.rank_actionness_weight <= 0
            or self.rank_actionness_temperature <= 0
            or self._data_epoch(data) < self.rank_actionness_start_epoch
        ):
            return zero

        terms = []
        for scores, ious in zip(pred_actionness, gt_iou):
            pos_mask = ious >= self.rank_actionness_pos_iou_thr
            neg_mask = ious < self.rank_actionness_neg_iou_thr
            valid_mask = pos_mask | neg_mask
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue

            logits = scores[valid_mask] / self.rank_actionness_temperature
            pos_logits = scores[pos_mask] / self.rank_actionness_temperature
            terms.append(-(torch.logsumexp(pos_logits, dim=0) - torch.logsumexp(logits, dim=0)))

        if not terms:
            return zero
        return torch.stack(terms).mean() * self.rank_actionness_weight

    def loss_actionness_value(self, pred_actionness, gt_iou, data):
        """Actionness IoU regression, optionally focal-weighted on hard proposals."""
        if (
            self.focal_actionness_gamma <= 0
            or self._data_epoch(data) < self.focal_actionness_start_epoch
        ):
            return self._loss_actionness(pred_actionness, gt_iou)

        error = (pred_actionness - gt_iou).abs()
        with torch.no_grad():
            focal_weight = error.pow(self.focal_actionness_gamma)
            focal_weight = focal_weight / (focal_weight.mean() + 1e-6)
        return (focal_weight * error).mean() * self.actionness_loss_weight

    def _proposal_gt_iou(self, src_segments, data):
        """Max IoU between each proposal and the GT moments from the same sample."""
        b, q, _ = src_segments.shape
        flat_segments = einops.rearrange(src_segments, 'b q c -> (b q) c')
        device = src_segments.device

        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']]
        if sum(sizes) == 0:
            return src_segments.new_zeros((b, q))

        tgt_seg = torch.cat([
            v[:s].to(device) / torch.as_tensor(d, device=device, dtype=src_segments.dtype)
            for v, d, s in zip(data['boundary'], data['duration'], sizes)
        ])
        iou_mat = segment_iou(segment_cw_to_t1t2(flat_segments), tgt_seg)
        iou_mat = iou_mat.view(b, q, -1)
        gt_iou = torch.cat([c[i].max(dim=-1)[0] for i, c in enumerate(iou_mat.split(sizes, -1))], 0)
        return gt_iou.view(b, q).detach()

    @staticmethod
    def _apply_qbdc_quality_formula(gt_iou, overlong_penalty, boundary_gap, center_gap,
                                    overlong_weight, boundary_weight, center_weight, target_type):
        if target_type == 'iou':
            return gt_iou.clamp(min=0.0, max=1.0)
        if target_type == 'iou_len_boundary_center':
            penalty = (
                overlong_weight * overlong_penalty
                + boundary_weight * boundary_gap
                + center_weight * center_gap
            )
            return (gt_iou * torch.exp(-penalty)).clamp(min=0.0, max=1.0)
        raise ValueError(f"Unsupported QBDC target type: {target_type}")

    def _proposal_quality_targets(self, src_segments, data):
        """Objective proposal quality targets for QBDC, independent of Hungarian matching."""
        b, q, _ = src_segments.shape
        flat_segments = einops.rearrange(src_segments, 'b q c -> (b q) c')
        device = src_segments.device
        dtype = src_segments.dtype

        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']]
        if sum(sizes) == 0:
            zero = src_segments.new_zeros((b, q))
            return {
                'gt_iou': zero,
                'quality_target': zero,
                'pred_t1t2_flat': segment_cw_to_t1t2(flat_segments),
                'matched_gt_flat': flat_segments.new_zeros((b * q, 2)),
            }

        tgt_list = [
            v[:s].to(device=device, dtype=dtype)
            / torch.as_tensor(d, device=device, dtype=dtype)
            for v, d, s in zip(data['boundary'], data['duration'], sizes)
        ]
        tgt_seg = torch.cat(tgt_list)
        pred_t1t2 = segment_cw_to_t1t2(flat_segments)
        iou_mat = segment_iou(pred_t1t2, tgt_seg).view(b, q, -1)

        gt_iou_list = []
        matched_gt_list = []
        for i, c in enumerate(iou_mat.split(sizes, -1)):
            best_iou, best_idx = c[i].max(dim=-1)
            gt_iou_list.append(best_iou)
            matched_gt_list.append(tgt_list[i][best_idx])
        gt_iou = torch.cat(gt_iou_list, dim=0)
        matched_gt = torch.cat(matched_gt_list, dim=0)

        pred_len = (pred_t1t2[:, 1] - pred_t1t2[:, 0]).clamp(min=1e-6)
        gt_len = (matched_gt[:, 1] - matched_gt[:, 0]).clamp(min=1e-6)
        overlong_penalty = (pred_len / gt_len).log().clamp(min=0.0)
        boundary_gap = (
            (pred_t1t2[:, 0] - matched_gt[:, 0]).abs()
            + (pred_t1t2[:, 1] - matched_gt[:, 1]).abs()
        ) / (2.0 * gt_len)
        pred_center = 0.5 * (pred_t1t2[:, 0] + pred_t1t2[:, 1])
        gt_center = 0.5 * (matched_gt[:, 0] + matched_gt[:, 1])
        center_gap = (pred_center - gt_center).abs() / gt_len
        quality_target = self._apply_qbdc_quality_formula(
            gt_iou,
            overlong_penalty,
            boundary_gap,
            center_gap,
            self.qbdc_overlong_weight,
            self.qbdc_boundary_weight,
            self.qbdc_center_weight,
            self.qbdc_target,
        )
        return {
            'gt_iou': gt_iou.view(b, q).detach(),
            'quality_target': quality_target.view(b, q).detach(),
            'pred_t1t2_flat': pred_t1t2,
            'matched_gt_flat': matched_gt.detach(),
        }

    def _qbdc_decomposed_targets(self, targets):
        pred_t1t2 = targets['pred_t1t2_flat']
        matched_gt = targets['matched_gt_flat']
        gt_iou = targets['gt_iou'].reshape(-1)

        gt_len = (matched_gt[:, 1] - matched_gt[:, 0]).clamp(min=1e-6)
        pred_len = (pred_t1t2[:, 1] - pred_t1t2[:, 0]).clamp(min=1e-6)
        start_gap = (pred_t1t2[:, 0] - matched_gt[:, 0]).abs() / gt_len
        end_gap = (pred_t1t2[:, 1] - matched_gt[:, 1]).abs() / gt_len
        len_gap = (pred_len / gt_len).log().abs()
        return {
            'q_start': torch.exp(-start_gap).clamp(min=0.0, max=1.0),
            'q_end': torch.exp(-end_gap).clamp(min=0.0, max=1.0),
            'q_len': torch.exp(-len_gap).clamp(min=0.0, max=1.0),
            'q_cover': gt_iou.clamp(min=0.0, max=1.0),
        }

    def _best_iou_cls_masks(self, gt_iou):
        """One positive per sample: the best-IoU proposal if it is good enough."""
        best_iou, best_idx = gt_iou.max(dim=1)
        pos_mask = torch.zeros_like(gt_iou, dtype=torch.bool)
        valid_pos = best_iou >= self.cls_iou_aux_pos_iou_thr
        if valid_pos.any():
            rows = torch.arange(gt_iou.size(0), device=gt_iou.device)[valid_pos]
            pos_mask[rows, best_idx[valid_pos]] = True
        neg_mask = gt_iou < self.cls_iou_aux_neg_iou_thr
        neg_mask = neg_mask & ~pos_mask
        return pos_mask, neg_mask

    def loss_cls_iou_aux(self, data, src_logits):
        """Best-IoU foreground supervision independent of Hungarian matching."""
        zero = src_logits.sum() * 0.0
        if (
            self.cls_iou_aux_weight <= 0
            or self._data_epoch(data) < self.cls_iou_aux_start_epoch
        ):
            return zero

        assert 'out_coord' in data
        gt_iou = self._proposal_gt_iou(data['out_coord'], data).to(src_logits.device)
        pos_mask, neg_mask = self._best_iou_cls_masks(gt_iou)
        valid_mask = pos_mask | neg_mask
        if valid_mask.sum() == 0:
            return zero

        cls_logit = src_logits[..., self.foreground_label] - src_logits[..., self.background_label]
        cls_target = pos_mask.float()
        loss = F.binary_cross_entropy_with_logits(
            cls_logit[valid_mask].float(),
            cls_target[valid_mask].float(),
        )
        return loss * self.cls_iou_aux_weight

    def loss_cls_iou_rank(self, data, src_logits):
        """Rank the best-IoU proposal above high-scoring low-IoU negatives."""
        zero = src_logits.sum() * 0.0
        if (
            self.cls_iou_rank_weight <= 0
            or self._data_epoch(data) < self.cls_iou_aux_start_epoch
        ):
            return zero

        assert 'out_coord' in data
        gt_iou = self._proposal_gt_iou(data['out_coord'], data).to(src_logits.device)
        pos_mask, neg_mask = self._best_iou_cls_masks(gt_iou)
        cls_logit = src_logits[..., self.foreground_label] - src_logits[..., self.background_label]

        terms = []
        for scores, pos, neg in zip(cls_logit, pos_mask, neg_mask):
            if pos.sum() == 0 or neg.sum() == 0:
                continue
            pos_score = scores[pos].max()
            hard_neg_score = scores[neg].max()
            terms.append(F.softplus(hard_neg_score - pos_score + self.cls_iou_rank_margin))

        if not terms:
            return zero
        return torch.stack(terms).mean() * self.cls_iou_rank_weight

    def loss_text_prop_contrast(self, data):
        """Align decoder proposal features with the query by objective IoU.

        This bypasses cls/actionness heads: high-IoU proposals should be more
        similar to the pooled query feature than low-IoU proposals.
        """
        assert 'decoder_hs' in data
        assert 'query_emb' in data
        assert 'out_coord' in data
        decoder_hs = data['decoder_hs']
        query_emb = data['query_emb']
        if query_emb.dim() == 3 and query_emb.size(1) == 1:
            query_emb = query_emb.squeeze(1)
        zero = decoder_hs.sum() * 0.0
        epoch = self._data_epoch(data)
        if (
            self.text_prop_contrast_weight <= 0
            or self.text_prop_contrast_temperature <= 0
            or epoch < self.text_prop_contrast_start_epoch
            or (self.text_prop_contrast_stop_epoch >= 0 and epoch > self.text_prop_contrast_stop_epoch)
        ):
            return zero

        gt_iou = self._proposal_gt_iou(data['out_coord'], data).to(decoder_hs.device)
        if decoder_hs.shape[:2] != gt_iou.shape:
            raise RuntimeError(
                "decoder_hs/gt_iou shape mismatch: "
                f"decoder_hs={tuple(decoder_hs.shape)} gt_iou={tuple(gt_iou.shape)}"
            )
        if query_emb.dim() != 2 or query_emb.shape[0] != decoder_hs.shape[0]:
            raise RuntimeError(
                "query_emb shape mismatch: "
                f"query_emb={tuple(query_emb.shape)} decoder_hs={tuple(decoder_hs.shape)}"
            )

        proposal_feat = F.normalize(decoder_hs.float(), dim=-1)
        text_feat = F.normalize(query_emb.float(), dim=-1)
        sim = torch.einsum('bqd,bd->bq', proposal_feat, text_feat)

        sample_weights = None
        if self.text_prop_contrast_rank_fail_only:
            if 'out_class' not in data or 'out_iou' not in data:
                raise RuntimeError(
                    "rank-fail text contrast needs out_class and out_iou in data"
                )
            with torch.no_grad():
                out_class = data['out_class'].to(decoder_hs.device)
                out_iou = data['out_iou'].to(decoder_hs.device).squeeze(-1)
                if out_class.shape[:2] != gt_iou.shape or out_iou.shape != gt_iou.shape:
                    raise RuntimeError(
                        "rank-fail text contrast score shape mismatch: "
                        f"out_class={tuple(out_class.shape)} out_iou={tuple(out_iou.shape)} "
                        f"gt_iou={tuple(gt_iou.shape)}"
                    )
                cls_prob = out_class.softmax(-1)[..., self.foreground_label]
                proposal_score = (cls_prob.clamp_min(0) * out_iou.clamp_min(0)).sqrt()
                top_score, top_idx = proposal_score.max(dim=1)
                rows = torch.arange(gt_iou.size(0), device=gt_iou.device)
                top_iou = gt_iou[rows, top_idx]
                best_iou, best_idx = gt_iou.max(dim=1)
                best_score = proposal_score[rows, best_idx]
                score_gap = (top_score - best_score).clamp_min(0)
                rank_fail = (top_iou < self.text_prop_contrast_pos_iou_thr) & (
                    best_iou >= self.text_prop_contrast_pos_iou_thr)
                if self.text_prop_contrast_gap_max > 0:
                    rank_fail = rank_fail & (score_gap > 0) & (score_gap <= self.text_prop_contrast_gap_max)
                else:
                    rank_fail = rank_fail & (score_gap > 0)
                hardness = score_gap
                if self.text_prop_contrast_hard_gamma > 0:
                    hardness = hardness.pow(self.text_prop_contrast_hard_gamma)
                sample_weights = torch.where(rank_fail, hardness, torch.zeros_like(hardness))

        terms = []
        term_weights = []
        for sample_idx, (scores, ious) in enumerate(zip(sim, gt_iou)):
            pos_mask = ious >= self.text_prop_contrast_pos_iou_thr
            neg_mask = ious < self.text_prop_contrast_neg_iou_thr
            valid_mask = pos_mask | neg_mask
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue
            logits = scores[valid_mask] / self.text_prop_contrast_temperature
            pos_logits = scores[pos_mask] / self.text_prop_contrast_temperature
            terms.append(-(torch.logsumexp(pos_logits, dim=0) - torch.logsumexp(logits, dim=0)))
            if sample_weights is not None:
                term_weights.append(sample_weights[sample_idx])

        if not terms:
            return zero
        losses = torch.stack(terms)
        if sample_weights is not None:
            weights = torch.stack(term_weights).to(losses.device)
            if weights.sum() <= 0:
                return zero
            return (losses * weights).mean() * self.text_prop_contrast_weight
        return losses.mean() * self.text_prop_contrast_weight

    def loss_oracle_reg_iou(self, data, output, sufix=''):
        """Boundary loss for the proposal with the best real IoU per GT.

        This loss intentionally bypasses Hungarian matching. It is used by the
        online adapter path so the video adapter is guided by objective proposal
        quality instead of the model's current assignment preference.
        """
        assert 'out_coord' in data
        src_all = data['out_coord']
        device = src_all.device
        dtype = src_all.dtype
        zero = src_all.sum() * 0.0

        selected_src = []
        selected_tgt = []
        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']]

        for b, (boundary, duration, size) in enumerate(zip(data['boundary'], data['duration'], sizes)):
            if size == 0:
                continue
            duration_t = torch.as_tensor(duration, device=device, dtype=dtype)
            tgt_t1t2 = boundary[:size].to(device=device, dtype=dtype) / duration_t
            tgt_cw = segment_t1t2_to_cw(tgt_t1t2)
            src = src_all[b]

            # IoU matrix: num_queries x num_gt. Select the best query for each GT.
            iou_mat = segment_iou(segment_cw_to_t1t2(src), tgt_t1t2)
            best_query = iou_mat.argmax(dim=0)
            selected_src.append(src[best_query])
            selected_tgt.append(tgt_cw)

        if not selected_src:
            output['loss_oracle_reg' + sufix] = zero
            output['loss_oracle_iou' + sufix] = zero
            return output

        src_segments = torch.cat(selected_src, dim=0)
        tgt_seg = torch.cat(selected_tgt, dim=0)

        output['loss_oracle_reg' + sufix] = F.l1_loss(src_segments, tgt_seg, reduction='none').mean()
        loss_iou = 1 - torch.diag(segment_giou(
            segment_cw_to_t1t2(src_segments),
            segment_cw_to_t1t2(tgt_seg)))
        output['loss_oracle_iou' + sufix] = loss_iou.mean()
        return output

    def loss_cls(self, data, output, indices, sufix, log=True, aux_outputs=None, num_segments=0):
        """Classification loss
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_segments]

        data['boundary'] has shape B, (n1+n2+...),2 where (n1+n2+...) is the total number of segments (with possible padding inf)
        """
        if aux_outputs is None:
            assert 'out_class' in data
            src_logits = data['out_class']  # B, num_queries, C where C=2
        else:
            src_logits = aux_outputs['out_class']

        idx = self._get_src_permutation_idx(indices)

        target_classes = torch.full(src_logits.shape[:2], self.background_label, dtype=torch.int64, device=src_logits.device)   # B, num_queries (the default values is 0, the no-action class)
        target_classes[idx] = self.foreground_label  # Mark as the first class (action-class)

        loss_cls = F.cross_entropy(src_logits.transpose(1, 2).float(), target_classes, self.empty_weight, reduction="none")
        loss_cls = loss_cls.mean()
        output['loss_cls' + sufix] = loss_cls
        if aux_outputs is None:
            output['loss_cls_iou_aux' + sufix] = self.loss_cls_iou_aux(data, src_logits)
            output['loss_cls_iou_rank' + sufix] = self.loss_cls_iou_rank(data, src_logits)
            output['loss_text_prop_contrast' + sufix] = self.loss_text_prop_contrast(data)

        if log:
            output['class_error'] = 100 - accuracy(src_logits[idx], self.foreground_label)[0]

        return output


    def loss_reg(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        """Compute the losses related to the segmentes, the L1 regression loss and the IoU loss
           targets dicts must contain the key "segments" containing a tensor of dim [nb_target_segments, 2]
           The target segments are expected in format (center, width), normalized by the video length.
        """
        idx = self._get_src_permutation_idx(indices)

        if aux_outputs is None:
            assert 'out_coord' in data
            src_segments = data['out_coord'][idx]   # B * selected_num_queries, 2
        else:
            src_segments = aux_outputs['out_coord'][idx]

        # Filter out all the GT segments that are not padding, and normalize and compute the center-width format
        tgt_seg = torch.cat([t[i] / d for t, d, (_, i) in zip(data['boundary'], data['duration'], indices)], dim=0)  # B * selected_num_queries, 2
        tgt_seg = segment_t1t2_to_cw(tgt_seg)   # shape: batch_ngt, 2

        loss_segment = F.l1_loss(src_segments, tgt_seg, reduction='none') #self._loss_reg(src_segments, tgt_seg)
        output['loss_reg' + sufix] = loss_segment.mean() #* 4.0

        loss_iou = 1 - torch.diag(segment_giou(
            segment_cw_to_t1t2(src_segments),
            segment_cw_to_t1t2(tgt_seg)))  # B*selected_num_queries

        output['loss_iou' + sufix] = loss_iou.mean()


        return output


    def loss_actionness_all(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        """Compute the actionness regression loss
           targets dicts must contain the key "segments" containing a tensor of dim [nb_target_segments, 2]
           The target segments are expected in format (center, width), normalized by the video length.
        """

        # IMPORTANT: FOR NOW DON'T APPLY INTERMEDIATE LOSSES HERE...

        if aux_outputs is None:
            assert 'out_coord' in data
            assert 'out_iou' in data
            src_segments = einops.rearrange(data['out_coord'], 'b q c -> (b q) c')  # B * num_queries, 2
            pred_actionness = data['out_iou']   # B * num_queries * 1
        else:
            src_segments = einops.rearrange(aux_outputs['out_coord'], 'b q c -> (b q) c')
            pred_actionness = aux_outputs['out_iou']

        b,q,_ = data['out_iou'].shape

        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']]
        tgt_seg = torch.cat([v[:s]/d for v, d, s in zip(data['boundary'], data['duration'], sizes)])  # (segs_batch_elem1 + segs_batch_elem2 + ...) , 2 = batch_ngt, 2

        iou_mat = segment_iou(segment_cw_to_t1t2(src_segments), tgt_seg)    #shape: B * num_queries, batch_ngt
        iou_mat = iou_mat.view(b, q, -1).cpu()   # [bs, nq, batch_ngt]

        gt_iou = torch.cat([c[i].max(dim=-1)[0] for i, c in enumerate(iou_mat.split(sizes, -1))], 0)

        pred_actionness = data['out_iou']   # B * num_queries * 1
        pred_actionness_2d = pred_actionness.squeeze(-1)
        gt_iou_2d = gt_iou.view(b, q).detach().to(pred_actionness_2d.device)
        pred_actionness = einops.rearrange(pred_actionness, 'b q c -> (b q) c').squeeze(-1)
        loss_actionness = self.loss_actionness_value(pred_actionness.flatten(-1), gt_iou_2d.view(-1), data)

        output['loss_actionness' + sufix] = loss_actionness
        if aux_outputs is None:
            output['loss_rank_actionness' + sufix] = self.loss_rank_actionness(
                pred_actionness_2d, gt_iou_2d, data)

        return output

    def _qbdc_pairwise_loss(self, data, pred_score, quality_target, weight, margin, min_gap, topk):
        if weight <= 0:
            return pred_score.sum() * 0.0
        if 'fused_score' in data:
            rank_score = data['fused_score'].detach()
        elif 'out_class' in data and 'merged_quality' in data:
            with torch.no_grad():
                cls_prob = data['out_class'].softmax(-1)[..., self.foreground_label].to(pred_score.device)
                rank_score = (cls_prob.clamp_min(0) * data['merged_quality'].to(pred_score.device).clamp_min(0)).sqrt()
        else:
            rank_score = pred_score.detach()
        topk = min(int(topk), rank_score.size(1))
        if topk <= 1:
            return pred_score.sum() * 0.0

        topk_idx = rank_score.detach().topk(topk, dim=1).indices
        pred_topk = pred_score.gather(1, topk_idx)
        target_topk = quality_target.detach().to(pred_score.device).gather(1, topk_idx)

        pair_losses = []
        for i in range(topk):
            for j in range(topk):
                if i == j:
                    continue
                target_gap = target_topk[:, j] - target_topk[:, i]
                valid = target_gap > min_gap
                if valid.any():
                    pred_gap = pred_topk[:, j] - pred_topk[:, i]
                    pair_losses.append((F.relu(margin - pred_gap)[valid] * target_gap[valid]).mean())
        if not pair_losses:
            return pred_score.sum() * 0.0
        return torch.stack(pair_losses).mean() * weight

    def loss_qbdc_all(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        if self._loss_qbdc is None or aux_outputs is not None or 'out_qbdc' not in data:
            return output

        targets = self._proposal_quality_targets(data['out_coord'], data)
        pred_qbdc = data['out_qbdc'].squeeze(-1)
        quality_target = targets['quality_target'].to(pred_qbdc.device)
        output['loss_qbdc' + sufix] = self._loss_qbdc(
            pred_qbdc.reshape(-1),
            quality_target.reshape(-1).detach(),
        )

        output['loss_qbdc_pairwise' + sufix] = self._qbdc_pairwise_loss(
            data,
            pred_qbdc,
            quality_target,
            self.qbdc_pairwise_weight,
            self.qbdc_pairwise_margin,
            self.qbdc_pairwise_min_gap,
            self.qbdc_pairwise_topk,
        )

        qbdc_output = data.get('qbdc_output', None)
        if self.qbdc_decomp_weight > 0 and qbdc_output is not None:
            decomp_targets = self._qbdc_decomposed_targets(targets)
            component_losses = []
            for pred_key, target_key in (
                ('pred_q_start', 'q_start'),
                ('pred_q_end', 'q_end'),
                ('pred_q_len', 'q_len'),
                ('pred_q_cover', 'q_cover'),
            ):
                if pred_key in qbdc_output:
                    pred = qbdc_output[pred_key].reshape(-1)
                    target = decomp_targets[target_key].detach().to(pred.device)
                    component_losses.append(F.l1_loss(pred, target))
            if component_losses:
                output['loss_qbdc_decomp' + sufix] = (
                    torch.stack(component_losses).mean() * self.qbdc_decomp_weight
                )
        return output

    def loss_qbdc_moment_all(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        if self._loss_qbdc_moment is None or aux_outputs is not None or 'out_qbdc_moment' not in data:
            return output

        targets = self._proposal_quality_targets(data['out_coord'], data)
        pred_qbdc_moment = data['out_qbdc_moment'].squeeze(-1)
        quality_target = targets['quality_target'].to(pred_qbdc_moment.device)
        output['loss_qbdc_moment' + sufix] = self._loss_qbdc_moment(
            pred_qbdc_moment.reshape(-1),
            quality_target.reshape(-1).detach(),
        )
        output['loss_qbdc_moment_pairwise' + sufix] = self._qbdc_pairwise_loss(
            data,
            pred_qbdc_moment,
            quality_target,
            self.qbdc_moment_pairwise_weight,
            self.qbdc_moment_pairwise_margin,
            self.qbdc_moment_pairwise_min_gap,
            self.qbdc_moment_pairwise_topk,
        )
        return output


    def loss_actionness_positives(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        """Compute the actionness regression loss
           targets dicts must contain the key "segments" containing a tensor of dim [nb_target_segments, 2]
           The target segments are expected in format (center, width), normalized by the video length.
        """

        idx = self._get_src_permutation_idx(indices)

        if aux_outputs is None:
            assert 'out_coord' in data
            src_segments = data['out_coord'][idx]   # B * selected_num_queries, 2
        else:
            src_segments = aux_outputs['out_coord'][idx]

        # Filter out all the GT segments that are not padding, and normalize and compute the center-width format
        tgt_seg = torch.cat([t[i] / d for t, d, (_, i) in zip(data['boundary'], data['duration'], indices)], dim=0)  # B * selected_num_queries, 2
        tgt_seg = segment_t1t2_to_cw(tgt_seg)   # shape: batch_ngt, 2

        # Compute the IOU of each of the matched queries with its corresponding GT segment
        iou_scores = torch.diag(segment_iou(
            segment_cw_to_t1t2(src_segments),
            segment_cw_to_t1t2(tgt_seg)))  # B*selected_num_queries


        pred_actionness = data['out_iou'][idx].squeeze(-1)   # selected_queries
        loss_actionness = self._loss_actionness(pred_actionness, iou_scores.detach().to(pred_actionness.device))

        output['loss_actionness' + sufix] = loss_actionness

        return output


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def loss_sal(self, data, output, sufix, aux_outputs=None):
        pred_sal_scores = data['pred_sal_scores'][-1]   # Apply the loss only on the last saliency score
        video_emb = data['video_emb']
        video_msk = data['video_msk']

        saliency = data['saliency']
        pos_clip = data['pos_clip'][:, 0]

        # 1) Apply the SampledNCE ranking loss
        output['loss_sal' + sufix] = self._loss_sal(pred_sal_scores,
                                                    video_emb,
                                                    video_msk,
                                                    saliency,
                                                    pos_clip)
        return output


    def loss_cal(self, data, output, sufix, aux_outputs=None):
        pos_clip = data['pos_clip'][:, 0]

        batch_inds = torch.arange(pos_clip.size(0), device=pos_clip.device)

        coll_v_emb, coll_q_emb = [], []
        for v_emb, q_emb in zip(data['coll_v'], data['coll_q']):
            v_emb_pos = v_emb[batch_inds, pos_clip]
            q_emb_pos = q_emb[:, 0]

            coll_v_emb.append(v_emb_pos)
            coll_q_emb.append(q_emb_pos)

        v_emb = torch.stack(coll_v_emb)
        q_emb = torch.stack(coll_q_emb)

        output['loss_video_cal' + sufix] = self._loss_video_cal(v_emb, q_emb)

        v_emb = torch.stack(coll_v_emb, dim=1)
        q_emb = torch.stack(coll_q_emb, dim=1)
        output['loss_layer_cal' + sufix] = self._loss_layer_cal(v_emb, q_emb)

        return output

    def loss_reconstruction(self, data, output, sufix, aux_outputs=None):
        if 'mask_dict' in data:
            mask_dict = data['mask_dict']

            output_known_class, output_known_coord, _ = mask_dict['output_known_lbs_bboxes']
            known_labels, known_bboxs = mask_dict['known_lbs_bboxes']
            map_known_indice = mask_dict['map_known_indice']

            known_indice = mask_dict['known_indice']

            batch_idx = mask_dict['batch_idx']
            bid = batch_idx[known_indice]

            if 'aux_outputs' in data:
                # Compute the reconstruction loss for all the levels

                for i in range(len(output_known_class)):
                    output_known_class_aux = output_known_class[i]  # B, noisy_gt_object_i, 2
                    output_known_coord_aux = output_known_coord[i]  # B, noisy_gt_objects_i, 2
                    # known_labels has shape(noisy_gt_objects_1 + noisy_gt_objects_2 + ...)
                    # known_bboxs has shape(noisy_gt_objects_1 + noisy_gt_objects_2 + ...), 2

                    if len(output_known_class_aux) > 0:
                        output_known_class_aux = output_known_class_aux[(bid, map_known_indice)]   # B*num_queries, 2
                        output_known_coord_aux = output_known_coord_aux[(bid, map_known_indice)]   # B*num_queries, 2

                    # Compute the regressoin loss
                    loss_reg = F.l1_loss(output_known_coord_aux, known_bboxs, reduction='none').mean()

                    loss_iou = 1 - torch.diag(segment_giou(
                        segment_cw_to_t1t2(output_known_coord_aux),
                        segment_cw_to_t1t2(known_bboxs)))
                    loss_iou = loss_iou.mean()

                    output['loss_reconstr_reg_interm_'+str(i)+sufix] = loss_reg
                    output['loss_reconstr_iou_interm_'+str(i)+sufix] = loss_iou
            else:
                # Compute it only for the last one

                # Keep only the final representation, and not all the intermediate ones
                output_known_class = output_known_class[-1]  # B, noisy_gt_object_i, 2
                output_known_coord = output_known_coord[-1]  # B, noisy_gt_objects_i, 2

                if len(output_known_class) > 0:
                    output_known_class = output_known_class[(bid, map_known_indice)]   # B, num_queries, 1
                    output_known_coord = output_known_coord[(bid, map_known_indice)]   # B, num_queries, 2

                # Compute the regressoin loss
                loss_reg = F.l1_loss(output_known_coord, known_bboxs, reduction='none').mean()

                loss_iou = 1 - torch.diag(segment_giou(
                    segment_cw_to_t1t2(output_known_coord),
                    segment_cw_to_t1t2(known_bboxs)))
                loss_iou = loss_iou.mean()

                output['loss_reconstr_reg'+sufix] = loss_reg
                output['loss_reconstr_iou'+sufix] = loss_iou

        return output


    def get_loss(self, data, output, indices, aux_outputs=None, sufix='', losses=[], num_segments=0):
        if self._loss_reg is not None and 'loss_reg' in losses:
            output = self.loss_reg(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)

        if self._loss_cls is not None and 'loss_cls' in losses:
            output = self.loss_cls(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)

        if self._loss_actionness is not None and 'loss_actionness' in losses:
            output = self.loss_actionness_all(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)

        if self._loss_qbdc is not None and 'loss_qbdc' in losses:
            output = self.loss_qbdc_all(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)

        if self._loss_qbdc_moment is not None and 'loss_qbdc_moment' in losses:
            output = self.loss_qbdc_moment_all(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)

        if self._loss_sal is not None and 'loss_sal' in losses:
            output = self.loss_sal(data, output, sufix=sufix, aux_outputs=aux_outputs)

        if (self._loss_video_cal is not None or self._loss_layer_cal is not None) and 'loss_cal' in losses:
            output = self.loss_cal(data, output, sufix=sufix, aux_outputs=aux_outputs)

        if 'loss_reconstruction' in losses:
            output = self.loss_reconstruction(data, output, sufix=sufix, aux_outputs=aux_outputs)

        return output

    def forward(self, data, output, use_dn_detr=True):
        if self.train:
            self.step += 1

        num_segments = sum([v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']])

        # Compute the matcher indices, and also the main model losses
        indices = self.matcher(data, output)
        loss_names = ['loss_cls', 'loss_reg', 'loss_actionness', 'loss_qbdc', 'loss_qbdc_moment', 'loss_sal', 'loss_cal']

        if use_dn_detr:
            loss_names.append('loss_reconstruction')

        output = self.get_loss(data, output, indices, losses=loss_names, num_segments=num_segments)
        if self.oracle_loss_weight > 0:
            output = self.loss_oracle_reg_iou(data, output)
            if self.oracle_loss_weight != 1.0:
                output['loss_oracle_reg'] = output['loss_oracle_reg'] * self.oracle_loss_weight
                output['loss_oracle_iou'] = output['loss_oracle_iou'] * self.oracle_loss_weight

        if 'aux_outputs' in data:
            aux_outputs = data['aux_outputs']
            for i, aux in enumerate(aux_outputs):
                indices = self.matcher(data, output, aux_outputs=aux)

                losses = []
                if self._loss_cls is not None:
                    losses.append('loss_cls')
                if self._loss_reg is not None:
                    losses.append('loss_reg')
                output = self.get_loss(data, output, indices, aux_outputs=aux, sufix=f'_interm_{i}', losses=losses, num_segments=num_segments)

        return output
