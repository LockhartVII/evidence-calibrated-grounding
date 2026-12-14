# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS, build_loss, build_model
from .diagnostics import tensor_stats
from .segment_ops import segment_cw_to_t1t2
import copy
import einops

from .transformer_dn import Transformer
from .ops.roi_align import ROIAlign
from .dn_components import inverse_sigmoid, prepare_for_dn, dn_post_process
from .proposals import QualityBoundaryDisambiguationHead

_CLIP_ARCHS = {
    'ViT-B/32': (768, 512, 50),
    'ViT-B/16': (768, 512, 197),
    'ViT-L/14': (1024, 768, 50),
    'ViT-L/14-336px': (1024, 768, 577),
    'internVideo-1B': (768, 1024, 50), # In this version, we don't take the CLS. We apply a learnable pooling that outputs a dimension 768. Problem: The pooling was only learned for the last level
}


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k)
                                    for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.dropout(F.relu(layer(x)), 0.0) if i < self.num_layers - 1 else layer(x)
        return x


def _batch_context(data, video_msk=None):
    parts = []
    if video_msk is not None and torch.is_tensor(video_msk):
        parts.append(f"video_valid={video_msk.sum(dim=1).detach().cpu().tolist()}")
    if "duration" in data and torch.is_tensor(data["duration"]):
        parts.append(f"duration={data['duration'].detach().cpu().tolist()}")
    if "window_valid_chunks" in data and torch.is_tensor(data["window_valid_chunks"]):
        parts.append(f"window_valid_chunks={data['window_valid_chunks'].detach().cpu().tolist()}")
    if "window_start_frame" in data and torch.is_tensor(data["window_start_frame"]):
        parts.append(f"window_start_frame={data['window_start_frame'].detach().cpu().tolist()}")
    labels = data.get("label", None)
    if isinstance(labels, list):
        qids = []
        vids = []
        for label in labels[:8]:
            if isinstance(label, dict):
                qids.append(label.get("qid", label.get("query_id", None)))
                vids.append(label.get("vid", None))
        parts.append(f"qid={qids}")
        parts.append(f"vid={vids}")
    return " ".join(parts)


def _check_finite_or_raise(name, tensor, data=None, video_msk=None):
    if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
        context = _batch_context(data or {}, video_msk)
        suffix = f" | {context}" if context else ""
        raise RuntimeError("Non-finite tensor: " + tensor_stats(name, tensor) + suffix)


def _check_coord_or_raise(name, coord, data=None, video_msk=None):
    _check_finite_or_raise(name, coord, data, video_msk)
    if not torch.is_tensor(coord):
        return
    seg = segment_cw_to_t1t2(coord.reshape(-1, 2))
    invalid = seg[:, 1] < seg[:, 0]
    if invalid.any():
        context = _batch_context(data or {}, video_msk)
        bad_cw = coord.reshape(-1, 2)[invalid][:8].detach().cpu().tolist()
        bad_t1t2 = seg[invalid][:8].detach().cpu().tolist()
        suffix = f" | {context}" if context else ""
        raise RuntimeError(
            "Invalid finite coordinate before loss: "
            + tensor_stats(name, coord)
            + f" invalid_count={int(invalid.sum().item())} bad_cw={bad_cw} bad_t1t2={bad_t1t2}"
            + suffix
        )


@MODELS.register()
class R2Tuning(nn.Module):

    def __init__(self,
                 arch='ViT-B/32',
                 dims=256,
                 diff_model_per_layer=False,
                 iter_update=True,
                 use_aux_loss=False,
                 use_learnable_tgt=False,
                 num_queries=30,
                 use_dn_detr=False,
                 adapter_cfg=None,
                 pooling_cfg=None,
                 loss_cfg=None,
                 qbdc_cfg=None):
        super(R2Tuning, self).__init__()
        self.cfg = _CLIP_ARCHS[arch]
        self.adapter = build_model(adapter_cfg, dims, self.cfg[:2])
        self.use_aux_loss = use_aux_loss
        self.iter_update = iter_update
        self.use_learnable_tgt = use_learnable_tgt
        self.use_dn_detr = use_dn_detr
        self.dims = dims
        self.qbdc_cfg = qbdc_cfg or {}
        self.score_fusion = self.qbdc_cfg.get('score_fusion', 'sqrt_product')
        self.use_qbdc = self.qbdc_cfg is not None and self.qbdc_cfg.get('enabled', False)

        self.pooling = build_model(pooling_cfg, dims)
        self.loss = build_loss(loss_cfg)

        # Modules related to the decoder
        self.num_queries = num_queries
        self.query_dim = 2
        self.num_classes = 2    # 1 action class and 1 "no_object" class
        self.decoder = Transformer(return_intermediate_dec=True,
                        d_model=dims,
                        nhead=8,
                        num_queries=self.num_queries,
                        dropout=0.5,
                        activation="relu",
                        query_scale_type='cond_elewise',
                        diff_model_per_layer=diff_model_per_layer,
                        dim_feedforward=dims,
                        num_decoder_layers=4,
                        two_stage='none',
                        embed_init_tgt=use_learnable_tgt,)

        self.refpoint_embed = nn.Embedding(self.num_queries, self.query_dim)    # Default init is normal(0,1).
        self.label_enc = nn.Embedding(self.num_classes + 1, self.dims-1)  # # for indicator

        if self.use_learnable_tgt:
            self.tgt_embed = nn.Embedding(self.num_queries, dims-1)

        self.pos = build_model(adapter_cfg['pos_cfg'], dims=dims)

        # Other modules that were already there
        # A shallow linear readout is brittle when online PEFT moves proposal
        # features. Use the same-capacity MLP style as the regression head.
        self.class_head = MLP(dims, dims, self.num_classes, 3)
        self.coord_head = MLP(dims, dims, 2, 3)

        # Modules for actionness
        self.roi_size = 16
        self.roi_scale = 0
        self.roi_extractor = ROIAlign(self.roi_size, self.roi_scale)
        self.actionness_pred = nn.Sequential(
                nn.Linear(self.roi_size * dims, dims),
                nn.ReLU(inplace=True),
                nn.Linear(dims, dims),
                nn.ReLU(inplace=True),
                nn.Linear(dims, 1),
                nn.Sigmoid()
            )
        if self.use_qbdc:
            self.context_scale = 2.5
            self.qbdc_shallow_layer = self.qbdc_cfg.get('shallow_layer', 0)
            self.qbdc_deep_layer = self.qbdc_cfg.get('deep_layer', -1)
            self.qbdc_context_scale = self.qbdc_cfg.get('context_scale', self.context_scale)
            self.qbdc_quality_mix_type = self.qbdc_cfg.get('quality_mix_type', 'logit_add')
            self.qbdc_quality_mix_weight = self.qbdc_cfg.get('quality_mix_weight', 0.17)
            self.qbdc_quality_bias = self.qbdc_cfg.get('quality_bias', -0.02)
            self.qbdc_moment_mix_type = self.qbdc_cfg.get('moment_mix_type', 'logit_add')
            self.qbdc_moment_mix_weight = self.qbdc_cfg.get('moment_mix_weight', 0.15)
            self.qbdc_moment_bias = self.qbdc_cfg.get('moment_bias', 0.0)
            self.qbdc_apply_refined_coord = self.qbdc_cfg.get('qbdc_apply_refined_coord', False)
            self.qbdc_head = QualityBoundaryDisambiguationHead(
                roi_size=self.roi_size,
                dims=dims,
                quality_hidden_dim=self.qbdc_cfg.get('hidden_dim', dims),
                calibration_hidden_dim=self.qbdc_cfg.get('calibration_hidden_dim', 32),
                decomp_hidden_dim=self.qbdc_cfg.get('decomp_hidden_dim', self.qbdc_cfg.get('hidden_dim', dims)),
                refine_hidden_dim=self.qbdc_cfg.get(
                    'refine_hidden_dim',
                    self.qbdc_cfg.get('decomp_hidden_dim', self.qbdc_cfg.get('hidden_dim', dims)),
                ),
                quality_aggregate_type=self.qbdc_cfg.get('quality_aggregate_type', 'evidence_mlp'),
                quality_aggregate_hidden_dim=self.qbdc_cfg.get('quality_aggregate_hidden_dim', 96),
                edge_bins=self.qbdc_cfg.get('edge_bins', 4),
                dropout=self.qbdc_cfg.get('dropout', 0.1),
                moment_scale=self.qbdc_cfg.get('moment_scale', 0.33),
                fusion_scale=self.qbdc_cfg.get('fusion_scale', 0.36),
                boundary_scale=self.qbdc_cfg.get('boundary_scale', 0.0),
                boundary_contrast_scale=self.qbdc_cfg.get('boundary_contrast_scale', 0.0),
                quality_gate_scale=self.qbdc_cfg.get('quality_gate_scale', 0.18),
            )

        self.diff_model_per_layer = diff_model_per_layer
        if self.diff_model_per_layer:
            # Replicate to every layer so that we can apply intermediate losses
            self.class_heads = nn.ModuleList([copy.deepcopy(self.class_head) for _ in range(adapter_cfg['k'])])
            self.coord_heads = nn.ModuleList([copy.deepcopy(self.coord_head) for _ in range(adapter_cfg['k'])])
        else:
            self.class_heads = self.class_head
            self.coord_heads = self.coord_head

        if self.iter_update:
            self.decoder.decoder.bbox_embed = self.coord_heads


        if self.decoder.two_stage != 'none':
            # We need this to be able to do RoI-based proposals
            self.decoder.enc_out_class_embed = copy.deepcopy(self.class_head)
            self.decoder.enc_out_bbox_embed = copy.deepcopy(self.coord_head)


    def train(self, mode=True):
        super(R2Tuning, self).train(mode=mode)
        if hasattr(self, 'clip'):
            self.clip.eval()
        return self

    def _to_roi_align_format(self, rois, T, scale_factor=1):
        '''Convert RoIs to RoIAlign format.
        Params:
            RoIs: normalized segments coordinates, shape (batch_size, num_segments, 2)
            T: length of the video feature sequence
        '''
        # transform to absolute axis
        B, N = rois.shape[:2]
        rois_center = rois[:, :, 0:1]
        rois_size = rois[:, :, 1:2] * scale_factor
        rois_abs = torch.cat(
            (rois_center - rois_size/2, rois_center + rois_size/2), dim=2) * T
        # expand the RoIs
        if torch.is_tensor(T):
            rois_abs = torch.max(rois_abs, torch.zeros_like(rois_abs))
            rois_abs = torch.min(rois_abs, T.expand_as(rois_abs))
        else:
            rois_abs = torch.clamp(rois_abs, min=0, max=T)  # (N, T, 2)
        # add batch index
        batch_ind = torch.arange(0, B).view((B, 1, 1)).to(rois_abs.device)
        batch_ind = batch_ind.repeat(1, N, 1)
        rois_abs = torch.cat((batch_ind, rois_abs), dim=2)
        # NOTE: stop gradient here to stablize training
        return rois_abs.view((B*N, 3)).detach()

    @staticmethod
    def _safe_logit(prob, eps=1e-6):
        return torch.logit(prob.clamp(min=eps, max=1 - eps))

    def _proposal_scores(self, cls_prob, quality):
        if self.score_fusion == 'logit_add':
            return torch.sigmoid(self._safe_logit(cls_prob.float()) + self._safe_logit(quality.float()))
        if self.score_fusion == 'sqrt_product':
            return (cls_prob * quality).sqrt()
        raise ValueError(f"Unknown score fusion: {self.score_fusion}")

    def _merge_qbdc_scores(self, base_quality, extra_quality):
        if extra_quality is None:
            return base_quality
        eps = 1e-6
        base_quality = base_quality.clamp(min=eps, max=1 - eps)
        extra_quality = extra_quality.clamp(min=eps, max=1 - eps)
        if self.qbdc_quality_mix_type == 'linear':
            mixed = (
                (1.0 - self.qbdc_quality_mix_weight) * base_quality
                + self.qbdc_quality_mix_weight * extra_quality
                + self.qbdc_quality_bias
            )
            return mixed.clamp(min=eps, max=1 - eps)
        if self.qbdc_quality_mix_type == 'logit_add':
            mixed_logit = (
                (1.0 - self.qbdc_quality_mix_weight) * self._safe_logit(base_quality)
                + self.qbdc_quality_mix_weight * self._safe_logit(extra_quality)
                + self.qbdc_quality_bias
            )
            return torch.sigmoid(mixed_logit)
        raise ValueError(f"Unsupported QBDC quality mix type: {self.qbdc_quality_mix_type}")

    def _merge_qbdc_moment_scores(self, base_quality, extra_quality):
        if extra_quality is None:
            return base_quality
        eps = 1e-6
        base_quality = base_quality.clamp(min=eps, max=1 - eps)
        extra_quality = extra_quality.clamp(min=eps, max=1 - eps)
        if self.qbdc_moment_mix_type == 'linear':
            mixed = (
                (1.0 - self.qbdc_moment_mix_weight) * base_quality
                + self.qbdc_moment_mix_weight * extra_quality
                + self.qbdc_moment_bias
            )
            return mixed.clamp(min=eps, max=1 - eps)
        if self.qbdc_moment_mix_type == 'logit_add':
            mixed_logit = (
                (1.0 - self.qbdc_moment_mix_weight) * self._safe_logit(base_quality)
                + self.qbdc_moment_mix_weight * self._safe_logit(extra_quality)
                + self.qbdc_moment_bias
            )
            return torch.sigmoid(mixed_logit)
        raise ValueError(f"Unsupported QBDC moment mix type: {self.qbdc_moment_mix_type}")


    def forward(self, data, mode='test'):
        # visual_feats_cls: B, K1, T, C where C is 1408
        # visual_feats_mean: B, C where C is 1408
        # visual_feats_interm_pooled: B, K1, T, C' where C' is 768
        # txt_feats: B, K2, L, C
        # txt_feats_pooled: B, C

        # Default features to used. Those extracted with the AdaptivePooling
        visual_feats = data['visual_feats_interm_pooled']
        txt_feats = data['txt_feats']
        txt_feats = txt_feats[:, :, 1:]   # Discard the CLS token


        # video: B, K1, T, C1
        # query: B, K2, L, C2
        if "video_valid_mask" in data:
            video_msk = data["video_valid_mask"].to(device=visual_feats.device, dtype=torch.long)
        else:
            video_msk = torch.where(visual_feats[:,0,:,0].isfinite(), 1, 0)    # B, T, 1 (1 for valid, 0 for invalid)
        query_msk = torch.where(txt_feats[:,0,:,0].isfinite(), 1, 0)   # B, L, 1    (1 for valid, 0 for invalid)

        visual_feats = visual_feats.masked_fill(~visual_feats.isfinite(), 0)    # B, K1, T, C
        txt_feats = txt_feats.masked_fill(~txt_feats.isfinite(), 0)    # B, K2, L, C

        b, k1, t, _ = visual_feats.size()
        b, k2, l, _ = txt_feats.size()

        video_emb = visual_feats.float()
        query_emb = txt_feats.float()

        pos_clip = None
        video_emb_raw, video_emb, query_emb, coll_v, coll_q, coll_last, coll_decoder = self.adapter(video_emb,
                                                                                                    query_emb,
                                                                                                    video_msk,
                                                                                                    query_msk,
                                                                                                    pos_clip)
        for name, tensors in (
            ("coll_v", coll_v),
            ("coll_q", coll_q),
            ("coll_last", coll_last),
            ("coll_decoder", coll_decoder),
        ):
            for i, tensor in enumerate(tensors):
                _check_finite_or_raise(f"{name}[{i}]", tensor, data, video_msk)
        embedweight = self.refpoint_embed.weight
        pos_embed = self.pos(coll_last[0])


        # ----------------- Predict the saliency scores -----------------
        pred_sal_scores = []
        for i in range(len(coll_last)):
            last_i = coll_last[i].float()
            query_i = self.pooling(coll_q[i].float(), query_msk)    # B, C
            pred_sal_scores.append(F.cosine_similarity(last_i, query_i, dim=-1))

        # ---------------------------------------------------------------
        tgt_all_embed = None
        attn_mask = None

        dn_args = {'targets': data,
                    'scalar': 5,
                    'label_noise_scale':0.0, # We don't want to add noise to the labels since we only have the class "action"
                    'box_noise_scale':0.4,
                    'num_patterns':0}

        if self.use_learnable_tgt:
            tgt_all_embed = self.tgt_embed.weight
        else:
            # If we use pure query selection, then both the references and the target must be initialized to None
            # If we use mixed query selection, then the target must be initialized to the learnable ones, while the references are None
            tgt_all_embed = None

        if self.decoder.two_stage == 'dino':
            refanchor = None
        else:
            refanchor = embedweight


        is_not_test = mode != 'test'
        tgt_all_embed, embedweight, attn_mask, mask_dict = prepare_for_dn(dn_args, tgt_all_embed, refanchor,b, is_not_test, self.num_queries, self.num_classes, self.dims, self.label_enc)


        coll_tgt, reference = self.decoder(memory_list = coll_decoder,
                                           coll_v = coll_v,
                                           coll_q=coll_q,
                                           txt_msk=~(query_msk.bool()),
                                           mask=video_msk,
                                           refpoint_embed=embedweight,
                                           pos_embed=pos_embed,
                                           tgt = tgt_all_embed,
                                           att_mask = attn_mask,)

        # coll_tgt has shape (K, B, num_queries_extended, C)
        _check_finite_or_raise("decoder.coll_tgt", coll_tgt, data, video_msk)
        _check_finite_or_raise("decoder.reference", reference, data, video_msk)

        # DAB-DETR
        reference_before_sigmoid = inverse_sigmoid(reference)
        _check_finite_or_raise("reference_before_sigmoid", reference_before_sigmoid, data, video_msk)
        outputs_coords = []
        for lvl in range(coll_tgt.shape[0]):
            if self.diff_model_per_layer:
                tmp = self.coord_heads[lvl](coll_tgt[lvl])
            else:
                tmp = self.coord_heads(coll_tgt[lvl])

            tmp[..., :self.query_dim] += reference_before_sigmoid[lvl]
            _check_finite_or_raise(f"coord_logits[{lvl}]", tmp, data, video_msk)
            outputs_coord = tmp.sigmoid()
            _check_coord_or_raise(f"outputs_coord[{lvl}]", outputs_coord, data, video_msk)
            outputs_coords.append(outputs_coord)
        out_coord = torch.stack(outputs_coords)


        # Apply the classification head to all the layers
        if self.diff_model_per_layer:
            out_class = torch.stack([head(coll_tgt[i].float()) for i, head in enumerate(self.class_heads)], dim=0)    # K, B, num_queries, num_classes (including no-class)
        else:
            out_class = torch.stack([self.class_heads(coll_tgt[i].float()) for i in range(coll_tgt.shape[0])], dim=0)    # K, B, num_queries, num_classes (including no-class)

        # Perform RoIAlign (following TadTR) and predict the IOU
        b, n = out_coord[-1].shape[:2]  # B, num_queries
        origin_feat = einops.rearrange(coll_last[-1], 'b t c -> b c t') # Take the last memory (so final video representation) -> shape: B, C, T

        valid_T = video_msk.sum(dim=1).view(b, 1, 1).float()
        rois = self._to_roi_align_format(
            out_coord[-1].float(), valid_T, scale_factor=1.5)
        roi_features = self.roi_extractor(origin_feat, rois)
        roi_features = roi_features.view((b, n, -1))
        pred_actionness = self.actionness_pred(roi_features)

        # dn post process
        out_class, out_coord, pred_actionness = dn_post_process(out_class, out_coord, pred_actionness, mask_dict)
        decoder_hs = coll_tgt[-1]
        if mask_dict and mask_dict.get('pad_size', 0) > 0:
            decoder_hs = decoder_hs[:, mask_dict['pad_size']:, :]
        if decoder_hs.shape[:2] != out_coord[-1].shape[:2]:
            raise RuntimeError(
                "decoder_hs/out_coord query mismatch: "
                f"decoder_hs={tuple(decoder_hs.shape)} out_coord={tuple(out_coord[-1].shape)}"
            )
        _check_coord_or_raise("out_coord_after_dn", out_coord, data, video_msk)
        _check_finite_or_raise("out_class_after_dn", out_class, data, video_msk)
        _check_finite_or_raise("pred_actionness_after_dn", pred_actionness, data, video_msk)
        _check_finite_or_raise("decoder_hs_after_dn", decoder_hs, data, video_msk)

        with torch.autocast('cuda', enabled=False):
            video_emb = video_emb.float()
            query_emb = self.pooling(query_emb.float(), query_msk)
            qbdc_output = None
            pred_qbdc = None
            pred_qbdc_moment = None
            merged_quality = pred_actionness.squeeze(-1).float()
            if self.use_qbdc:
                qbdc_rois = self._to_roi_align_format(
                    out_coord[-1].float(), valid_T, scale_factor=1.5)
                qbdc_context_rois = self._to_roi_align_format(
                    out_coord[-1].float(), valid_T, scale_factor=self.qbdc_context_scale)
                deep_roi_features = self.roi_extractor(origin_feat.float(), qbdc_rois).view((b, out_coord[-1].shape[1], -1))
                deep_context_features = self.roi_extractor(origin_feat.float(), qbdc_context_rois).view((b, out_coord[-1].shape[1], -1))

                shallow_idx = self.qbdc_shallow_layer
                if shallow_idx < 0:
                    shallow_idx = len(coll_last) + shallow_idx
                shallow_idx = max(0, min(shallow_idx, len(coll_last) - 1))
                shallow_feat = einops.rearrange(coll_last[shallow_idx], 'b t c -> b c t')
                shallow_roi_features = self.roi_extractor(shallow_feat.float(), qbdc_rois).view((b, out_coord[-1].shape[1], -1))
                shallow_context_features = self.roi_extractor(shallow_feat.float(), qbdc_context_rois).view((b, out_coord[-1].shape[1], -1))

                qbdc_output = self.qbdc_head(
                    shallow_roi_features=shallow_roi_features.float(),
                    deep_roi_features=deep_roi_features.float(),
                    shallow_context_features=shallow_context_features.float() - shallow_roi_features.float(),
                    deep_context_features=deep_context_features.float() - deep_roi_features.float(),
                    pooled_query=query_emb.float(),
                    base_coord=out_coord[-1].float(),
                )
                pred_qbdc = qbdc_output['pred_score']
                if self.qbdc_apply_refined_coord and 'refined_coord' in qbdc_output:
                    out_coord = out_coord.clone()
                    out_coord[-1] = qbdc_output['refined_coord']
                cls_prob_for_qbdc = out_class[-1].softmax(-1)[..., 0]
                qbdc_moment_output = self.qbdc_head.calibrate_moment(
                    base_quality=pred_actionness.squeeze(-1).float(),
                    cls_prob=cls_prob_for_qbdc.float(),
                    qbdc_score=pred_qbdc.squeeze(-1).float(),
                    qbdc_gate=qbdc_output['pred_gate'].squeeze(-1).float(),
                    shallow_score=qbdc_output['shallow_score'].squeeze(-1).float(),
                    deep_score=qbdc_output['deep_score'].squeeze(-1).float(),
                )
                pred_qbdc_moment = qbdc_moment_output['moment_score']
                qbdc_output.update(qbdc_moment_output)
                merged_quality = self._merge_qbdc_scores(
                    merged_quality,
                    pred_qbdc.squeeze(-1).float(),
                )
                merged_quality = self._merge_qbdc_moment_scores(
                    merged_quality,
                    pred_qbdc_moment.squeeze(-1).float(),
                )

            output = dict(_avg_factor=b)

            if mode != 'test':
                data['coll_v'] = [e.float() for e in coll_v]
                data['coll_q'] = [self.pooling(e.float(), query_msk) for e in coll_q]
                data['coll_last'] = [e.float() for e in coll_last]

                data['video_emb'] = video_emb
                data['query_emb'] = query_emb
                data['video_msk'] = video_msk

                # Add the saliency scores
                data['pred_sal_scores'] = pred_sal_scores

                data['out_class'] = out_class[-1]
                data['out_coord'] = out_coord[-1]
                data['out_iou'] = pred_actionness
                data['decoder_hs'] = decoder_hs.float()
                data['mask_dict'] = mask_dict
                data['merged_quality'] = merged_quality
                data['fused_score'] = self._proposal_scores(out_class[-1].softmax(-1)[..., 0], merged_quality).detach()
                if pred_qbdc is not None:
                    data['out_qbdc'] = pred_qbdc
                    data['qbdc_output'] = qbdc_output
                if pred_qbdc_moment is not None:
                    data['out_qbdc_moment'] = pred_qbdc_moment


                if self.use_aux_loss:
                    aux = self._set_aux_loss(out_class[:-1], out_coord[:-1])
                    data['aux_outputs'] = aux

                output = self.loss(data, output, use_dn_detr=self.use_dn_detr)

            if mode != 'train':
                assert b == 1, 'batch size larger than 1 is not supported for inference'
                output['_out'] = dict(label=data.get('label', [None])[0])

                saliency = pred_sal_scores[-1][0]    # num_queries (Take the final prediciton of the saliency scores)
                output['_out']['saliency'] = saliency

                # Select only the action class
                cls_score = out_class[-1].softmax(-1)[0,:,0] # num_queries, num_classes (num_classes = 2 given the action and no-object class)
                raw_quality = merged_quality[0]

                actionness = self._proposal_scores(cls_score, raw_quality).unsqueeze(-1)    # final ranking score
                output['_out']['actionness'] = actionness

                # Transform the coord_head output to the original coordinates
                boundary = segment_cw_to_t1t2(out_coord[-1])[0] # In the range [0, 1] in the format start-end

                # Clamp the boundary to the range [0, 1]
                boundary = boundary.clamp(min=0, max=1)

                boundary = boundary * data['duration'][0]   # In the range [0, T] and shape: num_queries, 2
                boundary = torch.cat((boundary, actionness), dim=-1)
                output['_out']['boundary'] = boundary
                if pred_qbdc is not None:
                    output['_out']['qbdc_score'] = pred_qbdc[0, :, 0]
                    output['_out']['qbdc_moment_score'] = pred_qbdc_moment[0, :, 0]
                    output['_out']['qbdc_merged_quality'] = raw_quality
        return output


    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'out_class': a, 'out_coord': b}
                for a, b in zip(outputs_class, outputs_coord)]
