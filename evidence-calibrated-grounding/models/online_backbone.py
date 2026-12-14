import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import torchvision.transforms.functional as TVF
from torchvision.io import read_video
from transformers import BertConfig, BertModel, BertTokenizer

from .diagnostics import tensor_stats
from .adapters import AdaptFormerAdapter


def _to_2tuple(value):
    if isinstance(value, tuple):
        return value
    return (value, value)


def _check_finite_or_raise(name: str, tensor: torch.Tensor):
    if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
        raise RuntimeError("Non-finite tensor: " + tensor_stats(name, tensor))


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, out_dim: int = 768):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.k_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor) -> torch.Tensor:
        bsz, nq, dim = x_q.shape
        nk = x_k.shape[1]

        q = F.linear(x_q, self.q.weight, self.q_bias).reshape(bsz, nq, self.num_heads, dim // self.num_heads)
        k = F.linear(x_k, self.k.weight, self.k_bias).reshape(bsz, nk, self.num_heads, dim // self.num_heads)
        v = F.linear(x_v, self.v.weight, self.v_bias).reshape(bsz, nk, self.num_heads, dim // self.num_heads)

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(bsz, nq, dim)
        return self.proj(out)


class AttentionPoolingBlock(nn.Module):
    def __init__(self, dim: int = 1408, num_heads: int = 16, out_dim: int = 768):
        super().__init__()
        self.norm1_q = nn.LayerNorm(dim, eps=1e-5)
        self.norm1_k = nn.LayerNorm(dim, eps=1e-5)
        self.norm1_v = nn.LayerNorm(dim, eps=1e-5)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, out_dim=out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = x.mean(1, keepdim=True)
        x_q = self.norm1_q(x_q)
        x_k = self.norm1_k(x)
        x_v = self.norm1_v(x)
        x = self.cross_attn(x_q, x_k, x_v)
        return x.squeeze(1)


class Attention(nn.Module):
    def __init__(self, dim: int = 1408, num_heads: int = 16):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(dim)
        self.k_norm = RMSNorm(dim)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = self.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj(x)


class MLP(nn.Module):
    def __init__(self, dim: int = 1408, mlp_ratio: float = 48 / 11):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class InternVideo2Block(nn.Module):
    def __init__(
        self,
        dim: int = 1408,
        num_heads: int = 16,
        use_adapter: bool = False,
        adapter_mlp_ratio: float = 0.25,
        adapter_style: str = "serial",
        adapter_variant: str = "plain",
        with_cp: bool = False,
    ):
        super().__init__()
        self.use_adapter = bool(use_adapter)
        self.adapter_style = adapter_style
        self.with_cp = bool(with_cp)
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim, init_values=1e-5)
        self.norm2 = RMSNorm(dim)
        self.mlp = MLP(dim)
        self.ls2 = LayerScale(dim, init_values=1e-5)
        if self.use_adapter:
            self.adapter = AdaptFormerAdapter(
                embed_dims=dim,
                mlp_ratio=adapter_mlp_ratio,
                variant=adapter_variant,
            )

    def forward(
        self,
        x: torch.Tensor,
        h: int = None,
        w: int = None,
        temporal_size: int = None,
    ) -> torch.Tensor:
        def _inner_forward(tokens: torch.Tensor) -> torch.Tensor:
            tokens = tokens + self.ls1(self.attn(self.norm1(tokens)))
            tokens = tokens + self.ls2(self.mlp(self.norm2(tokens)))
            if self.use_adapter and self.adapter_style == "serial":
                tokens = self.adapter(tokens)
            return tokens

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x, use_reentrant=False)
        x = _inner_forward(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 1408, num_frames: int = 4):
        super().__init__()
        img_size = _to_2tuple(img_size)
        patch_size = _to_2tuple(patch_size)
        self.grid_size = (num_frames, img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(1, patch_size[0], patch_size[1]),
            stride=(1, patch_size[0], patch_size[1]),
            bias=True,
        )
        self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(3).permute(0, 2, 3, 1)
        return self.norm(x)


@dataclass
class VideoPreprocessConfig:
    image_size: int = 224
    sampling_mode: str = "legacy"
    window_sec: float = 2.0
    sample_fps: float = 1.0
    raw_sample_stride: int = 8
    window_num_points: int = 256
    frames_per_window: int = 4
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class OnlineVideoBackbone(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        use_tia: bool = False,
        adapter_index: List[int] = None,
        adapter_mlp_ratio: float = 0.25,
        adapter_style: str = "serial",
        adapter_variant: str = "plain",
        side_final_fusion: bool = False,
        tia_checkpoint: bool = True,
    ):
        super().__init__()
        self.use_tia = bool(use_tia)
        if adapter_style not in ("serial", "side"):
            raise ValueError(f"Unsupported adapter_style={adapter_style!r}")
        self.adapter_style = adapter_style
        self.adapter_variant = adapter_variant
        self.side_final_fusion = bool(side_final_fusion)
        self.adapter_index = set(range(40) if adapter_index is None else adapter_index)
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1408))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1025, 1408))
        self.clip_pos_embed = nn.Parameter(torch.zeros(1, 1025, 1408))
        self.blocks = nn.ModuleList([
            InternVideo2Block(
                use_adapter=self.use_tia and idx in self.adapter_index,
                adapter_mlp_ratio=adapter_mlp_ratio,
                adapter_style=adapter_style,
                adapter_variant=adapter_variant,
                with_cp=tia_checkpoint,
            )
            for idx in range(40)
        ])
        self.clip_projector = AttentionPoolingBlock(dim=1408, num_heads=16, out_dim=768)
        self.vision_proj = nn.Linear(768, 512, bias=True)
        if self.use_tia and self.adapter_style == "side" and self.side_final_fusion:
            # The adapter up projections are zero-initialized, so a 0.5 gate
            # still preserves exact frozen-backbone behavior at step zero.
            self.side_fusion_gate = nn.Parameter(torch.tensor(0.5))
        else:
            self.register_parameter("side_fusion_gate", None)

        self._load_from_torchscript(checkpoint_path)
        self.freeze_backbone(train_adapter=self.use_tia)

    def freeze_backbone(self, train_adapter: bool = False):
        for p in self.parameters():
            p.requires_grad = False
        if train_adapter:
            for block in self.blocks:
                if getattr(block, "use_adapter", False):
                    for p in block.adapter.parameters():
                        p.requires_grad = True
            if self.side_fusion_gate is not None:
                self.side_fusion_gate.requires_grad = True
            if self.adapter_style == "serial":
                for p in self.clip_projector.parameters():
                    p.requires_grad = True
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        if self.use_tia:
            for block in self.blocks:
                if getattr(block, "use_adapter", False):
                    block.adapter.train(mode)
        return self

    def reset_anchor_losses(self):
        for block in self.blocks:
            if getattr(block, "use_adapter", False):
                block.adapter.reset_anchor_loss()

    def get_anchor_loss(self):
        losses = []
        for block in self.blocks:
            if getattr(block, "use_adapter", False):
                loss = block.adapter.get_anchor_loss()
                if loss is not None:
                    losses.append(loss)
        if not losses:
            return None
        return torch.stack(losses).mean()

    @torch.no_grad()
    def clamp_adapter_gates_(self):
        for block in self.blocks:
            if getattr(block, "use_adapter", False):
                block.adapter.clamp_branch_gates_()
        if self.side_fusion_gate is not None:
            self.side_fusion_gate.clamp_(0.0, 1.0)

    def get_adapter_gate_stats(self) -> Dict[str, float]:
        stats = {}
        per_layer = []
        for idx, block in enumerate(self.blocks):
            if getattr(block, "use_adapter", False):
                layer_stats = block.adapter.gate_stats()
                for name, value in layer_stats.items():
                    stats[f"video_{name}_layer{idx}"] = value
                    per_layer.append((name, value))
        for name in ("lambda_spatial", "lambda_temporal"):
            values = [value for gate_name, value in per_layer if gate_name == name]
            if values:
                stats[f"video_{name}_mean"] = float(sum(values) / len(values))
                stats[f"video_{name}_max"] = float(max(values))
        if self.side_fusion_gate is not None:
            stats["video_side_fusion_gate"] = float(self.side_fusion_gate.detach().float().item())
        return stats

    def _load_from_torchscript(self, checkpoint_path: str):
        script = torch.jit.load(checkpoint_path, map_location="cpu")
        state = script.state_dict()
        model_keys = set(self.state_dict().keys())
        translated: Dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith("vision_encoder."):
                new_key = key[len("vision_encoder."):]
                if new_key in model_keys:
                    translated[new_key] = value
            elif key.startswith("vision_proj."):
                if key in model_keys:
                    translated[key] = value
        missing, unexpected = self.load_state_dict(translated, strict=False)
        critical_missing = [k for k in missing if k.startswith("blocks.") and ".adapter." not in k]
        if critical_missing:
            raise RuntimeError(f"Critical video block weights missing: {critical_missing[:20]}")

    def _forward_pooled_tokens(self, frames: torch.Tensor, temporal_size: int = None) -> torch.Tensor:
        x = self.patch_embed(frames)
        bsz, t_len, patch_len, dim = x.shape
        h, w = self.patch_embed.grid_size[1], self.patch_embed.grid_size[2]
        x = x.view(bsz, t_len * patch_len, dim)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        if temporal_size is None:
            temporal_size = bsz * t_len

        pooled_layers: List[torch.Tensor] = []
        side_delta = None
        side_inject_idx = max(self.adapter_index) if self.adapter_style == "side" and self.adapter_index else None
        for idx, blk in enumerate(self.blocks):
            x = blk(x, h=h, w=w, temporal_size=temporal_size)
            if self.use_tia and self.adapter_style == "side" and getattr(blk, "use_adapter", False):
                adapted = blk.adapter(x.detach(), h=h, w=w)
                delta = adapted - x.detach()
                side_delta = delta if side_delta is None else side_delta + delta
            if (
                not self.side_final_fusion
                and side_inject_idx is not None
                and idx == side_inject_idx
                and side_delta is not None
            ):
                x = x + side_delta
                side_delta = None
            if idx >= 36:
                # The CLIP-style attention pooling is numerically sensitive in
                # FP16 and is cheap compared with the 40-layer video tower.
                # Keep backbone/adapter under outer AMP, but pool in FP32.
                with torch.cuda.amp.autocast(enabled=False):
                    output_tokens = x
                    if self.side_final_fusion and side_delta is not None:
                        output_tokens = output_tokens + self.side_fusion_gate * side_delta
                    projector_input = (output_tokens + self.clip_pos_embed).float()
                    _check_finite_or_raise(f"clip_projector_input.block{idx}", projector_input)
                    pooled = self.clip_projector(projector_input)
                    _check_finite_or_raise(f"clip_projector_output.block{idx}", pooled)
                pooled_layers.append(pooled)

        pooled = torch.stack(pooled_layers, dim=1)  # (B, 4, 768)
        return pooled

    def extract_window_features(
        self,
        frames: torch.Tensor,
        chunk_size: int = 0,
        group_counts: List[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            frames: shape (n_windows, 3, 4, 224, 224)
            chunk_size: process windows by chunks to avoid large peak memory.
            group_counts: valid chunk counts per video for trainable adapter mode.
        Returns:
            shape (n_windows, 5, 768)
        """
        if self.use_tia:
            self.reset_anchor_losses()
            if group_counts is None:
                group_counts = [frames.size(0)]
            outs: List[torch.Tensor] = []
            cursor = 0
            frames_per_chunk = self.patch_embed.grid_size[0]
            for count in group_counts:
                count = int(count)
                if count <= 0:
                    continue
                group = frames[cursor : cursor + count]
                # Use BF16 for the trainable video tower path. It keeps most
                # AMP speed/memory benefits while avoiding FP16 overflow in
                # late InternVideo/adapter blocks.
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    pooled = self._forward_pooled_tokens(
                        group,
                        temporal_size=count * frames_per_chunk,
                    )
                outs.append(pooled)
                cursor += count
            if cursor != frames.size(0):
                raise RuntimeError(
                    f"group_counts sum {cursor} does not match frames size {frames.size(0)}"
                )
            return torch.cat(outs, dim=0)

        if chunk_size is None or chunk_size <= 0:
            chunk_size = frames.size(0)

        outs: List[torch.Tensor] = []
        with torch.no_grad():
            for st in range(0, frames.size(0), chunk_size):
                ed = min(st + chunk_size, frames.size(0))
                chunk = frames[st:ed]
                pooled = self._forward_pooled_tokens(chunk)
                outs.append(pooled.detach().cpu())
                del chunk, pooled

        return torch.cat(outs, dim=0)


class OnlineTextBackbone(nn.Module):
    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_name: str = "bert-large-uncased",
        local_files_only: bool = False,
        use_adapter: bool = False,
        adapter_index: List[int] = None,
        adapter_mlp_ratio: float = 0.25,
        adapter_style: str = "side",
        adapter_variant: str = "plain",
        side_final_fusion: bool = False,
    ):
        super().__init__()
        if adapter_style != "side":
            raise ValueError(f"OnlineTextBackbone only supports side adapters, got {adapter_style!r}")
        self.use_adapter = bool(use_adapter)
        self.adapter_style = adapter_style
        self.adapter_variant = adapter_variant
        self.side_final_fusion = bool(side_final_fusion)
        self.adapter_index = set(range(14, 20) if adapter_index is None else adapter_index)
        config = BertConfig(
            vocab_size=30522,
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            max_position_embeddings=512,
            type_vocab_size=2,
            is_decoder=True,
            add_cross_attention=True,
            output_hidden_states=True,
        )
        self.bert = BertModel(config, add_pooling_layer=False)
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name, local_files_only=local_files_only)
        self.max_len = 40
        self.text_adapters = nn.ModuleDict()
        if self.use_adapter:
            for idx in sorted(self.adapter_index):
                if idx < 0 or idx >= config.num_hidden_layers:
                    raise ValueError(f"text adapter index {idx} out of range [0, {config.num_hidden_layers})")
                self.text_adapters[str(idx)] = AdaptFormerAdapter(
                    embed_dims=config.hidden_size,
                    mlp_ratio=adapter_mlp_ratio,
                    variant=adapter_variant,
                )
        if self.use_adapter and self.side_final_fusion:
            self.side_fusion_gate = nn.Parameter(torch.tensor(0.5))
        else:
            self.register_parameter("side_fusion_gate", None)

        script = torch.jit.load(checkpoint_path, map_location="cpu")
        state = script.state_dict()
        raw_bert_state: Dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key.startswith("text_encoder.bert."):
                raw_bert_state[key[len("text_encoder.bert."):]] = value

        # strict=False does NOT ignore size mismatch on same-name parameters.
        # We therefore load only shape-compatible keys.
        model_state = self.bert.state_dict()
        bert_state: Dict[str, torch.Tensor] = {}
        skipped_shape = []
        for key, value in raw_bert_state.items():
            if key not in model_state:
                continue
            if model_state[key].shape != value.shape:
                skipped_shape.append((key, tuple(value.shape), tuple(model_state[key].shape)))
                continue
            bert_state[key] = value

        missing, unexpected = self.bert.load_state_dict(bert_state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys while loading text scaffold: {unexpected}")
        # Ensure essential BERT stack is loaded; allow cross-attn mismatch keys to be skipped.
        critical_missing = [
            k for k in missing
            if k.startswith("encoder.layer.") and ".crossattention." not in k
        ]
        if critical_missing:
            raise RuntimeError(f"Critical text layer weights missing: {critical_missing[:20]}")
        if skipped_shape:
            warnings.warn(
                f"[OnlineTextBackbone] skipped {len(skipped_shape)} shape-mismatch keys "
                f"(example: {skipped_shape[0][0]} ckpt{skipped_shape[0][1]} vs model{skipped_shape[0][2]})"
            )

        self.eval()
        for p in self.parameters():
            p.requires_grad = False
        if self.use_adapter:
            for p in self.text_adapters.parameters():
                p.requires_grad = True
            if self.side_fusion_gate is not None:
                self.side_fusion_gate.requires_grad = True

    def encode_batch(self, texts: List[str], device: torch.device) -> List[torch.Tensor]:
        if not self.use_adapter:
            with torch.no_grad():
                return self._encode_batch_frozen(texts, device)
        return self._encode_batch_with_adapter(texts, device)

    def _tokenize(self, texts: List[str], device: torch.device):
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        return input_ids, attention_mask

    def _encode_batch_frozen(self, texts: List[str], device: torch.device) -> List[torch.Tensor]:
        input_ids, attention_mask = self._tokenize(texts, device)
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Text backbone did not return hidden states")

        last_five = torch.stack(hidden_states[-5:], dim=1)  # (B, 5, L, 1024)
        feats: List[torch.Tensor] = []
        for i in range(last_five.size(0)):
            valid_len = int(attention_mask[i].sum().item())
            feats.append(last_five[i, :, :valid_len, :].detach().cpu())
        return feats

    def _encode_batch_with_adapter(self, texts: List[str], device: torch.device) -> List[torch.Tensor]:
        input_ids, attention_mask = self._tokenize(texts, device)
        input_shape = input_ids.size()
        hidden_states = self.bert.embeddings(input_ids=input_ids)
        extended_attention_mask = self.bert.get_extended_attention_mask(
            attention_mask,
            input_shape,
            dtype=hidden_states.dtype,
        )

        all_hidden_states = [hidden_states]
        side_delta = None
        side_inject_idx = max(self.adapter_index) if self.adapter_index else None
        for idx, layer_module in enumerate(self.bert.encoder.layer):
            layer_outputs = layer_module(hidden_states, attention_mask=extended_attention_mask)
            hidden_states = layer_outputs[0] if isinstance(layer_outputs, (tuple, list)) else layer_outputs
            key = str(idx)
            if key in self.text_adapters:
                adapted = self.text_adapters[key](
                    hidden_states.detach(), token_mask=attention_mask
                )
                delta = adapted - hidden_states.detach()
                side_delta = delta if side_delta is None else side_delta + delta
            if (
                not self.side_final_fusion
                and side_inject_idx is not None
                and idx == side_inject_idx
                and side_delta is not None
            ):
                hidden_states = hidden_states + side_delta
                side_delta = None
            all_hidden_states.append(hidden_states)

        last_five = torch.stack(all_hidden_states[-5:], dim=1)  # (B, 5, L, 1024)
        if self.side_final_fusion and side_delta is not None:
            # R2Block consumes the final four BERT levels (20-23). Keep the
            # frozen BERT path intact and fuse the side evidence only at export.
            last_five = torch.cat(
                (
                    last_five[:, :1],
                    last_five[:, 1:] + self.side_fusion_gate * side_delta[:, None],
                ),
                dim=1,
            )
        feats: List[torch.Tensor] = []
        for i in range(last_five.size(0)):
            valid_len = int(attention_mask[i].sum().item())
            feats.append(last_five[i, :, :valid_len, :])
        return feats

    def train(self, mode: bool = True):
        super().train(False)
        self.bert.eval()
        if self.use_adapter:
            for adapter in self.text_adapters.values():
                adapter.train(mode)
        return self

    def reset_anchor_losses(self):
        for adapter in self.text_adapters.values():
            adapter.reset_anchor_loss()

    def get_anchor_loss(self):
        losses = []
        for adapter in self.text_adapters.values():
            loss = adapter.get_anchor_loss()
            if loss is not None:
                losses.append(loss)
        if not losses:
            return None
        return torch.stack(losses).mean()

    @torch.no_grad()
    def clamp_adapter_gates_(self):
        for adapter in self.text_adapters.values():
            adapter.clamp_branch_gates_()
        if self.side_fusion_gate is not None:
            self.side_fusion_gate.clamp_(0.0, 1.0)

    def get_adapter_gate_stats(self) -> Dict[str, float]:
        stats = {}
        values = []
        for idx, adapter in self.text_adapters.items():
            for name, value in adapter.gate_stats().items():
                stats[f"text_{name}_layer{idx}"] = value
                if name == "lambda_phrase":
                    values.append(value)
        if values:
            stats["text_lambda_phrase_mean"] = float(sum(values) / len(values))
            stats["text_lambda_phrase_max"] = float(max(values))
        if self.side_fusion_gate is not None:
            stats["text_side_fusion_gate"] = float(self.side_fusion_gate.detach().float().item())
        return stats


class OnlineVideoPreprocessor:
    def __init__(self, cfg: VideoPreprocessConfig):
        self.cfg = cfg
        self.mean = torch.tensor(cfg.mean).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.std).view(1, 3, 1, 1)
        self._decord = None
        if self.cfg.sampling_mode == "fixed_window":
            try:
                import decord  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "Fixed-window video decoding requires decord. "
                    "Install decord in the runtime environment before training."
                ) from exc
            self._decord = decord

    def _sample_indices_in_window(self, start_idx: int, end_idx: int, n_total: int) -> torch.Tensor:
        if end_idx <= start_idx:
            start_idx = max(0, min(n_total - 1, start_idx))
            return torch.full((self.cfg.frames_per_window,), start_idx, dtype=torch.long)
        idx = torch.linspace(start_idx, end_idx - 1, steps=self.cfg.frames_per_window).round().long()
        idx = idx.clamp(0, n_total - 1)
        return idx

    def _transform_frames(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (n, h, w, c), uint8
        frames = frames.permute(0, 3, 1, 2).float() / 255.0
        frames = TVF.resize(frames, self.cfg.image_size, antialias=True)
        frames = TVF.center_crop(frames, [self.cfg.image_size, self.cfg.image_size])
        frames = (frames - self.mean.to(frames.device)) / self.std.to(frames.device)
        return frames

    @torch.no_grad()
    def build_fixed_window(
        self,
        video_path: str,
        start_frame: int,
        num_points: int,
        raw_sample_stride: int,
    ) -> torch.Tensor:
        if self._decord is None:
            raise RuntimeError("decord is not initialized for fixed-window decoding")

        vr = self._decord.VideoReader(video_path, num_threads=1)
        total_frames = len(vr)
        if total_frames <= 0:
            raise RuntimeError(f"Decoded empty video: {video_path}")
        idx = start_frame + torch.arange(num_points, dtype=torch.long) * int(raw_sample_stride)
        idx = idx.clamp(0, total_frames - 1)
        sampled = vr.get_batch(idx.tolist())
        sampled = torch.from_numpy(sampled.asnumpy())
        sampled = self._transform_frames(sampled)  # (P, 3, 224, 224)

        frames_per_window = self.cfg.frames_per_window
        rem = sampled.size(0) % frames_per_window
        if rem != 0:
            pad_n = frames_per_window - rem
            pad = sampled[-1:].expand(pad_n, -1, -1, -1)
            sampled = torch.cat([sampled, pad], dim=0)

        sampled = sampled.view(-1, frames_per_window, 3, self.cfg.image_size, self.cfg.image_size)
        sampled = sampled.permute(0, 2, 1, 3, 4).contiguous()
        return sampled  # (num_chunks, 3, f4, 224, 224)

    @torch.no_grad()
    def build_windows(self, video_path: str, duration: float) -> torch.Tensor:
        vframes, _, info = read_video(video_path, pts_unit="sec")
        if vframes.numel() == 0:
            raise RuntimeError(f"Decoded empty video: {video_path}")

        video_fps = float(info.get("video_fps", 30.0))
        total_frames = vframes.size(0)
        num_steps = max(1, int(duration * self.cfg.sample_fps))
        windows = []
        for t_idx in range(num_steps):
            start_s = t_idx / self.cfg.sample_fps
            end_s = start_s + self.cfg.window_sec
            start_idx = int(math.floor(start_s * video_fps))
            end_idx = int(math.ceil(end_s * video_fps))
            frame_idx = self._sample_indices_in_window(start_idx, end_idx, total_frames)
            sampled = vframes.index_select(0, frame_idx)
            sampled = self._transform_frames(sampled)  # (fnum, 3, 224, 224)
            sampled = sampled.permute(1, 0, 2, 3)  # (3, fnum, 224, 224)
            windows.append(sampled)
        return torch.stack(windows, dim=0)  # (T, 3, fnum, 224, 224)
