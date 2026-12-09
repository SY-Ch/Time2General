from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveAttentionGate(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_attention = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        return x * torch.sigmoid(self.spatial_attention(x))


class DynamicQueryCorrection(nn.Module):
    """Dynamic Query Correction Module (DQCM) fusing multi-level features at stride 4."""

    def __init__(self, in_channels: int = 1024, embedding_dim: int = 1024, num_levels: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.indexes = num_levels
        self.attention_gate = AdaptiveAttentionGate(in_channels=embedding_dim)
        self.linear_fuse = nn.Conv2d(embedding_dim * self.indexes, embedding_dim, kernel_size=1)

    def forward(self, x_all: List[torch.Tensor]) -> torch.Tensor:
        target_hw = x_all[0].shape[-2:]
        gated = []
        for x in x_all:
            x_up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
            gated.append(self.attention_gate(x_up))
        return self.linear_fuse(torch.cat(gated, dim=1))


def _dqcm_stream_forward(dqcm: DynamicQueryCorrection, x_all: List[torch.Tensor]) -> torch.Tensor:
    """In-place level accumulation equivalent to DynamicQueryCorrection.forward without 4096-ch concat."""
    target_hw = x_all[0].shape[-2:]
    use_bf16 = torch.is_autocast_enabled("cuda") or (x_all[0].dtype == torch.bfloat16)
    weight = dqcm.linear_fuse.weight
    bias = dqcm.linear_fuse.bias
    out: Optional[torch.Tensor] = None
    gate = dqcm.attention_gate

    for ind, x in enumerate(x_all):
        cur = x.to(torch.bfloat16) if use_bf16 else x
        if cur.shape[-2:] != target_hw:
            cur = F.interpolate(cur, size=target_hw, mode="bilinear", align_corners=False)
        if use_bf16:
            cur = cur * gate.channel_attention(cur).to(torch.bfloat16)
            cur = cur * torch.sigmoid(gate.spatial_attention(cur)).to(torch.bfloat16)
        else:
            cur = gate(cur)
        c_in = cur.shape[1]
        w_slice = weight[:, ind * c_in : (ind + 1) * c_in].to(cur.dtype).contiguous()
        b_slice = bias.to(cur.dtype) if (bias is not None and ind == 0) else None
        contrib = F.conv2d(cur, w_slice, b_slice)
        if out is None:
            out = contrib
        else:
            out.add_(contrib)
        del cur, contrib
    return out


def enable_streaming_dqcm(dqcm_mod: nn.Module) -> None:
    orig_cls = dqcm_mod.__class__
    if getattr(orig_cls, "_is_streaming_dqcm", False):
        return

    class _StreamingDQCM(orig_cls):
        _is_streaming_dqcm = True

        def forward(self, x_all: List[torch.Tensor]) -> torch.Tensor:
            return _dqcm_stream_forward(self, x_all)

    _StreamingDQCM.__name__ = orig_cls.__name__
    dqcm_mod.__class__ = _StreamingDQCM
