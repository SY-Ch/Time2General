from typing import List

import torch
from mmseg.registry import MODELS

from ..backbones.dqcm import enable_streaming_dqcm
from ..ops.module import replace_deformable_attention
from .temporal_head import Time2GeneralHead


@MODELS.register_module()
class Time2GeneralLiteHead(Time2GeneralHead):
    """Zero-retraining accelerated head with in-place DQCM and BF16 deformable pixel decoder."""

    def __init__(self, stream_dqcm: bool = True, bf16_head_base: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.stream_dqcm = bool(stream_dqcm)
        self.bf16_head_base = bool(bf16_head_base)
        self._deform_attn_swapped = False
        if self.stream_dqcm:
            enable_streaming_dqcm(self.dqcm)

    def ensure_lite_precision(self) -> None:
        if self.bf16_head_base and not self._deform_attn_swapped:
            num_replaced = replace_deformable_attention(self.pixel_decoder)
            if num_replaced == 0:
                raise RuntimeError("No MultiScaleDeformableAttention modules found in pixel_decoder.")
            dev = next(self.pixel_decoder.parameters()).device
            self.pixel_decoder.to(device=dev)
            self.temporal_recall.memory_bank.reliability_head.register_forward_hook(
                lambda _m, _inp, out: out.float()
            )
            self.temporal_recall.query_proj.register_forward_hook(
                lambda _m, _inp, out: out.to(torch.bfloat16) if torch.is_autocast_enabled("cuda") else out
            )
            self.temporal_recall.query_norm.register_forward_hook(
                lambda _m, _inp, out: out.to(torch.bfloat16) if torch.is_autocast_enabled("cuda") else out
            )
            self._deform_attn_swapped = True

    def _run_pixel_decoder(self, feats: List[torch.Tensor]):
        self.ensure_lite_precision()
        feats = list(feats)
        use_amp = bool(self.bf16_head_base and feats[0].is_cuda)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            feats[0] = self.dqcm(feats) + feats[0]
            sem_feat, multi_scale_memorys = self.pixel_decoder(feats)
        if not self.bf16_head_base:
            sem_feat = sem_feat.float()
            multi_scale_memorys = [m.float() for m in multi_scale_memorys]
        return sem_feat, multi_scale_memorys

    def forward(self, x, batch_data_samples):
        self.ensure_lite_precision()
        use_amp = bool(self.bf16_head_base and (not self.training) and x[0][0].is_cuda)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            cls_list, mask_list = super().forward(x, batch_data_samples)
        if use_amp:
            cls_list = [c.float() for c in cls_list]
            mask_list = [m.float() for m in mask_list]
        return cls_list, mask_list
