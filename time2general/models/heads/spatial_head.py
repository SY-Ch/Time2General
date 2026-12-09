from typing import List, Tuple

import torch
import torch.nn as nn
from mmseg.models.decode_heads.mask2former_head import Mask2FormerHead
from mmseg.registry import MODELS
from mmseg.utils import SampleList
from torch import Tensor

from ..backbones.dqcm import DynamicQueryCorrection
from ..geometric_tempering import GeometricTempering, apply_feature_smoothing


@MODELS.register_module()
class Time2GeneralSpatialHead(Mask2FormerHead):
    """Stage-1 spatial Mask2Former head with DQCM and Geometric Tempering."""

    def __init__(self, replace_query_feat: bool = True, geo_enabled: bool = True, **kwargs):
        super().__init__(**kwargs)
        feat_channels = kwargs["feat_channels"]
        del self.query_embed
        self.replace_query_feat = bool(replace_query_feat)
        if self.replace_query_feat:
            del self.query_feat
            self.query_proj = nn.Linear(feat_channels, feat_channels)

        self.dqcm = DynamicQueryCorrection(in_channels=1024, embedding_dim=1024, num_levels=4)
        self.geometric_tempering = GeometricTempering(
            feat_channels=feat_channels,
            num_levels=self.num_transformer_feat_level,
            enabled=geo_enabled,
        )

    def init_weights(self) -> None:
        super().init_weights()
        self.geometric_tempering.init_weights()

    def _run_decoder_layers(
        self,
        query_feat: Tensor,
        query_embed: Tensor,
        mask_features: Tensor,
        decoder_inputs: List[Tensor],
        decoder_pos: List[Tensor],
        msm_used: List[Tensor],
    ) -> Tuple[Tensor, List[Tensor], List[Tensor]]:
        cls_pred_list, mask_pred_list = [], []
        cls_pred, mask_pred, attn_mask = self._forward_head(
            query_feat, mask_features, msm_used[0].shape[-2:]
        )
        cls_pred_list.append(cls_pred)
        mask_pred_list.append(mask_pred)

        for i in range(self.num_transformer_decoder_layers):
            level_idx = i % self.num_transformer_feat_level
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            query_feat = self.transformer_decoder.layers[i](
                query=query_feat,
                key=decoder_inputs[level_idx],
                value=decoder_inputs[level_idx],
                query_pos=query_embed,
                key_pos=decoder_pos[level_idx],
                cross_attn_mask=attn_mask,
                query_key_padding_mask=None,
                key_padding_mask=None,
            )
            cls_pred, mask_pred, attn_mask = self._forward_head(
                query_feat,
                mask_features,
                msm_used[(i + 1) % self.num_transformer_feat_level].shape[-2:],
            )
            cls_pred_list.append(cls_pred)
            mask_pred_list.append(mask_pred)
        return query_feat, cls_pred_list, mask_pred_list

    def forward(self, x, batch_data_samples: SampleList) -> Tuple[List[Tensor], List[Tensor]]:
        feats, query_embed, geo_tuple = x
        geo_raw, d_sig, d_rel, smooth_alpha = geo_tuple[:4]

        batch_size = len(batch_data_samples)
        if query_embed.ndim == 2:
            query_embed = query_embed.expand(batch_size, -1, -1)

        feats = list(feats)
        feats[0] = self.dqcm(feats) + feats[0]
        sem_feat, multi_scale_memorys = self.pixel_decoder(feats)

        sem_used, msm_used = apply_feature_smoothing(
            sem_feat,
            multi_scale_memorys,
            smooth_alpha if self.training else None,
            num_levels=self.num_transformer_feat_level,
        )

        raw_decoder_inputs = [
            self.decoder_input_projs[i](msm_used[i]) for i in range(self.num_transformer_feat_level)
        ]
        pyramid_shapes = [m.shape[-2:] for m in msm_used]
        mask_features, fused_inputs, _ = self.geometric_tempering.inject(
            sem_used, raw_decoder_inputs, pyramid_shapes, geo_raw, d_sig, d_rel
        )

        decoder_inputs, decoder_pos = [], []
        for i in range(self.num_transformer_feat_level):
            di = fused_inputs[i].flatten(2).permute(0, 2, 1) + self.level_embed.weight[i].view(1, 1, -1)
            decoder_inputs.append(di)
            mask = di.new_zeros((batch_size,) + pyramid_shapes[i], dtype=torch.bool)
            decoder_pos.append(self.decoder_positional_encoding(mask).flatten(2).permute(0, 2, 1))

        query_feat = (
            self.query_proj(query_embed)
            if self.replace_query_feat
            else self.query_feat.weight.unsqueeze(0).repeat((batch_size, 1, 1))
        )
        _, cls_pred_list, mask_pred_list = self._run_decoder_layers(
            query_feat, query_embed, mask_features, decoder_inputs, decoder_pos, msm_used
        )
        return cls_pred_list, mask_pred_list
