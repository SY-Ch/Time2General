from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS

from .dual_vfm_backbone import DualFoundationBackbone


@MODELS.register_module()
class DualFoundationBackboneLite(DualFoundationBackbone):
    """Zero-retraining accelerated backbone with per-frame asymmetric depth scaling and BF16 execution."""

    def __init__(
        self,
        seq_len: int = 5,
        num_chain_clips: int = 4,
        depth_scale: float = 0.75,
        depth_keyframes: Sequence[int] = (0, 1, 2, 3, 4),
        bf16_backbone: bool = True,
        bf16_output: Optional[bool] = None,
        clip_layout: str = "bt",
        **kwargs,
    ):
        kwargs.setdefault("stage", "temporal")
        super().__init__(seq_len=seq_len, num_chain_clips=num_chain_clips, **kwargs)
        if clip_layout not in ("bt", "tb"):
            raise ValueError(f"Unsupported clip_layout: {clip_layout}")
        if not (0.0 < float(depth_scale) <= 1.0):
            raise ValueError(f"depth_scale must be in (0, 1], got {depth_scale}")
        self.depth_scale = float(depth_scale)
        self.depth_keyframes = tuple(int(k) for k in depth_keyframes)
        self.bf16_backbone = bool(bf16_backbone)
        self.bf16_output = self.bf16_backbone if bf16_output is None else bool(bf16_output)
        self.clip_layout = clip_layout
        self._lite_precision_applied = False

    def ensure_lite_precision(self) -> None:
        target_dtype = torch.bfloat16 if self.bf16_backbone else torch.float32
        if self._lite_precision_applied and self.patch_embed.proj.weight.dtype == target_dtype:
            return
        for sub in (self.patch_embed, self.blocks, self.norm, self.depth_anything):
            sub.to(dtype=target_dtype)
        for attr in ("cls_token", "pos_embed", "mask_token"):
            param = getattr(self, attr, None)
            if isinstance(param, nn.Parameter) and param.is_floating_point():
                param.data = param.data.to(dtype=target_dtype)
        self.adapter.to(dtype=torch.float32)
        self._lite_precision_applied = True

    @staticmethod
    def _interp_keyframes_bt(
        feat_kf: torch.Tensor, b_sub: int, k_idx: List[int], clip_len: int
    ) -> torch.Tensor:
        num_k = len(k_idx)
        tail = feat_kf.shape[1:]
        src = feat_kf.view(b_sub, num_k, *tail)
        if num_k == clip_len and k_idx == list(range(clip_len)):
            return src
        if num_k == 1:
            return src.expand(b_sub, clip_len, *tail).contiguous()

        out = src.new_empty((b_sub, clip_len, *tail))
        k_pos_map = {k: i for i, k in enumerate(k_idx)}
        for t in range(clip_len):
            if t in k_pos_map:
                out[:, t] = src[:, k_pos_map[t]]
            elif t < k_idx[0]:
                out[:, t] = src[:, 0]
            elif t > k_idx[-1]:
                out[:, t] = src[:, -1]
            else:
                j = 0
                while j + 1 < num_k and not (k_idx[j] < t < k_idx[j + 1]):
                    j += 1
                w = float(t - k_idx[j]) / float(k_idx[j + 1] - k_idx[j])
                out[:, t] = (1.0 - w) * src[:, j] + w * src[:, j + 1]
        return out

    def _project_depth_attn(
        self,
        df_kf: List[torch.Tensor],
        tokens_all: torch.Tensor,
        scale_factor: float,
        patch_hd: int,
        patch_wd: int,
        patch_h: int,
        patch_w: int,
        k_idx: List[int],
        clip_len: int,
        b_sub: int,
    ) -> torch.Tensor:
        num_layers = len(self.blocks)
        num_k = len(k_idx)
        kb = b_sub * num_k
        num_tokens = tokens_all.shape[1]

        da_layers: List[torch.Tensor] = []
        for idx in range(num_layers):
            df_sp = df_kf[idx][:, 1:, :]
            da_l = torch.matmul(df_sp, tokens_all[idx].to(df_sp.dtype).t()) * scale_factor
            if (patch_hd, patch_wd) != (patch_h, patch_w):
                da_hw = da_l.permute(0, 2, 1).reshape(kb, num_tokens, patch_hd, patch_wd)
                da_up = F.interpolate(da_hw, size=(patch_h, patch_w), mode="bilinear", align_corners=False)
                da_l = da_up.reshape(kb, num_tokens, patch_h * patch_w).permute(0, 2, 1).contiguous()
            da_layers.append(da_l)
        da_kf = torch.stack(da_layers, dim=0)

        if num_k == clip_len and k_idx == list(range(clip_len)):
            return da_kf

        da_src = da_kf.view(num_layers, b_sub, num_k, patch_h * patch_w, num_tokens)
        if num_k == 1:
            return (
                da_src.expand(num_layers, b_sub, clip_len, patch_h * patch_w, num_tokens)
                .reshape(num_layers, b_sub * clip_len, patch_h * patch_w, num_tokens)
                .contiguous()
            )

        out = da_src.new_empty((num_layers, b_sub, clip_len, patch_h * patch_w, num_tokens))
        k_pos_map = {k: i for i, k in enumerate(k_idx)}
        for t in range(clip_len):
            if t in k_pos_map:
                out[:, :, t] = da_src[:, :, k_pos_map[t]]
            elif t < k_idx[0]:
                out[:, :, t] = da_src[:, :, 0]
            elif t > k_idx[-1]:
                out[:, :, t] = da_src[:, :, -1]
            else:
                j = 0
                while j + 1 < num_k and not (k_idx[j] < t < k_idx[j + 1]):
                    j += 1
                w = float(t - k_idx[j]) / float(k_idx[j + 1] - k_idx[j])
                out[:, :, t] = (1.0 - w) * da_src[:, :, j] + w * da_src[:, :, j + 1]
        return out.reshape(num_layers, b_sub * clip_len, patch_h * patch_w, num_tokens).contiguous()

    def _adapter_step(
        self,
        tok: torch.Tensor,
        tokens_idx: torch.Tensor,
        v_tokens_idx: torch.Tensor,
        da_idx: torch.Tensor,
        scale_factor: float,
    ) -> torch.Tensor:
        cls_tok, feats_sp = torch.tensor_split(tok, [1], dim=1)
        attn_rgb = torch.matmul(feats_sp, tokens_idx.to(feats_sp.dtype).t()) * scale_factor
        attn = attn_rgb + da_idx.to(feats_sp.dtype)
        if self.adapter.use_softmax:
            attn = F.softmax(attn, dim=-1)
        delta_f = torch.matmul(attn[:, :, 1:], v_tokens_idx.to(attn.dtype))
        delta_f = self.adapter.mlp_delta_f(delta_f + feats_sp) * self.adapter.scale
        return torch.cat([cls_tok, feats_sp + delta_f.to(feats_sp.dtype)], dim=1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, masks: Optional[torch.Tensor] = None):
        self.ensure_lite_precision()
        if self._temporal_training:
            return super().forward(x, masks=masks)

        total, _, h, w = x.shape
        patch_h, patch_w = h // self.patch_size, w // self.patch_size
        da_ps = int(self.depth_anything.pretrained.patch_size)
        if self.depth_scale < 1.0:
            h_d = max(da_ps, int(round(h * self.depth_scale / da_ps)) * da_ps)
            w_d = max(da_ps, int(round(w * self.depth_scale / da_ps)) * da_ps)
        else:
            h_d, w_d = h, w
        patch_hd, patch_wd = h_d // da_ps, w_d // da_ps

        use_clip = (masks is None) and (self.seq_len > 1) and (total % self.seq_len == 0)
        clip_len = self.seq_len if use_clip else 1
        num_clips = total // clip_len
        k_idx = sorted({k for k in self.depth_keyframes if 0 <= k < clip_len}) if clip_len > 1 else [0]
        if not k_idx:
            k_idx = [clip_len // 2]

        chunk = self.backbone_chunk if self.backbone_chunk > 0 else total
        b_chunk = max(1, chunk // clip_len)

        outs_chunks = [[] for _ in range(len(self.out_indices))]
        q_list, g_list, ds_list, dr_list = [], [], [], []
        use_amp_bf16 = bool(self.bf16_backbone and x.is_cuda)
        in_dtype = torch.bfloat16 if self.bf16_backbone else torch.float32
        scale_factor = int(self.adapter.embed_dims) ** -0.5

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp_bf16):
            tokens_all = self.adapter.get_tokens(-1)
            v_tokens_all = self.adapter.mlp_token2feat(tokens_all[:, 1:, :])

            for bs in range(0, num_clips, b_chunk):
                be = min(num_clips, bs + b_chunk)
                b_sub = be - bs
                if self.clip_layout == "tb" and clip_len > 1 and num_clips > 1:
                    x_bt = x.view(clip_len, num_clips, 3, h, w)[:, bs:be].permute(1, 0, 2, 3, 4).contiguous()
                else:
                    x_bt = x[bs * clip_len : be * clip_len].view(b_sub, clip_len, 3, h, w)

                x_kf = x_bt[:, k_idx].reshape(b_sub * len(k_idx), 3, h, w).to(in_dtype)
                x_kf_d = (
                    F.interpolate(x_kf, size=(h_d, w_d), mode="bilinear", align_corners=False)
                    if (h_d, w_d) != (h, w)
                    else x_kf
                )

                df_kf = self.depth_anything.pretrained.forward_features_extra(x_kf_d)
                g_kf, ds_kf, dr_kf = self._extract_dpt_geometry(df_kf, patch_hd, patch_wd)
                if (4 * patch_hd, 4 * patch_wd) != (4 * patch_h, 4 * patch_w):
                    target_4 = (4 * patch_h, 4 * patch_w)
                    g_kf = F.interpolate(g_kf, size=target_4, mode="bilinear", align_corners=False)
                    ds_kf = F.interpolate(ds_kf, size=target_4, mode="bilinear", align_corners=False)
                    dr_kf = F.interpolate(dr_kf, size=target_4, mode="bilinear", align_corners=False)

                g_bt = self._interp_keyframes_bt(g_kf, b_sub, k_idx, clip_len)
                ds_bt = self._interp_keyframes_bt(ds_kf, b_sub, k_idx, clip_len)
                dr_bt = self._interp_keyframes_bt(dr_kf, b_sub, k_idx, clip_len)

                da_all = self._project_depth_attn(
                    df_kf, tokens_all, scale_factor, patch_hd, patch_wd, patch_h, patch_w, k_idx, clip_len, b_sub
                )
                del df_kf, x_kf, x_kf_d

                x_sub = x_bt.reshape(b_sub * clip_len, 3, h, w).to(in_dtype)
                m_sub = None if masks is None else masks[bs * clip_len : be * clip_len]
                tok = self.prepare_tokens_with_masks(x_sub, m_sub)
                o_c = []
                for idx, blk in enumerate(self.blocks):
                    tok = blk(tok)
                    tok = self._adapter_step(tok, tokens_all[idx], v_tokens_all[idx], da_all[idx], scale_factor)
                    if idx in self.out_indices:
                        o_c.append(
                            tok[:, 1:, :].permute(0, 2, 1).reshape(b_sub * clip_len, -1, patch_h, patch_w).contiguous()
                        )
                o_c, q_c = self.adapter.return_auto(o_c)
                o_c = self._resize_pyramid(o_c)

                if self.clip_layout == "tb" and clip_len > 1 and num_clips > 1:
                    o_c = [
                        t.view(b_sub, clip_len, *t.shape[1:])
                        .permute(1, 0, 2, 3, 4)
                        .reshape(clip_len * b_sub, *t.shape[1:])
                        for t in o_c
                    ]
                    g_c = g_bt.permute(1, 0, 2, 3, 4).reshape(clip_len * b_sub, *g_bt.shape[2:])
                    ds_c = ds_bt.permute(1, 0, 2, 3, 4).reshape(clip_len * b_sub, *ds_bt.shape[2:])
                    dr_c = dr_bt.permute(1, 0, 2, 3, 4).reshape(clip_len * b_sub, *dr_bt.shape[2:])
                else:
                    g_c = g_bt.reshape(b_sub * clip_len, *g_bt.shape[2:])
                    ds_c = ds_bt.reshape(b_sub * clip_len, *ds_bt.shape[2:])
                    dr_c = dr_bt.reshape(b_sub * clip_len, *dr_bt.shape[2:])

                keep_bf16 = bool(self.bf16_output and self.bf16_backbone and x.is_cuda)
                for li, feat in enumerate(o_c):
                    outs_chunks[li].append(feat.to(torch.bfloat16) if keep_bf16 else feat.float())
                q_list.append(q_c.float() if q_c is not None else None)
                g_list.append(g_c.float())
                ds_list.append(ds_c.float())
                dr_list.append(dr_c.float())

        if self.clip_layout == "tb" and clip_len > 1 and num_clips > 1 and len(g_list) > 1:
            outs = [
                torch.cat([c.view(clip_len, -1, *c.shape[1:]) for c in lst], dim=1).reshape(total, *lst[0].shape[1:])
                for lst in outs_chunks
            ]
            g_out = torch.cat([t.view(clip_len, -1, *t.shape[1:]) for t in g_list], dim=1).reshape(total, *g_list[0].shape[1:])
            ds_out = torch.cat([t.view(clip_len, -1, *t.shape[1:]) for t in ds_list], dim=1).reshape(total, *ds_list[0].shape[1:])
            dr_out = torch.cat([t.view(clip_len, -1, *t.shape[1:]) for t in dr_list], dim=1).reshape(total, *dr_list[0].shape[1:])
        else:
            outs = [torch.cat(lst, dim=0) for lst in outs_chunks]
            g_out = torch.cat(g_list, dim=0)
            ds_out = torch.cat(ds_list, dim=0)
            dr_out = torch.cat(dr_list, dim=0)

        return outs, self._merge_query_chunks(q_list), (
            g_out,
            ds_out,
            dr_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
