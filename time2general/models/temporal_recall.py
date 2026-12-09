from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import caffe2_xavier_init

from .memory_bank import ProtectedMemoryBank
from .temporal_losses import (
    boundary_affinity_features,
    compute_degraded_chain_losses,
    depth_positional_encoding,
    semantic_probabilities,
)


class UnconstrainedTemporalRecall(nn.Module):
    """Multi-granularity correspondence-free temporal recall over a protected memory bank."""

    def __init__(
        self,
        feat_channels: int = 256,
        num_classes: int = 15,
        num_queries: int = 100,
        num_levels: int = 3,
        num_heads: int = 8,
        num_anchors: int = 2,
        tau_write: float = 0.62,
        intra_drop_prob: float = 0.30,
        sky_class_idx: int = 9,
        recall_mode: str = "protected",
        loss_cons_weight: float = 2.0,
        loss_temp_weight: float = 1.0,
        loss_rel_weight: float = 1.0,
        drop_seed: int = 7373,
    ):
        super().__init__()
        c = int(feat_channels)
        self.feat_channels = c
        self.num_classes = int(num_classes)
        self.num_queries = int(num_queries)
        self.num_levels = int(num_levels)
        self.num_heads = int(num_heads)
        self.intra_drop_prob = float(intra_drop_prob)
        self.loss_cons_weight = float(loss_cons_weight)
        self.loss_temp_weight = float(loss_temp_weight)
        self.loss_rel_weight = float(loss_rel_weight)

        self._drop_gen = torch.Generator(device="cpu")
        self._drop_gen.manual_seed(int(drop_seed))

        self.memory_bank = ProtectedMemoryBank(
            feat_channels=c,
            num_queries=self.num_queries,
            num_anchors=num_anchors,
            tau_write=tau_write,
            sky_class_idx=sky_class_idx,
            recall_mode=recall_mode,
        )

        self.query_proj = nn.Sequential(
            nn.Conv2d(2 * c + 10, c, kernel_size=1, bias=False),
            nn.GroupNorm(32, c),
        )
        self.kv_proj = nn.Sequential(
            nn.Conv2d(2 * c + 10, c, kernel_size=1, bias=False),
            nn.GroupNorm(32, c),
        )

        self.intra_role_embed = nn.Parameter(torch.zeros(2, c))
        self.intra_feat_attn = nn.MultiheadAttention(c, self.num_heads, dropout=0.0, batch_first=True)
        self.intra_feat_gate = nn.Sequential(
            nn.Conv2d(3 * c + 4, c // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, c // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 2, c, kernel_size=1),
        )
        self.intra_mask_proj = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.intra_pyramid_projs = nn.ModuleList([nn.Conv2d(c, c, kernel_size=1) for _ in range(self.num_levels)])
        self.intra_mask_scale = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.intra_pyramid_scale = nn.Parameter(torch.zeros(self.num_levels, 1, c, 1, 1))

        self.bank_role_embed = nn.Parameter(torch.zeros(2, c))
        self.bank_feat_attn = nn.MultiheadAttention(c, self.num_heads, dropout=0.0, batch_first=True)
        self.bank_feat_gate = nn.Sequential(
            nn.Conv2d(3 * c + 4, c // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, c // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 2, c, kernel_size=1),
        )
        self.bank_mask_proj = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.bank_pyramid_projs = nn.ModuleList([nn.Conv2d(c, c, kernel_size=1) for _ in range(self.num_levels)])
        self.bank_mask_scale = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.bank_pyramid_scale = nn.Parameter(torch.zeros(self.num_levels, 1, c, 1, 1))

        self.boundary_val_proj = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, c, affine=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=1, bias=False),
        )
        self.boundary_affinity_gate = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, c, kernel_size=1),
        )
        self.boundary_scale = nn.Parameter(torch.zeros(1, c, 1, 1))

        self.query_norm = nn.LayerNorm(c)
        self.intra_query_role = nn.Parameter(torch.zeros(2, 1, c))
        self.intra_query_attn = nn.MultiheadAttention(c, self.num_heads, dropout=0.0, batch_first=True)
        self.intra_query_gate = nn.Sequential(nn.Linear(3 * c, c // 2), nn.ReLU(inplace=True), nn.Linear(c // 2, c))
        self.intra_query_scale = nn.Parameter(torch.zeros(1, 1, c))

        self.bank_query_role = nn.Parameter(torch.zeros(2, 1, c))
        self.bank_query_attn = nn.MultiheadAttention(c, self.num_heads, dropout=0.0, batch_first=True)
        self.bank_query_gate = nn.Sequential(nn.Linear(3 * c, c // 2), nn.ReLU(inplace=True), nn.Linear(c // 2, c))
        self.bank_query_scale = nn.Parameter(torch.zeros(1, 1, c))

    def init_weights(self) -> None:
        self.memory_bank.init_weights()
        for seq in (self.query_proj, self.kv_proj):
            caffe2_xavier_init(seq[0], bias=0)
            nn.init.ones_(seq[1].weight)
            nn.init.zeros_(seq[1].bias)
        for role in (self.intra_role_embed, self.bank_role_embed, self.intra_query_role, self.bank_query_role):
            nn.init.normal_(role, std=0.02)
        for attn in (self.intra_feat_attn, self.bank_feat_attn, self.intra_query_attn, self.bank_query_attn):
            attn._reset_parameters()
        for gate in (self.intra_feat_gate, self.bank_feat_gate):
            caffe2_xavier_init(gate[0], bias=0)
            nn.init.ones_(gate[1].weight)
            nn.init.zeros_(gate[1].bias)
            nn.init.xavier_uniform_(gate[3].weight, gain=0.1)
            nn.init.zeros_(gate[3].bias)
        for conv in (self.intra_mask_proj, self.bank_mask_proj, *self.intra_pyramid_projs, *self.bank_pyramid_projs):
            caffe2_xavier_init(conv, bias=0)
        caffe2_xavier_init(self.boundary_val_proj[0], bias=0)
        caffe2_xavier_init(self.boundary_val_proj[3], bias=0)
        caffe2_xavier_init(self.boundary_affinity_gate[0], bias=0)
        nn.init.ones_(self.boundary_affinity_gate[1].weight)
        nn.init.zeros_(self.boundary_affinity_gate[1].bias)
        nn.init.xavier_uniform_(self.boundary_affinity_gate[3].weight, gain=0.1)
        nn.init.zeros_(self.boundary_affinity_gate[3].bias)
        nn.init.ones_(self.query_norm.weight)
        nn.init.zeros_(self.query_norm.bias)
        for qgate in (self.intra_query_gate, self.bank_query_gate):
            nn.init.xavier_uniform_(qgate[0].weight)
            nn.init.zeros_(qgate[0].bias)
            nn.init.xavier_uniform_(qgate[2].weight, gain=0.1)
            nn.init.zeros_(qgate[2].bias)
        for scale in self.scale_parameters():
            nn.init.zeros_(scale)

    def scale_parameters(self) -> List[nn.Parameter]:
        return [
            self.intra_mask_scale, self.intra_pyramid_scale, self.bank_mask_scale,
            self.bank_pyramid_scale, self.boundary_scale, self.intra_query_scale, self.bank_query_scale,
        ]

    def sample_intra_drop(self, batch_size: int, mem_state: Optional[Dict[str, Any]]) -> Optional[torch.Tensor]:
        if self.training and self.intra_drop_prob > 0.0 and mem_state is not None and bool(mem_state["anc_valid"].any()):
            return torch.rand(batch_size, generator=self._drop_gen) < self.intra_drop_prob
        return None

    def forward_clip_step(
        self, mask_base: torch.Tensor, dib: List[torch.Tensor], dpe: List[torch.Tensor],
        msm_used: List[torch.Tensor], geo_feat: torch.Tensor, d_sig: torch.Tensor, d_rel: torch.Tensor,
        prob_init: torch.Tensor, query_embed: torch.Tensor, query_feat_base: torch.Tensor,
        level_embed_weight: torch.Tensor, decode_layers_fn: Callable, forward_head_fn: Callable,
        clip_len: int, batch_size: int, mem_state: Optional[Dict[str, Any]] = None,
        detach_mem: bool = True, update_mem: bool = True, drop_intra_mask: Optional[torch.Tensor] = None,
    ):
        c, dev = self.feat_channels, mask_base.device
        h4, w4 = mask_base.shape[-2:]
        h16, w16 = msm_used[1].shape[-2:]
        mh, mw = max(1, h16 // 2), max(1, w16 // 2)
        ntok = mh * mw
        num_anchors = self.memory_bank.num_anchors
        suppressed = self.memory_bank.recall_mode == "suppressed"

        geo_16 = F.adaptive_avg_pool2d(geo_feat, (h16, w16))
        d_sig_16 = F.adaptive_avg_pool2d(d_sig, (h16, w16))
        d_rel_16 = F.adaptive_avg_pool2d(d_rel, (h16, w16))
        rel_logits_16, rel_16, conflict_16 = self.memory_bank.estimate_reliability(
            msm_used[1], geo_16, d_sig_16, d_rel_16, prob_init, self.num_classes
        )

        in_16 = torch.cat([msm_used[1], geo_16, depth_positional_encoding(d_rel_16, d_sig_16)], dim=1)
        q_tb = self.query_proj(in_16).flatten(2).permute(0, 2, 1).view(clip_len, batch_size, h16 * w16, c)
        kv_raw_tb = (
            self.kv_proj(F.adaptive_avg_pool2d(in_16, (mh, mw))).flatten(2).permute(0, 2, 1).view(clip_len, batch_size, ntok, c)
        )
        rel_kv_tb = F.adaptive_avg_pool2d(rel_16, (mh, mw)).flatten(2).permute(0, 2, 1).view(clip_len, batch_size, ntok, 1)
        rel_mean_tb = rel_16.view(clip_len, batch_size, 1, h16, w16).mean(dim=(2, 3, 4))

        keep_intra_f, keep_intra_q = None, None
        if drop_intra_mask is not None:
            keep = (~drop_intra_mask.to(dev)).to(mask_base.dtype)
            keep_intra_f = keep.view(1, batch_size, 1, 1, 1).expand(clip_len, batch_size, 1, 1, 1).reshape(-1, 1, 1, 1)
            keep_intra_q = keep.view(1, batch_size, 1, 1).expand(clip_len, batch_size, 1, 1).reshape(-1, 1, 1)

        intra_roles = torch.tensor([1 if t == (clip_len // 2) else 0 for t in range(clip_len)], device=dev, dtype=torch.long)
        kv_intra = ((0.20 + 0.80 * rel_kv_tb) * kv_raw_tb) + self.intra_role_embed[intra_roles].view(clip_len, 1, 1, c)
        if clip_len > 1:
            r_intra_frames = []
            for t in range(clip_len):
                sup = [s for s in range(clip_len) if s != t]
                kv_s = kv_intra[sup].permute(1, 0, 2, 3).reshape(batch_size, len(sup) * ntok, c)
                r_intra_frames.append(self.intra_feat_attn(q_tb[t], kv_s, kv_s, need_weights=False)[0])
            r_intra = torch.stack(r_intra_frames, dim=0).reshape(clip_len * batch_size, h16, w16, c).permute(0, 3, 1, 2).contiguous()
            f_intra_gate = torch.sigmoid(
                self.intra_feat_gate(torch.cat([msm_used[1], r_intra, geo_16, d_sig_16, d_rel_16, 1.0 - rel_16, conflict_16], dim=1))
            ) * (0.25 + 0.75 * (1.0 - rel_16))
            gated_intra = f_intra_gate * r_intra
            delta_intra_mask = self.intra_mask_scale * self.intra_mask_proj(
                F.interpolate(gated_intra, size=(h4, w4), mode="bilinear", align_corners=False)
            )
            if keep_intra_f is not None:
                delta_intra_mask = delta_intra_mask * keep_intra_f
        else:
            gated_intra = None
            delta_intra_mask = mask_base.new_zeros((clip_len * batch_size, c, h4, w4))

        use_mem = (mem_state is not None) and self.memory_bank.uses_bank
        if use_mem:
            bnd_kv_r = mem_state["bnd_kv"] + self.bank_role_embed[0].view(1, 1, c)
            anc_kv_r = (mem_state["anc_kv"] + self.bank_role_embed[1].view(1, 1, 1, c)).reshape(batch_size, num_anchors * ntok, c)
            kv_mem = torch.cat([bnd_kv_r, anc_kv_r], dim=1)
            bnd_pad = (~mem_state["bnd_valid"]).view(batch_size, 1).expand(batch_size, ntok)
            anc_pad = (~mem_state["anc_valid"]).unsqueeze(-1).expand(batch_size, num_anchors, ntok).reshape(batch_size, num_anchors * ntok)
            pad_mem = torch.cat([bnd_pad, anc_pad], dim=1)
            valid_b = (~pad_mem).any(dim=1)
            r_mem_tb = q_tb.new_zeros((clip_len, batch_size, h16 * w16, c))
            if bool(valid_b.any()):
                vb_idx = valid_b.nonzero(as_tuple=False).squeeze(1)
                kv_vb, pad_vb = kv_mem[vb_idx], pad_mem[vb_idx]
                rm_frames = [
                    self.bank_feat_attn(q_tb[t, vb_idx], kv_vb, kv_vb, key_padding_mask=pad_vb, need_weights=False)[0]
                    for t in range(clip_len)
                ]
                r_mem_tb[:, vb_idx] = torch.stack(rm_frames, dim=0)
            r_mem = r_mem_tb.reshape(clip_len * batch_size, h16, w16, c).permute(0, 3, 1, 2).contiguous()
            f_mem_gate = torch.sigmoid(
                self.bank_feat_gate(torch.cat([msm_used[1], r_mem, geo_16, d_sig_16, d_rel_16, 1.0 - rel_16, conflict_16], dim=1))
            )
            if suppressed:
                f_mem_gate = f_mem_gate * (0.12 + 0.88 * (1.0 - rel_16))
            valid_f = valid_b.view(1, batch_size, 1, 1, 1).expand(clip_len, batch_size, 1, 1, 1).reshape(-1, 1, 1, 1).to(mask_base.dtype)
            gated_mem = f_mem_gate * r_mem
            delta_mem_mask = (
                self.bank_mask_scale
                * self.bank_mask_proj(F.interpolate(gated_mem, size=(h4, w4), mode="bilinear", align_corners=False))
                * valid_f
            )
        else:
            valid_f, gated_mem = None, None
            delta_mem_mask = mask_base.new_zeros((clip_len * batch_size, c, h4, w4))

        decoder_inputs = []
        for i in range(self.num_levels):
            di, hw_i = dib[i], msm_used[i].shape[-2:]
            if gated_intra is not None:
                d_i = self.intra_pyramid_scale[i] * self.intra_pyramid_projs[i](
                    F.interpolate(gated_intra, size=hw_i, mode="bilinear", align_corners=False)
                )
                di = di + (d_i * keep_intra_f if keep_intra_f is not None else d_i)
            if gated_mem is not None:
                di = di + self.bank_pyramid_scale[i] * self.bank_pyramid_projs[i](
                    F.interpolate(gated_mem, size=hw_i, mode="bilinear", align_corners=False)
                ) * valid_f
            decoder_inputs.append(di.flatten(2).permute(0, 2, 1) + level_embed_weight[i].view(1, 1, -1))

        delta_loc = self._fine_boundary_recall(
            mask_base, geo_feat, d_sig, d_rel, clip_len, batch_size, mem_state, use_mem, drop_intra_mask
        )
        mask_features = mask_base + delta_intra_mask + delta_mem_mask + delta_loc
        query_feat, cls_pred_list, mask_pred_list = decode_layers_fn(
            query_feat_base, query_embed, mask_features, decoder_inputs, dpe, msm_used
        )
        q_norm_tb, query_feat_final = self._object_query_recall(
            query_feat, rel_mean_tb, intra_roles, clip_len, batch_size, mem_state, use_mem, keep_intra_q, mask_base.dtype
        )
        cls_final, mask_final, _ = forward_head_fn(query_feat_final, mask_features, msm_used[0].shape[-2:])
        cls_pred_list[-1], mask_pred_list[-1] = cls_final, mask_final

        prob_4 = semantic_probabilities(cls_final.detach(), mask_final.detach())
        score = self.memory_bank.compute_frame_score(prob_4, rel_16, rel_mean_tb, self.num_classes, clip_len, batch_size)
        new_mem = (
            self.memory_bank.update_state(
                mem_state, mask_base, geo_feat, d_sig, d_rel, rel_16, rel_kv_tb, rel_mean_tb,
                kv_raw_tb, q_norm_tb, score, clip_len, batch_size, detach_mem=detach_mem,
            )
            if (update_mem and self.memory_bank.uses_bank)
            else None
        )
        return cls_pred_list, mask_pred_list, rel_logits_16, rel_16, score, new_mem

    def _fine_boundary_recall(
        self, mask_base, geo_feat, d_sig, d_rel, clip_len, batch_size, mem_state, use_mem, drop_intra_mask
    ) -> torch.Tensor:
        c, h4, w4 = self.feat_channels, mask_base.shape[-2], mask_base.shape[-1]
        mb_tb = mask_base.view(clip_len, batch_size, c, h4, w4)
        fg_tb = geo_feat.view(clip_len, batch_size, c, h4, w4)
        ds_tb = d_sig.view(clip_len, batch_size, 1, h4, w4)
        dr_tb = d_rel.view(clip_len, batch_size, 1, h4, w4)
        keep_intra_b = (
            mask_base.new_ones((batch_size, 1, 1, 1))
            if drop_intra_mask is None
            else (~drop_intra_mask.to(mask_base.device)).view(batch_size, 1, 1, 1).to(mask_base.dtype)
        )
        loc_frames = []
        for t in range(clip_len):
            acc = mask_base.new_zeros((batch_size, c, h4, w4))
            denom = mask_base.new_zeros((batch_size, 1, 1, 1))
            for s in (s_i for s_i in (t - 1, t + 1) if 0 <= s_i < clip_len):
                diff = mb_tb[s] - mb_tb[t]
                val = self.boundary_val_proj(diff) * (diff.abs().amax(dim=(1, 2, 3), keepdim=True) > 1e-6).to(diff.dtype)
                aff = boundary_affinity_features(dr_tb[t], dr_tb[s], ds_tb[t], ds_tb[s], fg_tb[t], fg_tb[s], mb_tb[t], mb_tb[s])
                acc = acc + (torch.sigmoid(self.boundary_affinity_gate(aff)) * val) * keep_intra_b
                denom = denom + keep_intra_b
            if t == 0 and use_mem:
                bnd_v = mem_state["bnd_valid"].view(batch_size, 1, 1, 1).to(mb_tb.dtype)
                diff_b = mem_state["bnd_mb"] - mb_tb[0]
                val_b = self.boundary_val_proj(diff_b) * (diff_b.abs().amax(dim=(1, 2, 3), keepdim=True) > 1e-6).to(diff_b.dtype) * bnd_v
                aff_b = boundary_affinity_features(
                    dr_tb[0], mem_state["bnd_dr"], ds_tb[0], mem_state["bnd_ds"],
                    fg_tb[0], mem_state["bnd_fg"], mb_tb[0], mem_state["bnd_mb"],
                )
                w_bnd = (0.20 + 0.80 * mem_state["bnd_rel4"]) if self.memory_bank.recall_mode == "suppressed" else 1.0
                acc = acc + torch.sigmoid(self.boundary_affinity_gate(aff_b)) * val_b * w_bnd
                denom = denom + bnd_v
            loc_frames.append(acc / denom.clamp_min(1.0))
        return self.boundary_scale * torch.stack(loc_frames, dim=0).reshape(clip_len * batch_size, c, h4, w4)

    def _object_query_recall(
        self, query_feat, rel_mean_tb, intra_roles, clip_len, batch_size, mem_state, use_mem, keep_intra_q, target_dtype
    ):
        num_q, c = self.num_queries, self.feat_channels
        num_anchors = self.memory_bank.num_anchors
        q_norm_tb = self.query_norm(query_feat.view(clip_len, batch_size, num_q, c))
        rel_flat_q = rel_mean_tb.reshape(clip_len * batch_size, 1, 1)

        if clip_len > 1:
            kv_q_intra = ((0.20 + 0.80 * rel_mean_tb).view(clip_len, batch_size, 1, 1) * q_norm_tb) + self.intra_query_role[
                intra_roles
            ].view(clip_len, 1, 1, c)
            rq_intra_frames = []
            for t in range(clip_len):
                sup = [s for s in range(clip_len) if s != t]
                kv_qs = kv_q_intra[sup].permute(1, 0, 2, 3).reshape(batch_size, len(sup) * num_q, c)
                rq_intra_frames.append(self.intra_query_attn(q_norm_tb[t], kv_qs, kv_qs, need_weights=False)[0])
            r_q_intra = torch.stack(rq_intra_frames, dim=0).reshape(clip_len * batch_size, num_q, c)
            q_intra_gate = torch.sigmoid(
                self.intra_query_gate(torch.cat([query_feat, r_q_intra, query_feat * r_q_intra], dim=-1))
            ) * (0.25 + 0.75 * (1.0 - rel_flat_q))
            delta_q_intra = self.intra_query_scale * (q_intra_gate * r_q_intra)
            if keep_intra_q is not None:
                delta_q_intra = delta_q_intra * keep_intra_q
        else:
            delta_q_intra = query_feat.new_zeros((clip_len * batch_size, num_q, c))

        if use_mem:
            bnd_q_r = mem_state["bnd_q"] + self.bank_query_role[0].view(1, 1, c)
            anc_q_r = (mem_state["anc_q"] + self.bank_query_role[1].view(1, 1, 1, c)).reshape(batch_size, num_anchors * num_q, c)
            kv_q_mem = torch.cat([bnd_q_r, anc_q_r], dim=1)
            q_bnd_pad = (~mem_state["bnd_valid"]).view(batch_size, 1).expand(batch_size, num_q)
            q_anc_pad = (~mem_state["anc_valid"]).unsqueeze(-1).expand(batch_size, num_anchors, num_q).reshape(batch_size, num_anchors * num_q)
            pad_q_mem = torch.cat([q_bnd_pad, q_anc_pad], dim=1)
            valid_qb = (~pad_q_mem).any(dim=1)
            r_q_mem_tb = q_norm_tb.new_zeros((clip_len, batch_size, num_q, c))
            if bool(valid_qb.any()):
                vqb_idx = valid_qb.nonzero(as_tuple=False).squeeze(1)
                kqv_vb, qpad_vb = kv_q_mem[vqb_idx], pad_q_mem[vqb_idx]
                rq_mem_frames = [
                    self.bank_query_attn(q_norm_tb[t, vqb_idx], kqv_vb, kqv_vb, key_padding_mask=qpad_vb, need_weights=False)[0]
                    for t in range(clip_len)
                ]
                r_q_mem_tb[:, vqb_idx] = torch.stack(rq_mem_frames, dim=0)
            r_q_mem = r_q_mem_tb.reshape(clip_len * batch_size, num_q, c)
            q_mem_gate = torch.sigmoid(self.bank_query_gate(torch.cat([query_feat, r_q_mem, query_feat * r_q_mem], dim=-1)))
            if self.memory_bank.recall_mode == "suppressed":
                q_mem_gate = q_mem_gate * (0.12 + 0.88 * (1.0 - rel_flat_q))
            valid_qf = valid_qb.view(1, batch_size, 1, 1).expand(clip_len, batch_size, 1, 1).reshape(-1, 1, 1).to(target_dtype)
            delta_q_mem = self.bank_query_scale * (q_mem_gate * r_q_mem) * valid_qf
        else:
            delta_q_mem = query_feat.new_zeros((clip_len * batch_size, num_q, c))

        return q_norm_tb, query_feat + delta_q_intra + delta_q_mem

    def compute_chain_losses(
        self, p_stud_0, cls_clips, mask_clips, rel_logits_clips, rel_prob_clips, score_clips,
        p_teach, prob_init, deg_map_16, dr_clean, h4, w4, clip_len, batch_size,
    ) -> Dict[str, torch.Tensor]:
        return compute_degraded_chain_losses(
            p_stud_0, cls_clips, mask_clips, rel_logits_clips, rel_prob_clips, score_clips,
            p_teach, prob_init, deg_map_16, dr_clean, self.scale_parameters(), self.num_classes,
            self.loss_cons_weight, self.loss_temp_weight, self.loss_rel_weight, h4, w4, clip_len, batch_size,
        )
