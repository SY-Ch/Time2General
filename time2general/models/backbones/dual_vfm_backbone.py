from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS

from ..geometric_tempering import AsymmetricPatchMasker
from .adapter import CrossModalTokenAdapter
from .depth_anything_v2 import DepthAnythingV2
from .dinov2 import DinoVisionTransformer


class DegradedChainSampler:
    """Sample variable-severity progressive and intermittent appearance degradations across S clips."""

    def __init__(self, seq_len: int = 5, num_chain_clips: int = 4, seed: int = 7272):
        self.seq_len = int(seq_len)
        self.num_chain_clips = int(num_chain_clips)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))

    def sample(
        self, total_frames: int, grid_h: int, grid_w: int, img_h: int, img_w: int, device: torch.device
    ):
        num_clips = self.num_chain_clips
        clip_len = self.seq_len
        chain_len = num_clips * clip_len
        num_chains = total_frames // chain_len
        gen = self.generator

        active_stb = torch.zeros((num_clips, clip_len, num_chains), dtype=torch.bool)
        blocks_stb = torch.zeros((num_clips, clip_len, num_chains), dtype=torch.long)
        alpha_stb = torch.zeros((num_clips, clip_len, num_chains), dtype=torch.float32)
        veil_stb = torch.zeros((num_clips, clip_len, num_chains), dtype=torch.float32)

        def _mark(
            s_idx: int,
            frames: List[int],
            b_idx: int,
            b_lo: int,
            b_hi: int,
            a_lo: float,
            a_hi: float,
            v_lo: float,
            v_hi: float,
        ):
            for t in frames:
                active_stb[s_idx, t, b_idx] = True
                blocks_stb[s_idx, t, b_idx] = int(torch.randint(b_lo, b_hi + 1, (1,), generator=gen).item())
                alpha_stb[s_idx, t, b_idx] = float(torch.empty(1).uniform_(a_lo, a_hi, generator=gen).item())
                veil_stb[s_idx, t, b_idx] = (
                    0.0 if v_hi <= 0.0 else float(torch.empty(1).uniform_(v_lo, v_hi, generator=gen).item())
                )

        for b in range(num_chains):
            if float(torch.rand(1, generator=gen).item()) < 0.20:
                t0 = int(torch.randint(0, clip_len, (1,), generator=gen).item())
                _mark(0, [t0], b, 1, 2, 0.15, 0.30, 0.0, 0.0)

            if num_clips > 1:
                if float(torch.rand(1, generator=gen).item()) < 0.60:
                    k1 = (
                        int(torch.randint(min(4, clip_len), clip_len + 1, (1,), generator=gen).item())
                        if clip_len > 1
                        else 1
                    )
                    f1 = torch.randperm(clip_len, generator=gen)[:k1].tolist()
                    _mark(1, f1, b, 3, 5, 0.45, 0.75, 0.45, 0.80)
                else:
                    lo1, hi1 = min(2, clip_len), min(3, clip_len)
                    k1 = int(torch.randint(lo1, hi1 + 1, (1,), generator=gen).item()) if hi1 > lo1 else lo1
                    f1 = torch.randperm(clip_len, generator=gen)[:k1].tolist()
                    _mark(1, f1, b, 2, 4, 0.25, 0.55, 0.25, 0.55)

            if num_clips > 2:
                if float(torch.rand(1, generator=gen).item()) < 0.65:
                    _mark(2, list(range(clip_len)), b, 3, 5, 0.45, 0.78, 0.45, 0.80)
                else:
                    lo2, hi2 = min(3, clip_len), min(4, clip_len)
                    k2 = int(torch.randint(lo2, hi2 + 1, (1,), generator=gen).item()) if hi2 > lo2 else lo2
                    f2 = torch.randperm(clip_len, generator=gen)[:k2].tolist()
                    _mark(2, f2, b, 2, 4, 0.30, 0.65, 0.30, 0.65)

            for s_idx in range(3, num_clips):
                u = float(torch.rand(1, generator=gen).item())
                if u < 0.55:
                    _mark(s_idx, list(range(clip_len)), b, 3, 5, 0.45, 0.78, 0.45, 0.80)
                elif u < 0.75:
                    lo3, hi3 = min(3, clip_len), min(4, clip_len)
                    k3 = int(torch.randint(lo3, hi3 + 1, (1,), generator=gen).item()) if hi3 > lo3 else lo3
                    f3 = torch.randperm(clip_len, generator=gen)[:k3].tolist()
                    _mark(s_idx, f3, b, 2, 4, 0.30, 0.65, 0.30, 0.65)

        active = active_stb.reshape(total_frames)
        n_blocks = blocks_stb.reshape(total_frames)
        alpha = alpha_stb.reshape(total_frames, 1, 1, 1)
        veil_str = veil_stb.reshape(total_frames, 1, 1, 1)

        mask_grid = torch.zeros((total_frames, grid_h, grid_w), dtype=torch.bool)
        min_bh, max_bh = max(1, grid_h // 8), max(max(1, grid_h // 8) + 1, min(grid_h, max(2, grid_h // 3 + 1)))
        min_bw, max_bw = max(1, grid_w // 8), max(max(1, grid_w // 8) + 1, min(grid_w, max(2, grid_w // 3 + 1)))

        veil_hw = torch.zeros((total_frames, 1, grid_h, grid_w), dtype=torch.float32)
        c_veil = torch.zeros((total_frames, 3, 1, 1), dtype=torch.float32)
        bh_f, bw_f = max(4, grid_h // 2), max(4, grid_w // 2)

        for n in range(total_frames):
            if not active[n]:
                continue
            for _ in range(int(n_blocks[n].item())):
                bh = min(grid_h, int(torch.randint(min_bh, max_bh, (1,), generator=gen).item()))
                bw = min(grid_w, int(torch.randint(min_bw, max_bw, (1,), generator=gen).item()))
                top = int(torch.randint(0, max(1, grid_h - bh + 1), (1,), generator=gen).item())
                left = int(torch.randint(0, max(1, grid_w - bw + 1), (1,), generator=gen).item())
                mask_grid[n, top : top + bh, left : left + bw] = True

            vs = float(veil_str[n].item())
            if vs > 0.0:
                coarse = F.interpolate(
                    torch.rand((1, 1, 8, 16), generator=gen),
                    size=(grid_h, grid_w),
                    mode="bilinear",
                    align_corners=False,
                )
                blotch_raw = (torch.rand((1, 1, bh_f, bw_f), generator=gen) - 0.35).clamp_min(0.0) / 0.65
                blotch = F.interpolate(blotch_raw, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
                veil_hw[n : n + 1] = (vs * (0.45 * coarse + 0.55 * blotch)).clamp(0.0, 0.88)
                base_col = (
                    torch.tensor([1.95, 2.15, 2.45], dtype=torch.float32)
                    if float(torch.rand(1, generator=gen).item()) < 0.50
                    else torch.tensor([1.65, 1.60, 1.45], dtype=torch.float32)
                ).view(1, 3, 1, 1)
                jitter = torch.empty((1, 3, 1, 1), dtype=torch.float32).uniform_(-0.2, 0.2, generator=gen)
                c_veil[n : n + 1] = base_col + jitter

        h16, w16 = max(1, img_h // 16), max(1, img_w // 16)
        raw_deg = torch.maximum(mask_grid.float().unsqueeze(1), torch.maximum(veil_hw, alpha))
        raw_deg = raw_deg * active.float().view(total_frames, 1, 1, 1)
        deg_map_16 = F.adaptive_avg_pool2d(raw_deg, (h16, w16))
        return (
            mask_grid.flatten(1).to(device=device, non_blocking=True),
            alpha.to(device=device, non_blocking=True),
            active.to(device=device, non_blocking=True),
            deg_map_16.to(device=device, non_blocking=True),
            veil_hw.to(device=device, non_blocking=True),
            c_veil.to(device=device, non_blocking=True),
            veil_str.to(device=device, non_blocking=True),
        )


@MODELS.register_module()
class DualFoundationBackbone(DinoVisionTransformer):
    """Frozen DINOv2 + Depth Anything V2 dual-foundation backbone with cross-modal adapter."""

    def __init__(
        self,
        adapter_cfg: dict,
        depth_encoder: str = "vitl",
        stage: str = "spatial",
        mask_prob: float = 0.5,
        mask_num_blocks: int = 3,
        mask_seed: int = 4242,
        seq_len: int = 5,
        num_chain_clips: int = 4,
        chain_seed: int = 7272,
        backbone_chunk: int = 10,
        save_frozen_backbone: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if stage not in ("spatial", "temporal"):
            raise ValueError(f"stage must be 'spatial' or 'temporal', got {stage}")
        self.stage = stage
        self.seq_len = int(seq_len)
        self.num_chain_clips = int(num_chain_clips)
        self.backbone_chunk = int(backbone_chunk)
        self.save_frozen_backbone = bool(save_frozen_backbone)

        self.adapter: CrossModalTokenAdapter = MODELS.build(adapter_cfg)
        self.depth_anything = DepthAnythingV2(encoder=depth_encoder).eval()

        self.patch_masker = AsymmetricPatchMasker(
            mask_prob=0.0 if stage == "temporal" else mask_prob,
            num_blocks=mask_num_blocks,
            seed=mask_seed,
        )
        self.chain_sampler = DegradedChainSampler(
            seq_len=self.seq_len,
            num_chain_clips=self.num_chain_clips,
            seed=chain_seed,
        )
        self._temporal_training = False
        if self.stage == "temporal":
            self._freeze_all()

    def _freeze_all(self) -> None:
        super().train(False)
        self.adapter.eval()
        self.depth_anything.eval()
        for param in self.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True):
        if self.stage == "temporal":
            self._temporal_training = bool(mode)
            self._freeze_all()
            return self
        if not mode:
            return super().train(False)
        super().train(False)
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("adapter.")
        self.adapter.train(True)
        self.depth_anything.eval()
        return self

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        state = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        if not self.save_frozen_backbone:
            for key in [k for k in state.keys() if "adapter." not in k]:
                state.pop(key)
                if destination is not None and key in destination:
                    destination.pop(key)
        return state

    def _extract_dpt_geometry(self, depth_features: List[torch.Tensor], patch_h: int, patch_w: int):
        return self.depth_anything.extract_geometry(depth_features, patch_h, patch_w)

    def _forward_tokens(
        self,
        x_sub: torch.Tensor,
        df_sub: List[torch.Tensor],
        masks_sub: Optional[torch.Tensor],
        patch_h: int,
        patch_w: int,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        batch_sub = x_sub.shape[0]
        tok = self.prepare_tokens_with_masks(x_sub, masks_sub)
        outs = []
        for idx, blk in enumerate(self.blocks):
            tok = blk(tok)
            tok = self.adapter(tok, df_sub[idx], idx, batch_first=True, has_cls_token=True)
            if idx in self.out_indices:
                outs.append(tok[:, 1:, :].permute(0, 2, 1).reshape(batch_sub, -1, patch_h, patch_w).contiguous())
        outs, queries = self.adapter.return_auto(outs)
        return self._resize_pyramid(outs), queries

    @staticmethod
    def _merge_query_chunks(q_list: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        if not q_list or q_list[0] is None:
            return None
        if q_list[0].ndim == 2:
            return q_list[0]
        return torch.cat(q_list, dim=0)

    def _forward_spatial(self, x: torch.Tensor, masks: Optional[torch.Tensor] = None):
        batch_size, _, h, w = x.shape
        patch_h, patch_w = h // self.patch_size, w // self.patch_size
        with torch.no_grad():
            depth_features = self.depth_anything.pretrained.forward_features_extra(x)
            geo_raw, d_sig, d_rel = self._extract_dpt_geometry(depth_features, patch_h, patch_w)

        smooth_alpha = None
        if masks is None and self.adapter.training and self.patch_masker.mask_prob > 0.0:
            masks, smooth_alpha = self.patch_masker.sample(batch_size, patch_h, patch_w, x.device)

        outs, queries = self._forward_tokens(x, depth_features, masks, patch_h, patch_w)
        return outs, queries, (geo_raw, d_sig, d_rel, smooth_alpha)

    @torch.no_grad()
    def _forward_temporal(self, x: torch.Tensor, masks: Optional[torch.Tensor] = None):
        total, _, h, w = x.shape
        patch_h, patch_w = h // self.patch_size, w // self.patch_size
        chain_len = self.num_chain_clips * self.seq_len
        chunk = self.backbone_chunk if self.backbone_chunk > 0 else total

        if (not self._temporal_training) or (masks is not None) or (chain_len <= 0) or (total % chain_len != 0):
            outs_chunks = [[] for _ in range(len(self.out_indices))]
            q_list, g_list, ds_list, dr_list = [], [], [], []
            for s in range(0, total, chunk):
                e = min(total, s + chunk)
                df_c = self.depth_anything.pretrained.forward_features_extra(x[s:e])
                g_c, ds_c, dr_c = self._extract_dpt_geometry(df_c, patch_h, patch_w)
                m_c = None if masks is None else masks[s:e]
                o_c, q_c = self._forward_tokens(x[s:e], df_c, m_c, patch_h, patch_w)
                for li, feat in enumerate(o_c):
                    outs_chunks[li].append(feat)
                q_list.append(q_c)
                g_list.append(g_c)
                ds_list.append(ds_c)
                dr_list.append(dr_c)
            outs = [torch.cat(lst, dim=0) for lst in outs_chunks]
            return outs, self._merge_query_chunks(q_list), (
                torch.cat(g_list, dim=0),
                torch.cat(ds_list, dim=0),
                torch.cat(dr_list, dim=0),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        masks_all, smooth_alpha, active, deg_map_16, veil_hw, c_veil, veil_str = self.chain_sampler.sample(
            total, patch_h, patch_w, h, w, x.device
        )
        clean_chunks = [[] for _ in range(len(self.out_indices))]
        deg_chunks = [[] for _ in range(len(self.out_indices))]
        q_clean_list, q_deg_list = [], []
        g_cln_list, ds_cln_list, dr_cln_list = [], [], []
        g_deg_list, ds_deg_list, dr_deg_list = [], [], []

        for s in range(0, total, chunk):
            e = min(total, s + chunk)
            x_c = x[s:e]
            df_c = self.depth_anything.pretrained.forward_features_extra(x_c)
            g_c, ds_c, dr_c = self._extract_dpt_geometry(df_c, patch_h, patch_w)
            o_cln, q_cln = self._forward_tokens(x_c, df_c, None, patch_h, patch_w)

            o_deg = [t.clone() for t in o_cln]
            q_deg = q_cln.clone() if (q_cln is not None and q_cln.ndim == 3) else q_cln
            g_d, ds_d, dr_d = g_c.clone(), ds_c.clone(), dr_c.clone()

            act_rel = active[s:e].nonzero(as_tuple=False).squeeze(1)
            if act_rel.numel() > 0:
                x_deg_act = x_c[act_rel].clone()
                v_str_act = veil_str[s:e][act_rel]
                v_pos = (v_str_act.view(-1) > 0.0).nonzero(as_tuple=False).squeeze(1)
                if v_pos.numel() > 0:
                    v_img = F.interpolate(
                        veil_hw[s:e][act_rel][v_pos], size=(h, w), mode="bilinear", align_corners=False
                    )
                    vs = v_str_act[v_pos]
                    x_sub = x_deg_act[v_pos]
                    x_mean = x_sub.mean(dim=(-2, -1), keepdim=True)
                    x_comp = (1.0 - 0.25 * vs) * x_sub + (0.25 * vs) * x_mean
                    x_deg_act[v_pos] = (1.0 - v_img) * x_comp + v_img * c_veil[s:e][act_rel][v_pos].to(x_sub.dtype)

                df_deg_act = self.depth_anything.pretrained.forward_features_extra(x_deg_act)
                g_da, ds_da, dr_da = self._extract_dpt_geometry(df_deg_act, patch_h, patch_w)
                o_act, q_act = self._forward_tokens(
                    x_deg_act, df_deg_act, masks_all[s:e][act_rel], patch_h, patch_w
                )
                for li in range(len(o_deg)):
                    o_deg[li][act_rel] = o_act[li]
                if q_act is not None and q_deg is not None and q_act.ndim == 3 and q_deg.ndim == 3:
                    q_deg[act_rel] = q_act
                g_d[act_rel] = g_da
                ds_d[act_rel] = ds_da
                dr_d[act_rel] = dr_da

            for li in range(len(self.out_indices)):
                clean_chunks[li].append(o_cln[li])
                deg_chunks[li].append(o_deg[li])
            q_clean_list.append(q_cln)
            q_deg_list.append(q_deg)
            g_cln_list.append(g_c)
            ds_cln_list.append(ds_c)
            dr_cln_list.append(dr_c)
            g_deg_list.append(g_d)
            ds_deg_list.append(ds_d)
            dr_deg_list.append(dr_d)

        outs_clean = [torch.cat(lst, dim=0) for lst in clean_chunks]
        outs_deg = [torch.cat(lst, dim=0) for lst in deg_chunks]
        return outs_deg, self._merge_query_chunks(q_deg_list), (
            torch.cat(g_deg_list, dim=0),
            torch.cat(ds_deg_list, dim=0),
            torch.cat(dr_deg_list, dim=0),
            smooth_alpha,
            outs_clean,
            self._merge_query_chunks(q_clean_list),
            deg_map_16,
            torch.cat(g_cln_list, dim=0),
            torch.cat(ds_cln_list, dim=0),
            torch.cat(dr_cln_list, dim=0),
        )

    def forward(self, x: torch.Tensor, masks: Optional[torch.Tensor] = None):
        if self.stage == "temporal":
            return self._forward_temporal(x, masks=masks)
        return self._forward_spatial(x, masks=masks)
