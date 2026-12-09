import math
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import caffe2_xavier_init

VALID_RECALL_MODES = ("protected", "rolling", "suppressed", "intra_clip")


class ProtectedMemoryBank(nn.Module):
    """Reliability-guided bounded memory bank with protected clean reference and rolling slots."""

    def __init__(
        self,
        feat_channels: int = 256,
        num_queries: int = 100,
        num_anchors: int = 2,
        tau_write: float = 0.62,
        sky_class_idx: int = 9,
        recall_mode: str = "protected",
    ):
        super().__init__()
        if recall_mode not in VALID_RECALL_MODES:
            raise ValueError(f"recall_mode must be in {VALID_RECALL_MODES}, got {recall_mode}")
        self.feat_channels = int(feat_channels)
        self.num_queries = int(num_queries)
        self.num_anchors = int(num_anchors)
        self.tau_write = float(tau_write)
        self.sky_class_idx = int(sky_class_idx)
        self.recall_mode = recall_mode

        self.reliability_head = nn.Sequential(
            nn.Conv2d(2 * feat_channels + 5, feat_channels // 2, kernel_size=1, bias=False),
            nn.GroupNorm(16, feat_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels // 2, feat_channels // 4, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, feat_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels // 4, 1, kernel_size=1),
        )

        self._eval_state: Optional[Dict[str, Any]] = None
        self._cur_seq_dir: Optional[str] = None
        self._prev_first_name: Optional[str] = None
        self._prev_last_name: Optional[str] = None
        self._prev_hw: Optional[Tuple[int, int]] = None

    def init_weights(self) -> None:
        caffe2_xavier_init(self.reliability_head[0], bias=0)
        nn.init.ones_(self.reliability_head[1].weight)
        nn.init.zeros_(self.reliability_head[1].bias)
        caffe2_xavier_init(self.reliability_head[3], bias=0)
        nn.init.ones_(self.reliability_head[4].weight)
        nn.init.zeros_(self.reliability_head[4].bias)
        nn.init.normal_(self.reliability_head[6].weight, std=0.01)
        nn.init.constant_(self.reliability_head[6].bias, 0.5)

    def reset(self) -> None:
        self._eval_state = None
        self._cur_seq_dir = None
        self._prev_first_name = None
        self._prev_last_name = None
        self._prev_hw = None

    @property
    def uses_bank(self) -> bool:
        return self.recall_mode in ("protected", "rolling", "suppressed")

    def estimate_reliability(
        self,
        sem_16: torch.Tensor,
        geo_16: torch.Tensor,
        d_sig_16: torch.Tensor,
        d_rel_16: torch.Tensor,
        prob_init: torch.Tensor,
        num_classes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h16, w16 = sem_16.shape[-2:]
        with torch.no_grad():
            p0_16 = F.adaptive_avg_pool2d(prob_init, (h16, w16))
            p0_16 = p0_16 / p0_16.sum(dim=1, keepdim=True).clamp_min(1e-6)
            ent0_16 = -(p0_16 * p0_16.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / math.log(
                float(num_classes)
            )
            top1_16 = p0_16.amax(dim=1, keepdim=True)
            if 0 <= self.sky_class_idx < p0_16.shape[1]:
                conflict_16 = p0_16[:, self.sky_class_idx : self.sky_class_idx + 1] * F.relu(
                    d_rel_16 - 0.05
                )
            else:
                conflict_16 = torch.zeros_like(d_rel_16)

        rel_in = torch.cat(
            [sem_16, geo_16, d_sig_16, d_rel_16, ent0_16, 1.0 - top1_16, conflict_16], dim=1
        )
        rel_logits_16 = self.reliability_head(rel_in)
        rel_16 = torch.sigmoid(rel_logits_16)
        return rel_logits_16, rel_16, conflict_16

    @staticmethod
    @torch.no_grad()
    def compute_frame_score(
        prob_4: torch.Tensor,
        rel_16: torch.Tensor,
        rel_mean_tb: torch.Tensor,
        num_classes: int,
        clip_len: int,
        batch_size: int,
    ) -> torch.Tensor:
        h16, w16 = rel_16.shape[-2:]
        prob_16 = F.adaptive_avg_pool2d(prob_4, (h16, w16))
        prob_16 = prob_16 / prob_16.sum(dim=1, keepdim=True).clamp_min(1e-6)
        ent = -(prob_16 * prob_16.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / math.log(
            float(num_classes)
        )
        frame_conf = (1.0 - ent.mean(dim=(1, 2, 3))).clamp(0.0, 1.0).view(clip_len, batch_size)
        rel_q25 = torch.quantile(rel_16.detach().flatten(1), 0.25, dim=1).view(clip_len, batch_size)
        return 0.45 * rel_mean_tb.detach() + 0.35 * rel_q25 + 0.20 * frame_conf

    def prepare_eval_state(
        self, batch_data_samples, batch_size: int, clip_len: int, hw: Tuple[int, int]
    ):
        if batch_size != 1 or not self.uses_bank:
            return None, None
        paths = [ds.metainfo.get("img_path", "") for ds in batch_data_samples]
        if len(paths) != clip_len or not all(isinstance(p, str) and p for p in paths):
            return None, None
        seq_dir = os.path.dirname(paths[0])
        if os.path.dirname(paths[-1]) != seq_dir:
            return None, None
        first_name = os.path.basename(paths[0])
        last_name = os.path.basename(paths[-1])
        if (
            seq_dir != self._cur_seq_dir
            or self._prev_hw != hw
            or self._prev_first_name is None
            or first_name <= self._prev_first_name
        ):
            self.reset()
        state = self._eval_state
        if state is not None and self._prev_last_name is not None and first_name <= self._prev_last_name:
            state = dict(state, bnd_valid=torch.zeros_like(state["bnd_valid"]))
        return state, (seq_dir, first_name, last_name, hw)

    def commit_eval_state(self, new_state: Optional[Dict[str, Any]], meta_info) -> None:
        if meta_info is not None and new_state is not None:
            self._eval_state = new_state
            self._cur_seq_dir, self._prev_first_name, self._prev_last_name, self._prev_hw = meta_info

    def update_state(
        self,
        prev_state: Optional[Dict[str, Any]],
        mask_base: torch.Tensor,
        geo_feat: torch.Tensor,
        d_sig: torch.Tensor,
        d_rel: torch.Tensor,
        rel_16: torch.Tensor,
        rel_kv_tb: torch.Tensor,
        rel_mean_tb: torch.Tensor,
        kv_raw_tb: torch.Tensor,
        q_norm_tb: torch.Tensor,
        score: torch.Tensor,
        clip_len: int,
        batch_size: int,
        detach_mem: bool,
    ) -> Dict[str, Any]:
        c = self.feat_channels
        num_slots = self.num_anchors
        h4, w4 = mask_base.shape[-2:]
        ntok = kv_raw_tb.shape[2]

        if self.recall_mode == "suppressed":
            kv_write = (0.15 + 0.85 * rel_kv_tb) * kv_raw_tb
            q_write = (0.15 + 0.85 * rel_mean_tb).view(clip_len, batch_size, 1, 1) * q_norm_tb
        else:
            kv_write = kv_raw_tb
            q_write = q_norm_tb

        rel_4 = F.interpolate(rel_16, size=(h4, w4), mode="bilinear", align_corners=False)
        mb_tb = mask_base.view(clip_len, batch_size, c, h4, w4)
        fg_tb = geo_feat.view(clip_len, batch_size, c, h4, w4)
        ds_tb = d_sig.view(clip_len, batch_size, 1, h4, w4)
        dr_tb = d_rel.view(clip_len, batch_size, 1, h4, w4)
        r4_tb = rel_4.view(clip_len, batch_size, 1, h4, w4)

        bnd_mb, bnd_fg, bnd_ds, bnd_dr = mb_tb[-1], fg_tb[-1], ds_tb[-1], dr_tb[-1]
        bnd_rel4, bnd_kv, bnd_q = r4_tb[-1], kv_write[-1], q_write[-1]

        if detach_mem:
            bnd_mb, bnd_fg = bnd_mb.detach(), bnd_fg.detach()
            bnd_ds, bnd_dr, bnd_rel4 = bnd_ds.detach(), bnd_dr.detach(), bnd_rel4.detach()
            bnd_kv, bnd_q = bnd_kv.detach(), bnd_q.detach()
            kv_write, q_write = kv_write.detach(), q_write.detach()

        dev, dtype = mask_base.device, mask_base.dtype
        if prev_state is None:
            anc_v = [[False] * num_slots for _ in range(batch_size)]
            anc_c = [[0.0] * num_slots for _ in range(batch_size)]
            anc_a = [[0] * num_slots for _ in range(batch_size)]
            zero_kv = torch.zeros((ntok, c), device=dev, dtype=dtype)
            zero_q = torch.zeros((self.num_queries, c), device=dev, dtype=dtype)
            anc_kv_list = [[zero_kv for _ in range(num_slots)] for _ in range(batch_size)]
            anc_q_list = [[zero_q for _ in range(num_slots)] for _ in range(batch_size)]
        else:
            anc_v = [list(prev_state["anc_valid"][b].tolist()) for b in range(batch_size)]
            anc_c = [list(prev_state["anc_conf"][b]) for b in range(batch_size)]
            anc_a = [list(prev_state["anc_age"][b]) for b in range(batch_size)]
            src_kv = prev_state["anc_kv"].detach() if detach_mem else prev_state["anc_kv"]
            src_q = prev_state["anc_q"].detach() if detach_mem else prev_state["anc_q"]
            anc_kv_list = [[src_kv[b, m] for m in range(num_slots)] for b in range(batch_size)]
            anc_q_list = [[src_q[b, m] for m in range(num_slots)] for b in range(batch_size)]

        for b in range(batch_size):
            if num_slots <= 0:
                continue
            self._update_single_stream(
                b, clip_len, num_slots, score, kv_write, q_write, anc_v, anc_c, anc_a, anc_kv_list, anc_q_list
            )

        anc_kv = torch.stack([torch.stack(row, dim=0) for row in anc_kv_list], dim=0)
        anc_q = torch.stack([torch.stack(row, dim=0) for row in anc_q_list], dim=0)
        anc_valid = torch.tensor(anc_v, dtype=torch.bool, device=dev)
        return dict(
            bnd_valid=torch.ones((batch_size,), dtype=torch.bool, device=dev),
            bnd_mb=bnd_mb,
            bnd_fg=bnd_fg,
            bnd_ds=bnd_ds,
            bnd_dr=bnd_dr,
            bnd_rel4=bnd_rel4,
            bnd_kv=bnd_kv,
            bnd_q=bnd_q,
            anc_valid=anc_valid,
            anc_kv=anc_kv,
            anc_q=anc_q,
            anc_conf=anc_c,
            anc_age=anc_a,
        )

    def _update_single_stream(
        self, b: int, clip_len: int, num_slots: int, score, kv_write, q_write, anc_v, anc_c, anc_a, anc_kv, anc_q
    ) -> None:
        t_last = clip_len - 1
        if self.recall_mode == "rolling":
            if sum(anc_v[b]) == 0:
                anc_v[b][0], anc_kv[b][0], anc_q[b][0] = True, kv_write[0, b], q_write[0, b]
                anc_c[b][0], anc_a[b][0] = float(score[0, b].item()), 0
                if clip_len > 1 and num_slots > 1:
                    anc_v[b][1], anc_kv[b][1], anc_q[b][1] = True, kv_write[t_last, b], q_write[t_last, b]
                    anc_c[b][1], anc_a[b][1] = float(score[t_last, b].item()), 0
            elif not all(anc_v[b]):
                m_w = next(m for m in range(num_slots) if not anc_v[b][m])
                anc_v[b][m_w], anc_kv[b][m_w], anc_q[b][m_w] = True, kv_write[t_last, b], q_write[t_last, b]
                anc_c[b][m_w], anc_a[b][m_w] = float(score[t_last, b].item()), 0
            else:
                anc_kv[b] = anc_kv[b][1:] + [kv_write[t_last, b]]
                anc_q[b] = anc_q[b][1:] + [q_write[t_last, b]]
                anc_v[b] = anc_v[b][1:] + [True]
                anc_c[b] = anc_c[b][1:] + [float(score[t_last, b].item())]
                anc_a[b] = [a + 1 for a in anc_a[b][1:]] + [0]
            return

        for m in range(num_slots):
            if anc_v[b][m]:
                anc_a[b][m] += 1

        num_valid = sum(anc_v[b])
        t_star = int(torch.argmax(score[:, b]).item())
        s_star = float(score[t_star, b].item())
        s_last = float(score[t_last, b].item())

        if self.recall_mode == "protected":
            if num_valid == 0:
                t0 = t_star if s_star >= self.tau_write else 0
                anc_v[b][0], anc_kv[b][0], anc_q[b][0] = True, kv_write[t0, b], q_write[t0, b]
                anc_c[b][0], anc_a[b][0] = float(score[t0, b].item()), 0
                if clip_len > 1 and num_slots > 1:
                    t1 = (t_last if t_star != t_last else 0) if s_star >= self.tau_write else t_last
                    anc_v[b][1], anc_kv[b][1], anc_q[b][1] = True, kv_write[t1, b], q_write[t1, b]
                    anc_c[b][1], anc_a[b][1] = float(score[t1, b].item()), 0
            elif s_star >= self.tau_write:
                if num_slots > 1:
                    if clip_len > 1 and t_star != t_last and s_last >= 0.45:
                        anc_v[b][1], anc_kv[b][1], anc_q[b][1] = True, kv_write[t_last, b], q_write[t_last, b]
                        anc_c[b][1], anc_a[b][1] = s_last, 0
                    else:
                        anc_v[b][1], anc_kv[b][1], anc_q[b][1] = anc_v[b][0], anc_kv[b][0], anc_q[b][0]
                        anc_c[b][1], anc_a[b][1] = anc_c[b][0], anc_a[b][0]
                anc_v[b][0], anc_kv[b][0], anc_q[b][0] = True, kv_write[t_star, b], q_write[t_star, b]
                anc_c[b][0], anc_a[b][0] = s_star, 0
            elif anc_v[b][0] and anc_c[b][0] >= self.tau_write:
                if num_slots > 1:
                    anc_v[b][1], anc_kv[b][1], anc_q[b][1] = True, kv_write[t_last, b], q_write[t_last, b]
                    anc_c[b][1], anc_a[b][1] = s_last, 0
            elif not all(anc_v[b]):
                m_w = next(m for m in range(num_slots) if not anc_v[b][m])
                anc_v[b][m_w], anc_kv[b][m_w], anc_q[b][m_w] = True, kv_write[t_last, b], q_write[t_last, b]
                anc_c[b][m_w], anc_a[b][m_w] = s_last, 0
            else:
                anc_kv[b] = anc_kv[b][1:] + [kv_write[t_last, b]]
                anc_q[b] = anc_q[b][1:] + [q_write[t_last, b]]
                anc_v[b] = anc_v[b][1:] + [True]
                anc_c[b] = anc_c[b][1:] + [s_last]
                anc_a[b] = anc_a[b][1:] + [0]
            return

        if num_valid == 0:
            order = torch.argsort(score[:, b], descending=True)
            t1 = int(order[0].item())
            anc_v[b][0], anc_kv[b][0], anc_q[b][0] = True, kv_write[t1, b], q_write[t1, b]
            anc_c[b][0], anc_a[b][0] = float(score[t1, b].item()), 0
            if clip_len > 1 and num_slots > 1:
                t2 = int(order[1].item())
                s2 = float(score[t2, b].item())
                if s2 >= 0.45:
                    anc_v[b][1], anc_kv[b][1], anc_q[b][1] = True, kv_write[t2, b], q_write[t2, b]
                    anc_c[b][1], anc_a[b][1] = s2, 0
            return

        util = [anc_c[b][m] - (0.005 if m == 0 else 0.015) * anc_a[b][m] for m in range(num_slots)]
        if s_star > util[0] + 0.05 and s_star >= self.tau_write:
            if num_slots > 1:
                empty_r = [m for m in range(1, num_slots) if not anc_v[b][m]]
                m_dst = empty_r[0] if empty_r else min(range(1, num_slots), key=lambda m: util[m])
                if (not anc_v[b][m_dst]) or (util[0] >= util[m_dst]):
                    anc_v[b][m_dst], anc_kv[b][m_dst], anc_q[b][m_dst] = True, anc_kv[b][0], anc_q[b][0]
                    anc_c[b][m_dst], anc_a[b][m_dst] = anc_c[b][0], anc_a[b][0]
            anc_v[b][0], anc_kv[b][0], anc_q[b][0] = True, kv_write[t_star, b], q_write[t_star, b]
            anc_c[b][0], anc_a[b][0] = s_star, 0
        elif anc_v[b][0] and anc_c[b][0] < 0.45 and s_star > anc_c[b][0] + 0.05:
            anc_kv[b][0], anc_q[b][0] = kv_write[t_star, b], q_write[t_star, b]
            anc_c[b][0], anc_a[b][0] = s_star, 0
        else:
            empty = [m for m in range(num_slots) if not anc_v[b][m]]
            if empty:
                m_w, do_write = empty[0], s_star >= self.tau_write
            else:
                m_w = min(range(num_slots), key=lambda m: util[m])
                do_write = (s_star >= self.tau_write and s_star >= util[m_w] - 0.02) or (
                    s_star > anc_c[b][m_w] + 0.03
                )
            if do_write:
                anc_v[b][m_w], anc_kv[b][m_w], anc_q[b][m_w] = True, kv_write[t_star, b], q_write[t_star, b]
                anc_c[b][m_w], anc_a[b][m_w] = s_star, 0
