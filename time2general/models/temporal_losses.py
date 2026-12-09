import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def depth_positional_encoding(d_rel: torch.Tensor, d_sig: torch.Tensor) -> torch.Tensor:
    dr = d_rel.clamp_min(0.0)
    pi = math.pi
    return torch.cat(
        [
            d_rel,
            d_sig,
            torch.exp(-20.0 * dr),
            torch.exp(-5.0 * dr),
            torch.sin(pi * d_rel),
            torch.cos(pi * d_rel),
            torch.sin(2.0 * pi * d_rel),
            torch.cos(2.0 * pi * d_rel),
            torch.sin(4.0 * pi * d_rel),
            torch.cos(4.0 * pi * d_rel),
        ],
        dim=1,
    )


def semantic_probabilities(cls_logits: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
    cls_p = F.softmax(cls_logits, dim=-1)[..., :-1]
    msk_p = mask_logits.sigmoid()
    sem = torch.einsum("bqc,bqhw->bchw", cls_p, msk_p)
    nc = sem.shape[1]
    return (sem + 1e-6) / (sem.sum(dim=1, keepdim=True) + nc * 1e-6)


def boundary_affinity_features(
    dr_cur: torch.Tensor,
    dr_ref: torch.Tensor,
    ds_cur: torch.Tensor,
    ds_ref: torch.Tensor,
    fg_cur: torch.Tensor,
    fg_ref: torch.Tensor,
    mb_cur: torch.Tensor,
    mb_ref: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            (dr_cur - dr_ref).abs(),
            (ds_cur - ds_ref).abs(),
            F.cosine_similarity(fg_cur, fg_ref, dim=1, eps=1e-6).unsqueeze(1),
            F.cosine_similarity(mb_cur, mb_ref, dim=1, eps=1e-6).unsqueeze(1),
            dr_cur,
        ],
        dim=1,
    )


def compute_degraded_chain_losses(
    p_stud_0: torch.Tensor,
    cls_clips: List[List[torch.Tensor]],
    mask_clips: List[List[torch.Tensor]],
    rel_logits_clips: List[torch.Tensor],
    rel_prob_clips: List[torch.Tensor],
    score_clips: List[torch.Tensor],
    p_teach: torch.Tensor,
    prob_init: torch.Tensor,
    deg_map_16: torch.Tensor,
    dr_clean: torch.Tensor,
    scale_params: List[nn.Parameter],
    num_classes: int,
    loss_cons_weight: float,
    loss_temp_weight: float,
    loss_rel_weight: float,
    h4: int,
    w4: int,
    clip_len: int,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Chained degraded-stream consistency, temporal coherence, and reliability supervision losses."""
    tb = clip_len * batch_size
    total = p_teach.shape[0]
    cls_final_123 = torch.cat([clip[-1] for clip in cls_clips], dim=0)
    mask_final_123 = torch.cat([clip[-1] for clip in mask_clips], dim=0)

    p_stud_123 = semantic_probabilities(cls_final_123, mask_final_123)
    pt_123 = p_teach[tb:]
    deg_123_16 = deg_map_16[tb:]
    deg_4 = F.interpolate(deg_123_16, size=(h4, w4), mode="nearest")

    w_cons = (pt_123.amax(dim=1, keepdim=True) >= 0.50).float() * (1.0 + 2.5 * deg_4)
    kl_cons = (pt_123 * (pt_123.clamp_min(1e-6).log() - p_stud_123.clamp_min(1e-6).log())).sum(
        dim=1, keepdim=True
    )
    losses: Dict[str, torch.Tensor] = {
        "loss_utr_cons": loss_cons_weight * (w_cons * kl_cons).sum() / w_cons.sum().clamp_min(1.0)
    }

    p_prev_list = [p_stud_0[-batch_size:]]
    for ci in range(len(cls_clips)):
        p_ci = semantic_probabilities(cls_clips[ci][-1], mask_clips[ci][-1]).detach()
        p_prev_list.append(p_ci if ci < len(cls_clips) - 1 else p_ci[:-batch_size])
    p_stud_prev = torch.cat(p_prev_list, dim=0)

    pt_cur = p_teach[tb:]
    pt_prev = p_teach[tb - batch_size : total - batch_size]
    dr_cur = F.adaptive_avg_pool2d(dr_clean[tb:], (h4, w4))
    dr_prev = F.adaptive_avg_pool2d(dr_clean[tb - batch_size : total - batch_size], (h4, w4))
    w_temp = (
        (pt_cur.argmax(dim=1, keepdim=True) == pt_prev.argmax(dim=1, keepdim=True))
        & (pt_cur.amax(dim=1, keepdim=True) >= 0.60)
        & (pt_prev.amax(dim=1, keepdim=True) >= 0.60)
        & ((dr_cur - dr_prev).abs() < 0.05)
    ).float()
    for ci in range(len(cls_clips)):
        bnd_start = ci * tb
        w_temp[bnd_start : bnd_start + batch_size] = w_temp[bnd_start : bnd_start + batch_size] * 1.5

    kl_fwd = (p_stud_prev * (p_stud_prev.clamp_min(1e-6).log() - p_stud_123.clamp_min(1e-6).log())).sum(
        dim=1, keepdim=True
    )
    kl_bwd = (p_stud_123 * (p_stud_123.clamp_min(1e-6).log() - p_stud_prev.clamp_min(1e-6).log())).sum(
        dim=1, keepdim=True
    )
    losses["loss_utr_temp"] = (
        loss_temp_weight * (w_temp * 0.5 * (kl_fwd + kl_bwd)).sum() / w_temp.sum().clamp_min(1.0)
    )

    rel_logits_123 = torch.cat(rel_logits_clips, dim=0)
    rel_123 = torch.cat(rel_prob_clips, dim=0)
    h16, w16 = rel_logits_123.shape[-2:]
    pt_16 = F.adaptive_avg_pool2d(pt_123, (h16, w16))
    pt_16 = pt_16 / pt_16.sum(dim=1, keepdim=True).clamp_min(1e-6)
    ent_t = -(pt_16 * pt_16.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / math.log(
        float(num_classes)
    )
    conf_t = (1.0 - ent_t).clamp(0.0, 1.0)
    p0_16 = F.adaptive_avg_pool2d(prob_init[tb:], (h16, w16))
    disagree_16 = (pt_16.argmax(dim=1, keepdim=True) != p0_16.argmax(dim=1, keepdim=True)).float()
    target_rel = (
        (1.0 - (1.5 * deg_123_16).clamp(0.0, 1.0)) * (1.0 - 0.85 * disagree_16) * conf_t
    ).detach()
    losses["loss_utr_rel"] = loss_rel_weight * F.binary_cross_entropy_with_logits(
        rel_logits_123.float(), target_rel.float()
    )

    with torch.no_grad():
        clean_m = deg_123_16 < 1e-3
        deg_m = deg_123_16 > 0.45
        losses["stat_rel_clean"] = rel_123[clean_m].mean() if clean_m.any() else rel_123.mean()
        losses["stat_rel_deg"] = rel_123[deg_m].mean() if deg_m.any() else rel_123.mean()

        score_123 = torch.cat(score_clips, dim=0).reshape(-1)
        deg_frame = deg_123_16.mean(dim=(1, 2, 3))
        cf_m, df_m = deg_frame < 1e-3, deg_frame > 0.35
        losses["stat_score_clean"] = score_123[cf_m].mean() if cf_m.any() else score_123.mean()
        losses["stat_score_deg"] = score_123[df_m].mean() if df_m.any() else score_123.mean()
        losses["stat_scale_rms"] = torch.stack(
            [sc.pow(2).mean().sqrt() for sc in scale_params]
        ).mean()

    return losses
