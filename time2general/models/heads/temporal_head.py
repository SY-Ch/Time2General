from typing import List, Optional

import torch
from mmseg.registry import MODELS

from ..geometric_tempering import apply_feature_smoothing
from ..temporal_losses import semantic_probabilities
from ..temporal_recall import UnconstrainedTemporalRecall
from .spatial_head import Time2GeneralSpatialHead


@MODELS.register_module()
class Time2GeneralHead(Time2GeneralSpatialHead):
    """Stage-2 frozen spatial Mask2Former head with Unconstrained Temporal Recall (UTR)."""

    def __init__(
        self,
        seq_len: int = 5,
        num_chain_clips: int = 4,
        utr_enabled: bool = True,
        recall_mode: str = "protected",
        utr_heads: int = 8,
        num_anchors: int = 2,
        tau_write: float = 0.62,
        intra_drop_prob: float = 0.30,
        sky_class_idx: int = 9,
        loss_cons_weight: float = 2.0,
        loss_temp_weight: float = 1.0,
        loss_rel_weight: float = 1.0,
        drop_seed: int = 7373,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.seq_len = int(seq_len)
        self.num_chain_clips = int(num_chain_clips)
        self.utr_enabled = bool(utr_enabled)

        self._spatial_param_names = {name for name, _ in self.named_parameters()}
        for param in self.parameters():
            param.requires_grad = False

        self.temporal_recall = UnconstrainedTemporalRecall(
            feat_channels=kwargs["feat_channels"],
            num_classes=self.num_classes,
            num_queries=self.num_queries,
            num_levels=self.num_transformer_feat_level,
            num_heads=utr_heads,
            num_anchors=num_anchors,
            tau_write=tau_write,
            intra_drop_prob=intra_drop_prob,
            sky_class_idx=sky_class_idx,
            recall_mode=recall_mode,
            loss_cons_weight=loss_cons_weight,
            loss_temp_weight=loss_temp_weight,
            loss_rel_weight=loss_rel_weight,
            drop_seed=drop_seed,
        )

    def _apply_freeze_state(self, mode: bool) -> None:
        for name, child in self.named_children():
            child.train(mode if name == "temporal_recall" else False)
        for name, param in self.named_parameters():
            param.requires_grad = name not in self._spatial_param_names

    def train(self, mode: bool = True):
        super().train(mode)
        self._apply_freeze_state(bool(mode))
        return self

    def reset_memory(self) -> None:
        self.temporal_recall.memory_bank.reset()

    def init_weights(self) -> None:
        super().init_weights()
        self.temporal_recall.init_weights()
        self._apply_freeze_state(self.training)

    def _compute_spatial_base(
        self,
        feats: List[torch.Tensor],
        query_embed: torch.Tensor,
        geo_raw: torch.Tensor,
        d_sig: torch.Tensor,
        d_rel: torch.Tensor,
        smooth_alpha: Optional[torch.Tensor],
        chunk_size: int = 10,
    ):
        total = geo_raw.shape[0]
        if total <= chunk_size:
            return self._compute_spatial_base_slice(feats, query_embed, geo_raw, d_sig, d_rel, smooth_alpha)

        mb_l, fg_l, qf_l, qe_l, p0_l = [], [], [], [], []
        msm_l = [[] for _ in range(self.num_transformer_feat_level)]
        dib_l = [[] for _ in range(self.num_transformer_feat_level)]
        dpe_l = [[] for _ in range(self.num_transformer_feat_level)]
        for s in range(0, total, chunk_size):
            e = min(total, s + chunk_size)
            f_c = [t[s:e] for t in feats]
            qe_c = query_embed if query_embed.ndim == 2 else query_embed[s:e]
            ta_c = None if smooth_alpha is None else smooth_alpha[s:e]
            mb, dib, dpe, msm, fg, qe_exp, qf, p0 = self._compute_spatial_base_slice(
                f_c, qe_c, geo_raw[s:e], d_sig[s:e], d_rel[s:e], ta_c
            )
            mb_l.append(mb)
            fg_l.append(fg)
            qe_l.append(qe_exp)
            qf_l.append(qf)
            p0_l.append(p0)
            for i in range(self.num_transformer_feat_level):
                msm_l[i].append(msm[i])
                dib_l[i].append(dib[i])
                dpe_l[i].append(dpe[i])
        return (
            torch.cat(mb_l, dim=0),
            [torch.cat(lst, dim=0) for lst in dib_l],
            [torch.cat(lst, dim=0) for lst in dpe_l],
            [torch.cat(lst, dim=0) for lst in msm_l],
            torch.cat(fg_l, dim=0),
            torch.cat(qe_l, dim=0),
            torch.cat(qf_l, dim=0),
            torch.cat(p0_l, dim=0),
        )

    def _run_pixel_decoder(self, feats: List[torch.Tensor]):
        feats = list(feats)
        feats[0] = self.dqcm(feats) + feats[0]
        return self.pixel_decoder(feats)

    def _compute_spatial_base_slice(
        self,
        feats: List[torch.Tensor],
        query_embed: torch.Tensor,
        geo_raw: torch.Tensor,
        d_sig: torch.Tensor,
        d_rel: torch.Tensor,
        smooth_alpha: Optional[torch.Tensor],
    ):
        batch_size = geo_raw.shape[0]
        if query_embed.ndim == 2:
            query_embed = query_embed.expand(batch_size, -1, -1)

        sem_feat, multi_scale_memorys = self._run_pixel_decoder(feats)
        sem_used, msm_used = apply_feature_smoothing(
            sem_feat,
            multi_scale_memorys,
            smooth_alpha if self.training else None,
            num_levels=self.num_transformer_feat_level,
        )

        raw_inputs = [self.decoder_input_projs[i](msm_used[i]) for i in range(self.num_transformer_feat_level)]
        pyramid_shapes = [m.shape[-2:] for m in msm_used]
        mask_base, decoder_inputs_base, geo_feat = self.geometric_tempering.inject(
            sem_used,
            raw_inputs,
            pyramid_shapes,
            geo_raw,
            d_sig,
            d_rel,
            always_compute_geo_feat=True,
        )

        decoder_pos = []
        for i in range(self.num_transformer_feat_level):
            mask = decoder_inputs_base[i].new_zeros((batch_size,) + pyramid_shapes[i], dtype=torch.bool)
            decoder_pos.append(self.decoder_positional_encoding(mask).flatten(2).permute(0, 2, 1))

        query_feat = (
            self.query_proj(query_embed)
            if self.replace_query_feat
            else self.query_feat.weight.unsqueeze(0).repeat((batch_size, 1, 1))
        )
        cls0, msk0, _ = self._forward_head(query_feat, mask_base, msm_used[0].shape[-2:])
        prob_init = semantic_probabilities(cls0, msk0)
        return (
            mask_base,
            decoder_inputs_base,
            decoder_pos,
            msm_used,
            geo_feat,
            query_embed,
            query_feat,
            prob_init,
        )

    def forward(self, x, batch_data_samples):
        feats, query_embed, geo_tuple = x
        geo_raw, d_sig, d_rel, smooth_alpha = geo_tuple[:4]

        total = len(batch_data_samples)
        use_utr = self.utr_enabled and (self.seq_len > 1) and (total % self.seq_len == 0)

        with torch.no_grad():
            mask_base, dib, dpe, msm_used, geo_feat, qe_exp, qf_base, prob_init = self._compute_spatial_base(
                feats, query_embed, geo_raw, d_sig, d_rel, smooth_alpha
            )

        if not use_utr:
            decoder_inputs = [
                dib[i].flatten(2).permute(0, 2, 1) + self.level_embed.weight[i].view(1, 1, -1)
                for i in range(self.num_transformer_feat_level)
            ]
            _, cls_pred_list, mask_pred_list = self._run_decoder_layers(
                qf_base, qe_exp, mask_base, decoder_inputs, dpe, msm_used
            )
            return cls_pred_list, mask_pred_list

        clip_len = self.seq_len
        batch_size = total // clip_len
        mem_state, meta_info = (
            (None, None)
            if self.training
            else self.temporal_recall.memory_bank.prepare_eval_state(
                batch_data_samples, batch_size, clip_len, mask_base.shape[-2:]
            )
        )
        cls_list, mask_list, _, _, _, new_mem = self.temporal_recall.forward_clip_step(
            mask_base,
            dib,
            dpe,
            msm_used,
            geo_feat,
            d_sig,
            d_rel,
            prob_init,
            qe_exp,
            qf_base,
            self.level_embed.weight,
            self._run_decoder_layers,
            self._forward_head,
            clip_len,
            batch_size,
            mem_state=mem_state,
            detach_mem=True,
            update_mem=(not self.training and meta_info is not None),
        )
        if not self.training:
            self.temporal_recall.memory_bank.commit_eval_state(new_mem, meta_info)
        return cls_list, mask_list

    def _compute_clean_teacher(
        self, feats_clean, query_embed_clean, geo_clean, ds_clean, dr_clean, chunk_size: int = 10
    ) -> torch.Tensor:
        total = geo_clean.shape[0]
        p_chunks = []
        with torch.no_grad():
            for s in range(0, total, chunk_size):
                e = min(total, s + chunk_size)
                f_c = [t[s:e] for t in feats_clean]
                qe_c = query_embed_clean if query_embed_clean.ndim == 2 else query_embed_clean[s:e]
                mb, dib, dpe, msm, _, qe_e, qf, _ = self._compute_spatial_base_slice(
                    f_c, qe_c, geo_clean[s:e], ds_clean[s:e], dr_clean[s:e], None
                )
                di = [
                    dib[i].flatten(2).permute(0, 2, 1) + self.level_embed.weight[i].view(1, 1, -1)
                    for i in range(self.num_transformer_feat_level)
                ]
                _, cls_l, msk_l = self._run_decoder_layers(qf, qe_e, mb, di, dpe, msm)
                p_chunks.append(semantic_probabilities(cls_l[-1], msk_l[-1]))
        return torch.cat(p_chunks, dim=0)

    def loss(self, x, batch_data_samples, train_cfg) -> dict:
        feats_deg, query_embed_deg, geo_tuple = x
        if len(geo_tuple) < 10 or geo_tuple[4] is None:
            return super().loss(x, batch_data_samples, train_cfg)

        (
            geo_deg,
            ds_deg,
            dr_deg,
            smooth_alpha,
            feats_clean,
            q_clean,
            deg_map_16,
            geo_clean,
            ds_clean,
            dr_clean,
        ) = geo_tuple

        total = len(batch_data_samples)
        num_clips = self.num_chain_clips
        clip_len = self.seq_len
        chain_len = num_clips * clip_len
        if total % chain_len != 0:
            raise ValueError(f"Expected batch size divisible by L={chain_len}, got {total}")
        batch_size = total // chain_len
        tb = clip_len * batch_size

        p_teach = self._compute_clean_teacher(feats_clean, q_clean, geo_clean, ds_clean, dr_clean)
        with torch.no_grad():
            mask_base, dib, dpe, msm_used, geo_feat, qe_exp, qf_base, prob_init = self._compute_spatial_base(
                feats_deg, query_embed_deg, geo_deg, ds_deg, dr_deg, smooth_alpha
            )
        del feats_clean, feats_deg

        sl0 = slice(0, tb)
        with torch.no_grad():
            cls_0, mask_0, _, _, _, mem_state = self.temporal_recall.forward_clip_step(
                mask_base[sl0],
                [t[sl0] for t in dib],
                [t[sl0] for t in dpe],
                [t[sl0] for t in msm_used],
                geo_feat[sl0],
                ds_deg[sl0],
                dr_deg[sl0],
                prob_init[sl0],
                qe_exp[sl0],
                qf_base[sl0],
                self.level_embed.weight,
                self._run_decoder_layers,
                self._forward_head,
                clip_len,
                batch_size,
                mem_state=None,
                detach_mem=True,
                update_mem=True,
                drop_intra_mask=None,
            )
            p_stud_0 = semantic_probabilities(cls_0[-1], mask_0[-1]).detach()

        cls_clips, mask_clips = [], []
        rel_logits_clips, rel_prob_clips, score_clips = [], [], []
        for s in range(1, num_clips):
            sl = slice(s * tb, (s + 1) * tb)
            drop_mask = self.temporal_recall.sample_intra_drop(batch_size, mem_state)
            cls_s, mask_s, rlog_s, rprob_s, score_s, mem_state = self.temporal_recall.forward_clip_step(
                mask_base[sl],
                [t[sl] for t in dib],
                [t[sl] for t in dpe],
                [t[sl] for t in msm_used],
                geo_feat[sl],
                ds_deg[sl],
                dr_deg[sl],
                prob_init[sl],
                qe_exp[sl],
                qf_base[sl],
                self.level_embed.weight,
                self._run_decoder_layers,
                self._forward_head,
                clip_len,
                batch_size,
                mem_state=mem_state,
                detach_mem=False,
                update_mem=(s < num_clips - 1),
                drop_intra_mask=drop_mask,
            )
            cls_clips.append(cls_s)
            mask_clips.append(mask_s)
            rel_logits_clips.append(rlog_s)
            rel_prob_clips.append(rprob_s)
            score_clips.append(score_s)

        n_layers = len(cls_clips[0])
        cls_123 = [torch.cat([clip[li] for clip in cls_clips], dim=0) for li in range(n_layers)]
        mask_123 = [torch.cat([clip[li] for clip in mask_clips], dim=0) for li in range(n_layers)]
        samples_123 = batch_data_samples[tb:]

        labeled_idx = [
            i
            for i, ds in enumerate(samples_123)
            if ("gt_sem_seg" in ds)
            and (ds.gt_sem_seg is not None)
            and bool((ds.gt_sem_seg.data != self.ignore_index).any())
        ]
        if labeled_idx:
            cls_lab = [c[labeled_idx] for c in cls_123]
            msk_lab = [m[labeled_idx] for m in mask_123]
            gt_inst, img_metas = self._seg_data_to_instance_data([samples_123[i] for i in labeled_idx])
            losses = self.loss_by_feat(cls_lab, msk_lab, gt_inst, img_metas)
        else:
            losses = {}

        h4, w4 = mask_base.shape[-2:]
        losses.update(
            self.temporal_recall.compute_chain_losses(
                p_stud_0,
                cls_clips,
                mask_clips,
                rel_logits_clips,
                rel_prob_clips,
                score_clips,
                p_teach,
                prob_init,
                deg_map_16,
                dr_clean,
                h4,
                w4,
                clip_len,
                batch_size,
            )
        )
        return losses

