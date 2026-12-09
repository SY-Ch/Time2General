import functools
import os.path as osp
import re
from collections import OrderedDict, defaultdict
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from mmengine.logging import MMLogger, print_log
from mmseg.evaluation.metrics.iou_metric import IoUMetric
from mmseg.registry import METRICS
from PIL import Image
from prettytable import PrettyTable

from ..datasets.taxonomy import CITYSCAPES_TARGET_KEYS, EVAL_EXCLUDED_CLASSES

_CITYS_ALIAS = {
    "origin_cityscapes_sequence": "citys_origin",
    "fog": "citys_fog",
    "frost": "citys_frost",
    "snow": "citys_snow",
    "spatter": "citys_spatter",
}


@functools.lru_cache(maxsize=256)
def _load_cached_small_gray(static_from_clean: bool, img_path: str, h_small: int, w_small: int) -> np.ndarray:
    if static_from_clean and "leftImg8bit_sequence_Corruptions/" in img_path:
        clean_path = re.sub(
            r"leftImg8bit_sequence_Corruptions/[^/]+/", "origin_leftImg8bit_sequence/", img_path
        )
        if osp.exists(clean_path):
            img_path = clean_path
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((w_small, h_small), Image.BILINEAR)
        return np.asarray(gray, dtype=np.uint8).copy()


@METRICS.register_module()
class VideoConsistencyMetric(IoUMetric):
    """Multi-target video semantic segmentation metric reporting per-domain mIoU and mVC_n."""

    def __init__(
        self,
        dataset_keys: Optional[Sequence[str]] = None,
        mean_used_keys: Optional[Sequence[str]] = None,
        spatial_stride: int = 4,
        mvc_windows: Union[int, Sequence[int]] = (8, 16),
        gray_sim_thresh: float = 20.0,
        source: Optional[str] = None,
        exclude_class_ids: Optional[Dict[str, Sequence[int]]] = None,
        static_mask_from_clean: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.static_mask_from_clean = bool(static_mask_from_clean)
        self.dataset_keys = list(dataset_keys or [])
        raw_mean_keys = list(mean_used_keys) if mean_used_keys else list(self.dataset_keys)
        self.mean_used_keys = raw_mean_keys + [_CITYS_ALIAS[k] for k in raw_mean_keys if k in _CITYS_ALIAS]

        self.spatial_stride = max(1, int(spatial_stride))
        self.gray_sim_thresh = float(gray_sim_thresh)
        if source is not None:
            if source not in EVAL_EXCLUDED_CLASSES:
                raise KeyError(f"Unknown source '{source}'; expected one of {sorted(EVAL_EXCLUDED_CLASSES)}")
            exclude_class_ids = EVAL_EXCLUDED_CLASSES[source]
        self.source = source
        self.exclude_class_ids = {
            k: sorted({int(c) for c in v}) for k, v in (exclude_class_ids or {}).items()
        }

        if isinstance(mvc_windows, int):
            self.mvc_n_list = [max(1, int(mvc_windows))]
        else:
            self.mvc_n_list = sorted({max(1, int(x)) for x in mvc_windows})

        self.citys_keys = set(CITYSCAPES_TARGET_KEYS)
        self.seq_cache: Dict[str, dict] = {}
        self.last_seq_key: Dict[str, str] = {}
        self.mvc_sum = defaultdict(lambda: defaultdict(float))
        self.mvc_cnt = defaultdict(lambda: defaultdict(int))
        self.vc_stats = defaultdict(
            lambda: defaultdict(lambda: dict(windows=0, windows_used=0, static_frac_sum=0.0, static_frac_cnt=0))
        )
        self.frame_stats = defaultdict(lambda: dict(seen=0, with_gt=0))

    def _infer_dataset_key(self, sample: dict) -> str:
        candidates = [str(sample.get("img_path", "")), str(sample.get("seg_map_path", ""))]
        merged = " ".join(candidates)

        if "origin_leftImg8bit_sequence" in merged and (
            "origin_cityscapes_sequence" in self.dataset_keys or "citys_origin" in self.dataset_keys
        ):
            return "citys_origin"

        if "leftImg8bit_sequence_Corruptions" in merged:
            for sub_str, ds_key in _CITYS_ALIAS.items():
                if sub_str == "origin_cityscapes_sequence":
                    continue
                if (sub_str in self.dataset_keys or ds_key in self.dataset_keys) and sub_str in merged:
                    return ds_key

        for path_str in candidates:
            for key in self.dataset_keys:
                if key and key in path_str:
                    return key
        return "unknown"

    @staticmethod
    def _pred_constant(pred_win: List[np.ndarray]) -> np.ndarray:
        pred0 = pred_win[0]
        equal = np.ones(pred0.shape, dtype=bool)
        for pred in pred_win[1:]:
            equal &= pred == pred0
        return equal

    def _compute_vc_dense(self, preds: List[np.ndarray], gts: List[np.ndarray], n: int) -> Optional[float]:
        num_frames = len(preds)
        if num_frames < n:
            return None
        vals = []
        for start in range(0, num_frames - n + 1):
            pred_win = preds[start : start + n]
            gt_win = gts[start : start + n]
            gt0 = gt_win[0]
            gt_common = gt0 != self.ignore_index
            for gt in gt_win[1:]:
                gt_common = gt_common & (gt != self.ignore_index) & (gt == gt0)
            denom = int(gt_common.sum())
            if denom == 0:
                continue
            pred_equal = self._pred_constant(pred_win)
            num = int((gt_common & pred_equal & (pred_win[0] == gt0)).sum())
            vals.append(num / denom)
        return float(np.mean(vals)) if vals else None

    def _compute_vc_sparse_valid_windows(
        self, preds: List[np.ndarray], gts: List[Optional[np.ndarray]], n: int
    ) -> Optional[float]:
        num_frames = len(preds)
        if num_frames < n:
            return None
        vals = []
        for start in range(0, num_frames - n + 1):
            gt_win = gts[start : start + n]
            if any(x is None for x in gt_win):
                continue
            vc = self._compute_vc_dense(preds[start : start + n], [x for x in gt_win if x is not None], n=n)
            if vc is not None:
                vals.append(vc)
        return float(np.mean(vals)) if vals else None

    def _compute_vc_sparse_multi_ref(
        self,
        preds: List[np.ndarray],
        imgs: List[np.ndarray],
        gts: List[Optional[np.ndarray]],
        n: int,
        stats: Optional[dict] = None,
    ) -> Optional[float]:
        num_frames = len(preds)
        if num_frames < n or len(imgs) != num_frames or len(gts) != num_frames:
            return None
        ref_idx = [i for i, g in enumerate(gts) if g is not None]
        if not ref_idx:
            return None

        thresh = self.gray_sim_thresh
        imgs16 = [im.astype(np.int16) for im in imgs]
        vals = []
        for start in range(0, num_frames - n + 1):
            if stats is not None:
                stats["windows"] += 1
            refs = [r for r in ref_idx if start <= r < start + n]
            if not refs:
                continue

            pred_win = preds[start : start + n]
            pred_equal = self._pred_constant(pred_win)
            pred0 = pred_win[0]
            win_vals = []
            for r in refs:
                ref_img, ref_gt = imgs16[r], gts[r]
                static_all = np.ones(ref_img.shape, dtype=bool)
                for t in range(start, start + n):
                    if t != r:
                        static_all &= np.abs(imgs16[t] - ref_img) <= thresh

                ref_valid = ref_gt != self.ignore_index
                m_common = static_all & ref_valid
                denom = int(m_common.sum())
                if stats is not None:
                    nvalid = int(ref_valid.sum())
                    if nvalid > 0:
                        stats["static_frac_sum"] += denom / nvalid
                        stats["static_frac_cnt"] += 1
                if denom == 0:
                    continue
                win_vals.append(int((m_common & pred_equal & (pred0 == ref_gt)).sum()) / denom)

            if win_vals:
                vals.append(float(np.mean(win_vals)))
                if stats is not None:
                    stats["windows_used"] += 1
        return float(np.mean(vals)) if vals else None

    def _flush_seq(self, seq_key: str) -> None:
        cache = self.seq_cache.pop(seq_key, None)
        if cache is None or not cache.get("preds"):
            return

        dataset_key = cache["dataset_key"]
        preds: List[np.ndarray] = cache["preds"]
        gts: List[Optional[np.ndarray]] = cache["gts"]
        imgs: List[np.ndarray] = cache["imgs"]

        dense_gt = (len(gts) == len(preds)) and all(x is not None for x in gts)
        has_imgs = len(imgs) == len(preds)
        any_gt = any(x is not None for x in gts)

        for n in self.mvc_n_list:
            if dense_gt:
                vc_val = self._compute_vc_dense(preds, [x for x in gts if x is not None], n=n)
            elif has_imgs and any_gt:
                vc_val = self._compute_vc_sparse_multi_ref(
                    preds, imgs, gts, n=n, stats=self.vc_stats[dataset_key][n]
                )
            else:
                vc_val = self._compute_vc_sparse_valid_windows(preds, gts, n=n)

            if vc_val is not None and not np.isnan(vc_val):
                self.mvc_sum[dataset_key][n] += float(vc_val)
                self.mvc_cnt[dataset_key][n] += 1

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        num_classes = len(self.dataset_meta["classes"])
        s = self.spatial_stride

        for data_sample in data_samples:
            pred_label = data_sample["pred_sem_seg"]["data"].squeeze()
            img_p = str(data_sample.get("img_path", ""))
            has_gt = (
                ("gt_sem_seg" in data_sample)
                and (data_sample["gt_sem_seg"] is not None)
                and ("data" in data_sample["gt_sem_seg"])
                and (data_sample["gt_sem_seg"]["data"] is not None)
            )

            dataset_key = self._infer_dataset_key(data_sample)
            seq_key = f"{dataset_key}::{osp.dirname(img_p)}"
            last_seq = self.last_seq_key.get(dataset_key)
            if last_seq is not None and last_seq != seq_key:
                self._flush_seq(last_seq)
            self.last_seq_key[dataset_key] = seq_key

            with torch.no_grad():
                pred_small = pred_label[::s, ::s].to(device="cpu", dtype=torch.uint8).numpy()
                label_small = None
                gt_dev = None
                if has_gt:
                    gt_src = data_sample["gt_sem_seg"]["data"].squeeze()
                    gt_dev = gt_src.to(device=pred_label.device, dtype=pred_label.dtype, non_blocking=True)
                    excluded = self.exclude_class_ids.get(dataset_key)
                    if excluded:
                        gt_dev = gt_dev.clone()
                        for c in excluded:
                            gt_dev[gt_dev == c] = self.ignore_index
                    label_small = gt_dev[::s, ::s].to(device="cpu", dtype=torch.uint8).numpy()

            cache = self.seq_cache.setdefault(
                seq_key, {"dataset_key": dataset_key, "preds": [], "gts": [], "imgs": []}
            )
            cache["preds"].append(pred_small)
            cache["gts"].append(label_small if has_gt else None)
            if dataset_key in self.citys_keys:
                h_s, w_s = pred_small.shape
                cache["imgs"].append(_load_cached_small_gray(self.static_mask_from_clean, img_p, h_s, w_s))

            self.frame_stats[dataset_key]["seen"] += 1
            if (not self.format_only) and has_gt:
                self.frame_stats[dataset_key]["with_gt"] += 1
                area_i, area_u, area_p, area_l = self.intersect_and_union(
                    pred_label, gt_dev, num_classes, self.ignore_index
                )
                self.results.append([dataset_key, area_i, area_u, area_p, area_l])

    def _compute_domain_iou(self, domain_results: list, dataset_key: str) -> Dict[str, float]:
        logger = MMLogger.get_current_instance()
        cols = tuple(zip(*domain_results))
        ret_metrics = self.total_area_to_metrics(
            sum(cols[0]), sum(cols[1]), sum(cols[2]), sum(cols[3]),
            self.metrics, self.nan_to_num, self.beta,
        )
        class_names = self.dataset_meta["classes"]
        acc_per_class = ret_metrics.get("Acc")
        valid_mask = ~np.isnan(acc_per_class) if isinstance(acc_per_class, np.ndarray) else None

        summary = OrderedDict()
        for metric_name, metric_val in ret_metrics.items():
            if metric_name == "aAcc":
                scalar = float(metric_val) if np.isscalar(metric_val) else float(np.nanmean(metric_val))
                summary[metric_name] = float(np.round(scalar * 100, 2))
            else:
                arr = np.asarray(metric_val)
                if valid_mask is not None and arr.shape == valid_mask.shape:
                    arr = arr[valid_mask]
                summary[metric_name] = float(np.round(np.nanmean(arr) * 100, 2))

        metrics = {("aAcc" if k == "aAcc" else f"m{k}"): v for k, v in summary.items()}
        ret_metrics.pop("aAcc", None)
        table = PrettyTable()
        table.add_column("Class", class_names)
        for k, v in ret_metrics.items():
            table.add_column(k, np.round(v * 100, 2))
        if valid_mask is not None:
            table.add_column("Used", ["yes" if flag else "no" for flag in valid_mask])
        print_log(f"[{dataset_key}] per-class results:\n" + table.get_string(), logger=logger)
        return metrics

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger = MMLogger.get_current_instance()
        for seq_key in list(self.seq_cache.keys()):
            self._flush_seq(seq_key)
        self.seq_cache.clear()
        self.last_seq_key.clear()

        domain_results = defaultdict(list)
        for entry in self.results:
            domain_results[entry[0]].append(entry[1:])

        metrics: Dict[str, float] = {}
        type_to_vals = defaultdict(list)
        all_keys = sorted(set(domain_results.keys()) | set(self.mvc_cnt.keys()) | set(self.frame_stats.keys()))

        for key in all_keys:
            if key in domain_results:
                dom_metrics = self._compute_domain_iou(domain_results[key], dataset_key=key)
                for m_name, m_val in dom_metrics.items():
                    metrics[f"{key}_{m_name}"] = m_val
                    if key in self.mean_used_keys:
                        type_to_vals[m_name].append(m_val)

            for n in self.mvc_n_list:
                cnt = self.mvc_cnt[key][n]
                mvc_pct = float(np.round((self.mvc_sum[key][n] / cnt) * 100.0, 2)) if cnt > 0 else float("nan")
                metrics[f"{key}_mVC{n}"] = mvc_pct
                if key in self.mean_used_keys and not np.isnan(mvc_pct):
                    type_to_vals[f"mVC{n}"].append(mvc_pct)
                print_log(f"[{key}] mVC{n}: {mvc_pct:.2f} (sequences={cnt})", logger=logger)

        for m_name, vals in type_to_vals.items():
            metrics[f"mean_{m_name}"] = float(sum(vals) / max(len(vals), 1))

        self.mvc_sum.clear()
        self.mvc_cnt.clear()
        self.vc_stats.clear()
        self.frame_stats.clear()
        return metrics
