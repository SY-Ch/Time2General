import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mmcv
import mmengine
import numpy as np
from mmcv.transforms import BaseTransform
from mmcv.transforms.utils import cache_randomness
from mmseg.datasets.transforms.transforms import PhotoMetricDistortion, RandomCrop, RandomFlip
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class SeqResize(BaseTransform):
    """Apply consistent spatial resize across all frames and available labels of a clip."""

    def __init__(self, resize_type: str = "Resize", keep_ratio: bool = False, **resize_kwargs) -> None:
        super().__init__()
        self.keep_ratio = bool(keep_ratio)
        self.resize_cfg = dict(type=resize_type, **resize_kwargs)
        self.resize_cfg.setdefault("keep_ratio", self.keep_ratio)
        self.resize = TRANSFORMS.build(self.resize_cfg)

    def transform(self, results: dict) -> dict:
        if "imgs" not in results:
            out = self.resize(results)
            out.setdefault("keep_ratio", self.keep_ratio)
            return out

        imgs: List[np.ndarray] = results["imgs"]
        segs: Optional[List[Optional[np.ndarray]]] = results.get("gt_segs", None)
        if isinstance(segs, list) and len(segs) == 0:
            segs = None

        out_imgs: List[np.ndarray] = []
        out_segs: Optional[List[Optional[np.ndarray]]] = [] if segs is not None else None
        img_shapes, scale_factors, keep_ratios = [], [], []

        for t, img in enumerate(imgs):
            fr: Dict[str, Any] = {"img": img}
            has_seg = segs is not None and segs[t] is not None and isinstance(segs[t], np.ndarray) and segs[t].size > 0
            if has_seg:
                fr["gt_seg_map"] = segs[t]
                fr["seg_fields"] = ["gt_seg_map"]

            fr = self.resize(fr)
            resized = fr["img"]
            out_imgs.append(resized)
            img_shapes.append(fr.get("img_shape", resized.shape[:2]))
            scale_factors.append(fr.get("scale_factor", 1.0))
            keep_ratios.append(fr.get("keep_ratio", self.keep_ratio))
            if out_segs is not None:
                out_segs.append(fr["gt_seg_map"] if (has_seg and "gt_seg_map" in fr) else None)

        results["imgs"] = out_imgs
        results["img"] = out_imgs[0]
        results["img_shapes"] = img_shapes
        results["img_shape"] = img_shapes[0]
        results["scale_factors"] = scale_factors
        results["scale_factor"] = scale_factors[0]
        results["keep_ratios"] = keep_ratios
        results["keep_ratio"] = keep_ratios[0]

        if out_segs is not None:
            results["gt_segs"] = out_segs
            first_valid = next((s for s in out_segs if s is not None), None)
            if first_valid is not None:
                results["gt_seg_map"] = first_valid
        if hasattr(self.resize, "scale"):
            results["scale"] = self.resize.scale
        return results


@TRANSFORMS.register_module()
class SeqRandomChoiceResize(BaseTransform):
    """Sample a single random target scale and resize every frame of a clip consistently."""

    def __init__(self, scales: Sequence[Union[int, Tuple]], resize_type: str = "Resize", **resize_kwargs) -> None:
        super().__init__()
        self.scales = list(scales) if isinstance(scales, (list, tuple)) else [scales]
        if not mmengine.is_seq_of(self.scales, (tuple, int)):
            raise TypeError(f"scales must be a sequence of int or tuple, got {self.scales}")
        self.resize_cfg = dict(type=resize_type, **resize_kwargs)

    @cache_randomness
    def _random_select(self) -> Tuple[Union[int, Tuple], int]:
        scale_idx = int(np.random.randint(len(self.scales)))
        return self.scales[scale_idx], scale_idx

    def transform(self, results: dict) -> dict:
        target_scale, scale_idx = self._random_select()
        cfg = self.resize_cfg.copy()
        cfg["scale"] = target_scale
        resize = TRANSFORMS.build(cfg)

        if "imgs" not in results:
            results = resize(results)
            results["scale_idx"] = scale_idx
            results["scale"] = target_scale
            return results

        imgs: List[np.ndarray] = results["imgs"]
        segs: Optional[List[Optional[np.ndarray]]] = results.get("gt_segs", None)
        base_seg_fields = results.get("seg_fields", ["gt_seg_map"])

        out_imgs, out_segs = [], []
        img_shapes, pad_shapes, scale_factors, keep_ratios = [], [], [], []
        for t, img in enumerate(imgs):
            fr: Dict[str, Any] = {"img": img}
            if segs is not None and segs[t] is not None:
                fr["gt_seg_map"] = segs[t]
                fr["seg_fields"] = base_seg_fields
            fr = resize(fr)
            out_imgs.append(fr["img"])
            img_shapes.append(fr.get("img_shape", fr["img"].shape[:2]))
            pad_shapes.append(fr.get("pad_shape", fr["img"].shape[:2]))
            scale_factors.append(fr.get("scale_factor", 1.0))
            keep_ratios.append(fr.get("keep_ratio", self.resize_cfg.get("keep_ratio", False)))
            if segs is not None:
                out_segs.append(fr.get("gt_seg_map", None))

        results["imgs"], results["img"] = out_imgs, out_imgs[0]
        results["img_shapes"], results["img_shape"] = img_shapes, img_shapes[0]
        results["pad_shapes"], results["pad_shape"] = pad_shapes, pad_shapes[0]
        results["scale_factors"], results["scale_factor"] = scale_factors, scale_factors[0]
        results["keep_ratios"], results["keep_ratio"] = keep_ratios, keep_ratios[0]
        if segs is not None:
            results["gt_segs"] = out_segs
            first_valid = next((g for g in out_segs if g is not None), None)
            if first_valid is not None:
                results["gt_seg_map"] = first_valid
        results["scale_idx"] = scale_idx
        results["scale"] = target_scale
        return results


@TRANSFORMS.register_module()
class SeqRandomCrop(RandomCrop):
    """Sample a shared crop window across all frames in a clip."""

    def _get_crop_bbox(self, img: np.ndarray) -> Tuple[int, int, int, int]:
        h, w = img.shape[:2]
        crop_h, crop_w = min(self.crop_size[0], h), min(self.crop_size[1], w)
        margin_h, margin_w = max(h - crop_h, 0), max(w - crop_w, 0)
        off_h = int(np.random.randint(0, margin_h + 1)) if margin_h > 0 else 0
        off_w = int(np.random.randint(0, margin_w + 1)) if margin_w > 0 else 0
        return off_h, off_h + crop_h, off_w, off_w + crop_w

    def _sample_crop_bbox(self, img: np.ndarray, seg: Optional[np.ndarray] = None) -> Tuple[int, int, int, int]:
        if self.cat_max_ratio >= 1.0 or seg is None:
            return self._get_crop_bbox(img)
        bbox = self._get_crop_bbox(img)
        for _ in range(getattr(self, "num_retry", 10)):
            y1, y2, x1, x2 = self._get_crop_bbox(img)
            bbox = (y1, y2, x1, x2)
            labels, cnt = np.unique(seg[y1:y2, x1:x2], return_counts=True)
            cnt = cnt[labels != self.ignore_index]
            if len(cnt) > 1 and (np.max(cnt) / np.sum(cnt)) < self.cat_max_ratio:
                return bbox
        return bbox

    @staticmethod
    def _pad_img(img: np.ndarray, crop_size: Tuple[int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        pad_h, pad_w = max(crop_size[0] - h, 0), max(crop_size[1] - w, 0)
        if pad_h == 0 and pad_w == 0:
            return img
        shape = (h + pad_h, w + pad_w) if img.ndim == 2 else (h + pad_h, w + pad_w, img.shape[2])
        out = np.zeros(shape, dtype=img.dtype)
        out[:h, :w] = img
        return out

    def _pad_seg(self, seg: np.ndarray, crop_size: Tuple[int, int]) -> np.ndarray:
        h, w = seg.shape[:2]
        pad_h, pad_w = max(crop_size[0] - h, 0), max(crop_size[1] - w, 0)
        if pad_h == 0 and pad_w == 0:
            return seg
        out = np.full((h + pad_h, w + pad_w), fill_value=self.ignore_index, dtype=seg.dtype)
        out[:h, :w] = seg
        return out

    def transform(self, results: dict) -> dict:
        if "imgs" not in results:
            return super().transform(results)

        crop_hw = (int(self.crop_size[0]), int(self.crop_size[1]))
        imgs = [self._pad_img(im, crop_hw) for im in results["imgs"]]
        gt_segs = results.get("gt_segs", None)
        if gt_segs is not None:
            gt_segs = [None if s is None else self._pad_seg(s, crop_hw) for s in gt_segs]

        first_seg = next((g for g in (gt_segs or []) if g is not None), None)
        y1, y2, x1, x2 = self._sample_crop_bbox(imgs[0], first_seg)

        out_imgs = [im[y1:y2, x1:x2] if im.ndim == 2 else im[y1:y2, x1:x2, ...] for im in imgs]
        results["imgs"], results["img"] = out_imgs, out_imgs[0]
        results["img_shapes"] = [im.shape[:2] for im in out_imgs]
        results["img_shape"] = results["img_shapes"][0]

        if gt_segs is not None:
            out_gts = [None if s is None else s[y1:y2, x1:x2] for s in gt_segs]
            results["gt_segs"] = out_gts
            first_valid = next((g for g in out_gts if g is not None), None)
            if first_valid is not None:
                results["gt_seg_map"] = first_valid
        return results


@TRANSFORMS.register_module()
class SeqRandomFlip(RandomFlip):
    """Apply identical horizontal/vertical flip across all frames of a clip."""

    def _flip(self, results: dict) -> None:
        direction = results["flip_direction"]
        if "imgs" not in results:
            super()._flip(results)
            return

        imgs = [mmcv.imflip(im, direction=direction) for im in results["imgs"]]
        results["imgs"], results["img"] = imgs, imgs[0]
        results["img_shape"] = imgs[0].shape[:2]

        if results.get("gt_segs") is not None:
            segs = [
                None if s is None else self._flip_seg_map(s, direction=direction).copy()
                for s in results["gt_segs"]
            ]
            results["gt_segs"] = segs
            first_valid = next((g for g in segs if g is not None), None)
            if first_valid is not None:
                results["gt_seg_map"] = first_valid
            if self.swap_seg_labels is not None:
                results["swap_seg_labels"] = self.swap_seg_labels


@TRANSFORMS.register_module()
class SeqPhotoMetricDistortion(PhotoMetricDistortion):
    """Photometric distortion shared across clip frames (with optional per-frame flicker)."""

    def __init__(self, per_frame_prob: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.per_frame_prob = float(per_frame_prob)

    def _sample_params(self) -> dict:
        return dict(
            mode=random.randrange(2),
            beta=random.uniform(-self.brightness_delta, self.brightness_delta) if random.randrange(2) else None,
            alpha_first=random.uniform(self.contrast_lower, self.contrast_upper) if random.randrange(2) else None,
            alpha_last=random.uniform(self.contrast_lower, self.contrast_upper) if random.randrange(2) else None,
            alpha_sat=random.uniform(self.saturation_lower, self.saturation_upper) if random.randrange(2) else None,
            delta_h=random.randint(-self.hue_delta, self.hue_delta) if random.randrange(2) else None,
        )

    def _distort(self, im: np.ndarray, p: dict) -> np.ndarray:
        if p["beta"] is not None:
            im = self.convert(im, beta=p["beta"])
        if p["mode"] == 1 and p["alpha_first"] is not None:
            im = self.convert(im, alpha=p["alpha_first"])
        if p["alpha_sat"] is not None:
            hsv = mmcv.bgr2hsv(im)
            hsv[:, :, 1] = self.convert(hsv[:, :, 1], alpha=p["alpha_sat"])
            im = mmcv.hsv2bgr(hsv)
        if p["delta_h"] is not None:
            hsv = mmcv.bgr2hsv(im)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + p["delta_h"]) % 180
            im = mmcv.hsv2bgr(hsv)
        if p["mode"] == 0 and p["alpha_last"] is not None:
            im = self.convert(im, alpha=p["alpha_last"])
        return im

    def transform(self, results: dict) -> dict:
        if "imgs" not in results:
            return super().transform(results)
        shared = self._sample_params()
        out_imgs = [
            self._distort(img, self._sample_params() if random.random() < self.per_frame_prob else shared)
            for img in results["imgs"]
        ]
        results["imgs"], results["img"] = out_imgs, out_imgs[0]
        return results
