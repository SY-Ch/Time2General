from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from mmcv.transforms import to_tensor
from mmcv.transforms.base import BaseTransform
from mmengine.structures import PixelData
from mmseg.registry import TRANSFORMS
from mmseg.structures import SegDataSample


@TRANSFORMS.register_module()
class PackVideoSegInputs(BaseTransform):
    """Pack a video clip into per-frame CHW tensors and aligned ``SegDataSample`` instances."""

    def __init__(
        self,
        meta_keys: Sequence[str] = (
            "img_path",
            "seg_map_path",
            "ori_shape",
            "img_shape",
            "pad_shape",
            "scale_factor",
            "flip",
            "flip_direction",
            "reduce_zero_label",
        ),
    ):
        self.meta_keys = tuple(meta_keys)

    @staticmethod
    def _to_chw_tensor(img: np.ndarray) -> torch.Tensor:
        if img.ndim < 3:
            img = np.expand_dims(img, -1)
        arr = img.transpose(2, 0, 1)
        if not img.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return to_tensor(arr).contiguous()

    @staticmethod
    def _seg_to_tensor(seg: np.ndarray) -> torch.Tensor:
        if seg.ndim == 2:
            return to_tensor(seg[None, ...].astype(np.int64))
        return to_tensor(seg.astype(np.int64))

    @staticmethod
    def _fetch_meta(results: Dict[str, Any], key: str, idx: int):
        for cand in (f"{key}s", key):
            vals = results.get(cand)
            if isinstance(vals, (list, tuple)) and len(vals) > idx:
                return vals[idx]
        return results.get(key, None)

    def transform(self, results: dict) -> dict:
        packed: Dict[str, Any] = {}
        if "imgs" in results:
            imgs: List[np.ndarray] = results["imgs"]
            packed["inputs"] = [self._to_chw_tensor(im) for im in imgs]

            segs = results.get("gt_segs", None)
            seg_paths = results.get("ref_seg_paths", None)
            num_frames = len(imgs)
            if segs is not None and len(segs) != num_frames:
                raise ValueError(f"gt_segs length ({len(segs)}) must match clip length ({num_frames}).")

            samples: List[SegDataSample] = []
            for t in range(num_frames):
                sample = SegDataSample()
                seg_t = segs[t] if segs is not None else None
                if seg_t is not None:
                    sample.gt_sem_seg = PixelData(data=self._seg_to_tensor(seg_t))

                meta = {}
                if "ref_img_paths" in results:
                    meta["img_path"] = results["ref_img_paths"][t]
                if isinstance(seg_paths, (list, tuple)) and len(seg_paths) == num_frames and seg_paths[t] is not None:
                    meta["seg_map_path"] = seg_paths[t]
                for key in self.meta_keys:
                    val = self._fetch_meta(results, key, t)
                    if val is not None:
                        meta[key] = val
                sample.set_metainfo(meta)
                samples.append(sample)

            packed["data_samples"] = samples
            return packed

        if "img" in results:
            packed["inputs"] = self._to_chw_tensor(results["img"])
        sample = SegDataSample()
        if "gt_seg_map" in results:
            sample.gt_sem_seg = PixelData(data=self._seg_to_tensor(results["gt_seg_map"]))
        sample.set_metainfo({k: results[k] for k in self.meta_keys if k in results})
        packed["data_samples"] = sample
        return packed
