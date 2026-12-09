from typing import List, Optional

import mmcv
import mmengine.fileio as fileio
import numpy as np
from mmcv.transforms import BaseTransform
from mmcv.transforms import LoadAnnotations as MMCVLoadAnnotations
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class SeqLoadImageFromFile(BaseTransform):
    """Load a clip of RGB images into ``results['imgs']``."""

    def __init__(
        self,
        to_float32: bool = False,
        color_type: str = "color",
        imdecode_backend: str = "cv2",
        ignore_empty: bool = False,
        *,
        backend_args: Optional[dict] = None,
    ) -> None:
        self.ignore_empty = bool(ignore_empty)
        self.to_float32 = bool(to_float32)
        self.color_type = color_type
        self.imdecode_backend = imdecode_backend
        self.backend_args = backend_args.copy() if backend_args is not None else None

    def _read_one(self, filename: str) -> np.ndarray:
        img_bytes = fileio.get(filename, backend_args=self.backend_args)
        img = mmcv.imfrombytes(img_bytes, flag=self.color_type, backend=self.imdecode_backend)
        if img is None:
            raise RuntimeError(f"Failed to decode image: {filename}")
        if self.to_float32:
            img = img.astype(np.float32)
        return img

    def transform(self, results: dict) -> Optional[dict]:
        if "ref_img_paths" in results:
            filenames: List[str] = results["ref_img_paths"]
            if not isinstance(filenames, (list, tuple)) or len(filenames) == 0:
                if self.ignore_empty:
                    return None
                raise ValueError("'ref_img_paths' must be a non-empty sequence.")
        elif "img_path" in results:
            filenames = [results["img_path"]]
        else:
            if self.ignore_empty:
                return None
            raise KeyError("Expected 'ref_img_paths' or 'img_path' in results.")

        imgs, shapes = [], []
        for fn in filenames:
            im = self._read_one(fn)
            imgs.append(im)
            shapes.append(im.shape[:2])

        results["imgs"] = imgs
        results["img"] = imgs[0]
        results["img_shapes"] = shapes
        results["ori_shapes"] = shapes
        results["img_shape"] = shapes[0]
        results["ori_shape"] = shapes[0]
        if "ref_img_paths" not in results and "img_path" in results:
            results["ref_img_paths"] = [results["img_path"]]
        return results


@TRANSFORMS.register_module()
class SeqLoadAnnotations(MMCVLoadAnnotations):
    """Load per-frame semantic annotations aligned with ``ref_img_paths`` (``None`` for unlabeled frames)."""

    def __init__(
        self,
        reduce_zero_label: Optional[bool] = None,
        backend_args: Optional[dict] = None,
        imdecode_backend: str = "pillow",
    ) -> None:
        super().__init__(
            with_bbox=False,
            with_label=False,
            with_seg=True,
            with_keypoints=False,
            imdecode_backend=imdecode_backend,
            backend_args=backend_args,
        )
        self.reduce_zero_label = reduce_zero_label
        self.imdecode_backend = imdecode_backend

    def _load_one_seg(self, seg_path: str, results: dict) -> np.ndarray:
        img_bytes = fileio.get(seg_path, backend_args=self.backend_args)
        gt = mmcv.imfrombytes(img_bytes, flag="unchanged", backend=self.imdecode_backend).squeeze().astype(np.uint8)

        rzl = results.get("reduce_zero_label", None) if self.reduce_zero_label is None else self.reduce_zero_label
        if rzl:
            gt[gt == 0] = 255
            gt = gt - 1
            gt[gt == 254] = 255

        label_map = results.get("label_map", None)
        if label_map is not None:
            gt_copy = gt.copy()
            for old_id, new_id in label_map.items():
                gt[gt_copy == old_id] = new_id
        return gt

    def transform(self, results: dict) -> Optional[dict]:
        results.setdefault("seg_fields", [])
        if "ref_seg_paths" in results and isinstance(results["ref_seg_paths"], (list, tuple)):
            seg_paths: List[Optional[str]] = results["ref_seg_paths"]
            if len(seg_paths) == 0:
                return None
            if "ref_img_paths" in results and len(seg_paths) != len(results["ref_img_paths"]):
                raise ValueError("ref_seg_paths must have the same length as ref_img_paths.")

            gt_list = [
                self._load_one_seg(p, results) if (p is not None and str(p).strip()) else None
                for p in seg_paths
            ]
            results["gt_segs"] = gt_list
            if "gt_segs" not in results["seg_fields"]:
                results["seg_fields"].append("gt_segs")

            first_valid = next((g for g in gt_list if g is not None), None)
            if first_valid is not None:
                results["gt_seg_map"] = first_valid
                if "gt_seg_map" not in results["seg_fields"]:
                    results["seg_fields"].append("gt_seg_map")
            return results

        if "seg_map_path" not in results:
            return None
        results["gt_seg_map"] = self._load_one_seg(results["seg_map_path"], results)
        if "gt_seg_map" not in results["seg_fields"]:
            results["seg_fields"].append("gt_seg_map")
        return results
