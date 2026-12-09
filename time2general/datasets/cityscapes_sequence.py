import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS

from .taxonomy import CLASSES_15, PALETTE_15

_CS_PAT = re.compile(r"_([0-9]{6})_([0-9]{6})_leftimg8bit$", re.IGNORECASE)
_ORIGIN_DIR = "origin_leftImg8bit_sequence"
_CORR_DIR = "leftImg8bit_sequence_Corruptions"


def _cityscapes_sort_key(path: Path) -> Tuple[int, int, str]:
    stem = path.stem
    match = _CS_PAT.search(stem)
    if match:
        return (int(match.group(1)), int(match.group(2)), stem.lower())
    parts = re.split(r"(\d+)", stem)
    return (0, 0, str(tuple(int(x) if x.isdigit() else x.lower() for x in parts)))


def _build_clip_starts(num_frames: int, clip_len: int, stride: int, tail_align: bool = True) -> List[int]:
    if num_frames < clip_len:
        return []
    starts = [i for i in range(0, num_frames, stride) if i + clip_len <= num_frames]
    if tail_align:
        last_start = num_frames - clip_len
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
    return starts


@DATASETS.register_module()
class CityscapesSeqVideoDataset(BaseSegDataset):
    """15-class Cityscapes sequence dataset preserving per-frame sparse ground truth."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(
        self,
        data_root: str,
        img_dir_in_root: str,
        label_suffix: str = "label14TrainIds",
        clip_len: int = 5,
        img_suffix: str = ".png",
        seg_map_suffix: str = ".png",
        drop_last_incomplete: bool = True,
        tail_align_last: bool = True,
        require_any_label: bool = False,
        **kwargs,
    ):
        self.clip_len = int(clip_len)
        self.frame_stride = self.clip_len
        self.img_suffix = img_suffix.lower()
        self.seg_map_suffix = seg_map_suffix
        self.drop_last_incomplete = bool(drop_last_incomplete)
        self.tail_align_last = bool(tail_align_last)
        self.require_any_label = bool(require_any_label)

        root = Path(data_root)
        self.img_dir_full = root / img_dir_in_root
        self.gt_dir_full = root / "gtFine"
        self.label_suffix = label_suffix

        if not self.img_dir_full.exists():
            raise FileNotFoundError(f"Cityscapes sequence image root not found: {self.img_dir_full}")
        if not self.gt_dir_full.exists():
            raise FileNotFoundError(f"Cityscapes sequence gtFine root not found: {self.gt_dir_full}")

        super().__init__(
            img_suffix=self.img_suffix,
            seg_map_suffix=self.seg_map_suffix,
            data_root=data_root,
            data_prefix=dict(img_path=img_dir_in_root, seg_map_path="gtFine"),
            **kwargs,
        )

    def _img_to_label(self, img_path: Path) -> Optional[Path]:
        rel = img_path.relative_to(self.img_dir_full)
        city, seq, fname = rel.parts[0], rel.parts[1], rel.name
        if not fname.lower().endswith("_leftimg8bit.png"):
            return None
        stem = fname[: -len("_leftImg8bit.png")]
        cand = self.gt_dir_full / city / seq / f"{stem}_gtFine_{self.label_suffix}.png"
        return cand if cand.exists() else None

    def load_data_list(self) -> List[Dict]:
        groups: Dict[str, List[Path]] = {}
        for fp in self.img_dir_full.rglob("*"):
            if fp.is_file() and fp.suffix.lower() == self.img_suffix:
                city = fp.relative_to(self.img_dir_full).parts[0]
                groups.setdefault(city, []).append(fp)

        data_list: List[Dict] = []
        for city in sorted(groups):
            frames = sorted(groups[city], key=_cityscapes_sort_key)
            for s in _build_clip_starts(len(frames), self.clip_len, self.frame_stride, self.tail_align_last):
                win = frames[s : s + self.clip_len]
                img_paths = [str(p) for p in win]
                seg_paths = [str(lp) if (lp := self._img_to_label(p)) is not None else None for p in win]
                num_labeled = sum(p is not None for p in seg_paths)
                if self.require_any_label and num_labeled == 0:
                    continue
                data_list.append(
                    dict(
                        img_path=img_paths,
                        seg_map_path=seg_paths,
                        ref_img_paths=img_paths,
                        ref_seg_paths=seg_paths,
                        video_id=city,
                        frame_id=s,
                        num_labeled=num_labeled,
                    )
                )
        if not data_list:
            raise RuntimeError(f"No valid Cityscapes clips found in {self.img_dir_full}")
        return data_list


@DATASETS.register_module()
class CityscapesSeqOriginDataset(CityscapesSeqVideoDataset):
    def __init__(self, **kwargs):
        super().__init__(img_dir_in_root=_ORIGIN_DIR, label_suffix="label14TrainIds", **kwargs)


@DATASETS.register_module()
class CityscapesSeqFogDataset(CityscapesSeqVideoDataset):
    def __init__(self, **kwargs):
        super().__init__(img_dir_in_root=f"{_CORR_DIR}/fog", label_suffix="label14TrainIds", **kwargs)


@DATASETS.register_module()
class CityscapesSeqFrostDataset(CityscapesSeqVideoDataset):
    def __init__(self, **kwargs):
        super().__init__(img_dir_in_root=f"{_CORR_DIR}/frost", label_suffix="label14TrainIds", **kwargs)


@DATASETS.register_module()
class CityscapesSeqSnowDataset(CityscapesSeqVideoDataset):
    def __init__(self, **kwargs):
        super().__init__(img_dir_in_root=f"{_CORR_DIR}/snow", label_suffix="label14TrainIds", **kwargs)


@DATASETS.register_module()
class CityscapesSeqSpatterDataset(CityscapesSeqVideoDataset):
    def __init__(self, **kwargs):
        super().__init__(img_dir_in_root=f"{_CORR_DIR}/spatter", label_suffix="label14TrainIds", **kwargs)
