from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS

from .taxonomy import CLASSES_15, PALETTE_15


def _uavid_frame_index(stem: str) -> int:
    return int(stem) if stem.isdigit() else -1


@DATASETS.register_module()
class UAVidVideoDataset(BaseSegDataset):
    """15-class UAVid aerial video clip dataset."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(
        self,
        data_root: str,
        img_dir: str = "Images",
        ann_dir: str = "Labels_classes15",
        clip_len: int = 5,
        img_suffix: str = ".png",
        seg_map_suffix: str = ".png",
        tail_align_last: bool = True,
        drop_last_incomplete: bool = True,
        **kwargs,
    ):
        self.img_dir_name = img_dir
        self.ann_dir_name = ann_dir
        self.clip_len = int(clip_len)
        self.frame_stride = self.clip_len
        self.img_suffix = img_suffix.lower()
        self.seg_map_suffix = seg_map_suffix
        self.tail_align_last = bool(tail_align_last)
        self.drop_last_incomplete = bool(drop_last_incomplete)
        self.data_root_path = Path(data_root)

        super().__init__(
            img_suffix=self.img_suffix,
            seg_map_suffix=self.seg_map_suffix,
            data_root=data_root,
            data_prefix=dict(img_path=img_dir, seg_map_path=ann_dir),
            **kwargs,
        )

    def _find_label(self, img_path: Path, seq: str) -> Optional[Path]:
        cand = self.data_root_path / seq / self.ann_dir_name / f"{img_path.stem}{self.seg_map_suffix}"
        return cand if cand.exists() else None

    def load_data_list(self) -> List[Dict[str, Any]]:
        groups: Dict[str, List[Path]] = defaultdict(list)
        for seq_dir in sorted(self.data_root_path.iterdir()):
            img_dir = seq_dir / self.img_dir_name
            if not img_dir.is_dir():
                continue
            for fp in sorted(img_dir.glob(f"*{self.img_suffix}")):
                if fp.is_file():
                    groups[seq_dir.name].append(fp)

        data_list: List[Dict[str, Any]] = []
        for seq in sorted(groups):
            frames = sorted(groups[seq], key=lambda x: (_uavid_frame_index(x.stem), x.stem))
            n = len(frames)
            if n < self.clip_len:
                if self.drop_last_incomplete:
                    continue
                starts = [0]
            else:
                starts = list(range(0, n - self.clip_len + 1, self.frame_stride))
                if self.tail_align_last:
                    last_start = n - self.clip_len
                    if not starts or starts[-1] != last_start:
                        starts.append(last_start)

            for s in starts:
                win = frames[s : s + self.clip_len]
                if len(win) < self.clip_len:
                    continue
                seg_objs = [self._find_label(p, seq) for p in win]
                if any(sp is None for sp in seg_objs):
                    continue
                img_paths = [str(p) for p in win]
                seg_paths = [str(sp) for sp in seg_objs]
                data_list.append(
                    dict(
                        img_path=img_paths,
                        seg_map_path=seg_paths,
                        ref_img_paths=img_paths,
                        ref_seg_paths=seg_paths,
                        video_id=seq,
                        frame_id=s,
                    )
                )
        return data_list
