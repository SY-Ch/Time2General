import copy
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS

from .chain_utils import balance_by_interval, build_chain_starts
from .taxonomy import CLASSES_15, PALETTE_15

_FRAME_IDX_PAT = re.compile(r"(?:_f)?(\d{3,})$")


def _camvid_frame_index(stem: str) -> int:
    match = _FRAME_IDX_PAT.search(stem)
    if not match:
        stem = re.sub(r"\D+$", "", stem)
        match = _FRAME_IDX_PAT.search(stem)
    return int(match.group(1)) if match else -1


@DATASETS.register_module()
class CamVidVideoDataset(BaseSegDataset):
    """15-class CamVid video clip dataset."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        img_dir: str = "images",
        ann_dir: str = "15labels",
        clip_len: int = 5,
        img_suffix: str = ".png",
        seg_map_suffix: str = ".png",
        label_suffix: str = "_L.png",
        tail_align_last: bool = True,
        drop_last_incomplete: bool = True,
        **kwargs,
    ):
        self.split = split
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.clip_len = int(clip_len)
        self.frame_stride = self.clip_len
        self.img_suffix = img_suffix.lower()
        self.seg_map_suffix = seg_map_suffix
        self.label_suffix = label_suffix
        self.tail_align_last = bool(tail_align_last)
        self.drop_last_incomplete = bool(drop_last_incomplete)

        base = Path(data_root) / split
        self.img_dir_full = base / self.img_dir
        candidates = [base / self.ann_dir, base / "ALLlabels", base / "labels"]
        for cand in candidates:
            if cand.exists():
                self.ann_dir_full = cand
                break
        else:
            raise FileNotFoundError(f"No CamVid annotation directory under {base} (tried {candidates}).")

        super().__init__(
            img_suffix=self.img_suffix,
            seg_map_suffix=self.seg_map_suffix,
            data_root=data_root,
            data_prefix=dict(img_path=img_dir, seg_map_path=ann_dir),
            **kwargs,
        )

    def _find_label(self, img_path: Path) -> Optional[Path]:
        rel = img_path.relative_to(self.img_dir_full)
        seq, stem = rel.parts[0], rel.stem
        for suffix in (self.label_suffix, self.seg_map_suffix):
            cand = self.ann_dir_full / seq / f"{stem}{suffix}"
            if cand.exists():
                return cand
        base = Path(self.data_root) / self.split
        for alt in ("ALLlabels", "labels"):
            for suffix in (self.label_suffix, self.seg_map_suffix):
                cand = base / alt / seq / f"{stem}{suffix}"
                if cand.exists():
                    return cand
        return None

    def load_data_list(self) -> List[Dict[str, Any]]:
        groups: Dict[str, List[Path]] = defaultdict(list)
        for fp in self.img_dir_full.rglob(f"*{self.img_suffix}"):
            if fp.is_file():
                rel = fp.relative_to(self.img_dir_full)
                groups[rel.parts[0]].append(fp)

        data_list: List[Dict[str, Any]] = []
        for seq in sorted(groups):
            frames = sorted(groups[seq], key=lambda x: (_camvid_frame_index(x.stem), x.stem))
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
                seg_objs = [self._find_label(p) for p in win]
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


@DATASETS.register_module()
class CamVidChainDataset(CamVidVideoDataset):
    """Variable-stride S-clip chained CamVid dataset for Stage-2 UTR training."""

    def __init__(
        self,
        num_chain_clips: int = 4,
        train_step_max: int = 1,
        min_labeled_in_last: int = 3,
        min_labeled_total: int = 8,
        interval_candidates_train: Sequence[int] = (1, 2, 3, 4),
        interval_balanced: bool = True,
        **kwargs,
    ):
        self.num_chain_clips = int(num_chain_clips)
        self.train_step_max = int(train_step_max)
        self.min_labeled_in_last = int(min_labeled_in_last)
        self.min_labeled_total = int(min_labeled_total)
        self.interval_candidates_train = tuple(int(x) for x in interval_candidates_train)
        self.interval_balanced = bool(interval_balanced)
        self._seq_keys: List[str] = []
        self._seq_img_paths: List[List[str]] = []
        self._seq_seg_paths: List[List[Optional[str]]] = []
        super().__init__(**kwargs)

    def load_data_list(self) -> List[Dict[str, Any]]:
        if self.split != "train":
            return super().load_data_list()

        self._seq_keys.clear()
        self._seq_img_paths.clear()
        self._seq_seg_paths.clear()

        groups: Dict[str, List[Path]] = defaultdict(list)
        for fp in self.img_dir_full.rglob(f"*{self.img_suffix}"):
            if fp.is_file():
                groups[fp.relative_to(self.img_dir_full).parts[0]].append(fp)

        chain_len = self.num_chain_clips * self.clip_len
        data_list: List[Dict[str, Any]] = []
        for seq in sorted(groups):
            frames = sorted(groups[seq], key=lambda x: (_camvid_frame_index(x.stem), x.stem))
            img_paths = [str(p) for p in frames]
            seg_paths = [str(sp) if (sp := self._find_label(p)) is not None else None for p in frames]

            vid = len(self._seq_keys)
            self._seq_keys.append(seq)
            self._seq_img_paths.append(img_paths)
            self._seq_seg_paths.append(seg_paths)

            n = len(frames)
            for interval in self.interval_candidates_train:
                for s in build_chain_starts(n, chain_len, interval, self.train_step_max, self.tail_align_last):
                    idx_pos = [s + k * interval for k in range(chain_len)]
                    n_total = sum(seg_paths[j] is not None for j in idx_pos)
                    n_last = sum(seg_paths[j] is not None for j in idx_pos[chain_len - self.clip_len :])
                    if n_last < self.min_labeled_in_last or n_total < self.min_labeled_total:
                        continue
                    data_list.append(dict(vid=vid, start=s, interval=interval))

        if self.interval_balanced:
            data_list = balance_by_interval(data_list)
        if not data_list:
            raise RuntimeError(f"No valid CamVid chains found in {self.img_dir_full}")
        return data_list

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        if self.split != "train":
            return super().get_data_info(idx)

        if self.serialize_data:
            start_addr = 0 if idx == 0 else self.data_address[idx - 1].item()
            end_addr = self.data_address[idx].item()
            info = pickle.loads(memoryview(self.data_bytes[start_addr:end_addr]))
        else:
            info = copy.deepcopy(self.data_list[idx])

        vid, s, interval = int(info["vid"]), int(info["start"]), int(info["interval"])
        chain_len = self.num_chain_clips * self.clip_len
        idx_pos = [s + k * interval for k in range(chain_len)]
        img_paths = [self._seq_img_paths[vid][j] for j in idx_pos]
        seg_paths = [self._seq_seg_paths[vid][j] for j in idx_pos]
        return dict(
            img_path=img_paths,
            seg_map_path=seg_paths,
            ref_img_paths=img_paths,
            ref_seg_paths=seg_paths,
            video_id=self._seq_keys[vid],
            frame_id=s,
            frame_interval=interval,
        )
