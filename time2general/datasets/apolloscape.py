import copy
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS

from .chain_utils import balance_by_interval, build_chain_starts, cap_clips_per_sequence
from .taxonomy import CLASSES_15, PALETTE_15

_TS_PAT = re.compile(r"(\d{6})_(\d{6,})")


def _apollo_sort_key(stem: str) -> Tuple[int, int, str]:
    match = _TS_PAT.search(stem)
    if match:
        return (int(match.group(1)), int(match.group(2)), stem)
    parts = re.split(r"(\d+)", stem)
    return (0, 0, str(tuple(int(x) if x.isdigit() else x.lower() for x in parts)))


@DATASETS.register_module()
class ApolloScapeVideoDataset(BaseSegDataset):
    """15-class ApolloScape video clip dataset with lazy path materialization."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        img_dir: str = "ColorImage",
        ann_dir: str = "15Label",
        clip_len: int = 5,
        img_suffix: str = ".jpg",
        seg_map_suffix: str = ".png",
        label_suffix: str = "_bin.png",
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

        root = Path(data_root)
        cand_split = root / split
        if (cand_split / self.img_dir).exists() and (cand_split / self.ann_dir).exists():
            base = cand_split
        elif (root / self.img_dir).exists() and (root / self.ann_dir).exists():
            base = root
        else:
            raise FileNotFoundError(f"ApolloScape layout not found under {data_root} (split={split}).")

        self.base = base
        self.img_dir_full = base / self.img_dir
        self.ann_dir_full = base / self.ann_dir
        self._records: List[str] = []
        self._rec_stems: List[List[str]] = []
        self._rec_has_label: List[List[bool]] = []

        super().__init__(
            img_suffix=self.img_suffix,
            seg_map_suffix=self.seg_map_suffix,
            data_root=str(self.base),
            data_prefix=dict(img_path=self.img_dir, seg_map_path=self.ann_dir),
            **kwargs,
        )

    def _scan_records(self) -> None:
        self._records.clear()
        self._rec_stems.clear()
        self._rec_has_label.clear()

        for rec_dir in sorted((p for p in self.img_dir_full.iterdir() if p.is_dir()), key=lambda x: x.name):
            rec = rec_dir.name
            ann_rec_dir = self.ann_dir_full / rec
            if not ann_rec_dir.is_dir():
                continue
            stems = [fp.stem for fp in rec_dir.glob(f"*{self.img_suffix}") if fp.is_file()]
            if not stems:
                continue
            stems.sort(key=_apollo_sort_key)
            has_label = [(ann_rec_dir / f"{st}{self.label_suffix}").is_file() for st in stems]
            self._records.append(rec)
            self._rec_stems.append(stems)
            self._rec_has_label.append(has_label)

    def load_data_list(self) -> List[Dict[str, Any]]:
        self._scan_records()
        is_train = self.split == "train"
        intervals = (1, 2) if is_train else (1,)
        data_list: List[Dict[str, Any]] = []

        for vid, stems in enumerate(self._rec_stems):
            has_label = self._rec_has_label[vid]
            n = len(stems)
            for interval in intervals:
                need = (self.clip_len - 1) * interval + 1
                if n < need:
                    continue
                last_start = n - need
                step = (1 if interval == 1 else interval) if is_train else self.frame_stride
                starts = list(range(0, last_start + 1, step))
                if self.tail_align_last and (not starts or starts[-1] != last_start):
                    starts.append(last_start)

                for s in starts:
                    idx_pos = [s + i * interval for i in range(self.clip_len)]
                    if idx_pos[-1] < n and all(has_label[j] for j in idx_pos):
                        data_list.append(dict(vid=vid, start=s, interval=interval))

        if not data_list:
            raise RuntimeError(f"No valid ApolloScape clips found in {self.img_dir_full}")
        return data_list

    def _read_indexed_entry(self, idx: int) -> Dict[str, Any]:
        if self.serialize_data:
            start_addr = 0 if idx == 0 else self.data_address[idx - 1].item()
            end_addr = self.data_address[idx].item()
            return pickle.loads(memoryview(self.data_bytes[start_addr:end_addr]))
        return copy.deepcopy(self.data_list[idx])

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        info = self._read_indexed_entry(idx)
        vid, s, interval = int(info["vid"]), int(info["start"]), int(info["interval"])
        rec, stems = self._records[vid], self._rec_stems[vid]
        sel_stems = [stems[s + i * interval] for i in range(self.clip_len)]
        img_paths = [str(self.img_dir_full / rec / f"{st}{self.img_suffix}") for st in sel_stems]
        seg_paths = [str(self.ann_dir_full / rec / f"{st}{self.label_suffix}") for st in sel_stems]
        info.update(
            dict(
                img_path=img_paths,
                seg_map_path=seg_paths,
                ref_img_paths=img_paths,
                ref_seg_paths=seg_paths,
                video_id=rec,
                frame_id=s,
                frame_interval=interval,
            )
        )
        return info


@DATASETS.register_module()
class ApolloScapeChainDataset(ApolloScapeVideoDataset):
    """Variable-stride S-clip chained ApolloScape dataset for Stage-2 UTR training."""

    def __init__(
        self,
        num_chain_clips: int = 4,
        train_step_max: int = 2,
        min_labeled_in_last: int = 3,
        min_labeled_total: int = 8,
        val_max_clips_per_seq: int = 65,
        interval_candidates_train: Sequence[int] = (1, 2, 4),
        interval_balanced: bool = True,
        **kwargs,
    ):
        self.num_chain_clips = int(num_chain_clips)
        self.train_step_max = int(train_step_max)
        self.min_labeled_in_last = int(min_labeled_in_last)
        self.min_labeled_total = int(min_labeled_total)
        self.val_max_clips_per_seq = int(val_max_clips_per_seq)
        self.interval_candidates_train = tuple(int(x) for x in interval_candidates_train)
        self.interval_balanced = bool(interval_balanced)
        super().__init__(**kwargs)

    def load_data_list(self) -> List[Dict[str, Any]]:
        if self.split != "train":
            return cap_clips_per_sequence(super().load_data_list(), self.val_max_clips_per_seq)

        self._scan_records()
        chain_len = self.num_chain_clips * self.clip_len
        data_list: List[Dict[str, Any]] = []

        for vid, stems in enumerate(self._rec_stems):
            has_label = self._rec_has_label[vid]
            n = len(stems)
            for interval in self.interval_candidates_train:
                for s in build_chain_starts(n, chain_len, interval, self.train_step_max, self.tail_align_last):
                    idx_pos = [s + k * interval for k in range(chain_len)]
                    n_total = sum(has_label[j] for j in idx_pos)
                    n_last = sum(has_label[j] for j in idx_pos[chain_len - self.clip_len :])
                    if n_last < self.min_labeled_in_last or n_total < self.min_labeled_total:
                        continue
                    data_list.append(dict(vid=vid, start=s, interval=interval))

        if self.interval_balanced:
            data_list = balance_by_interval(data_list)
        if not data_list:
            raise RuntimeError(f"No valid ApolloScape chains found in {self.img_dir_full}")
        return data_list

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        if self.split != "train":
            return super().get_data_info(idx)

        info = self._read_indexed_entry(idx)
        vid, s, interval = int(info["vid"]), int(info["start"]), int(info["interval"])
        rec, stems, has_label = self._records[vid], self._rec_stems[vid], self._rec_has_label[vid]
        chain_len = self.num_chain_clips * self.clip_len
        idx_pos = [s + k * interval for k in range(chain_len)]

        img_paths = [str(self.img_dir_full / rec / f"{stems[j]}{self.img_suffix}") for j in idx_pos]
        seg_paths = [
            str(self.ann_dir_full / rec / f"{stems[j]}{self.label_suffix}") if has_label[j] else None
            for j in idx_pos
        ]
        return dict(
            img_path=img_paths,
            seg_map_path=seg_paths,
            ref_img_paths=img_paths,
            ref_seg_paths=seg_paths,
            video_id=rec,
            frame_id=s,
            frame_interval=interval,
        )
