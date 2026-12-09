import copy
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS

from .chain_utils import balance_by_interval, build_chain_starts, cap_clips_per_sequence
from .taxonomy import CLASSES_15, PALETTE_15


def _parse_frame_id(stem: str) -> Optional[int]:
    return int(stem) if stem.isdigit() else None


@DATASETS.register_module()
class KITTI360VideoDataset(BaseSegDataset):
    """15-class KITTI-360 video clip dataset with lazy path materialization."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        clip_len: int = 5,
        sem_dir: str = "15semantic",
        img_suffix: str = ".png",
        seg_map_suffix: str = ".png",
        drop_last_incomplete: bool = True,
        tail_align_last: bool = True,
        enforce_continuous: bool = True,
        interval_candidates_train: Tuple[int, ...] = (5, 10, 15, 20, 30, 40),
        interval_candidates_eval: Tuple[int, ...] = (1,),
        interval_balanced: bool = False,
        **kwargs,
    ):
        self.split = split
        self.clip_len = int(clip_len)
        self.frame_stride = self.clip_len
        self.sem_dir = sem_dir
        self.img_suffix = img_suffix.lower()
        self.seg_map_suffix = seg_map_suffix
        self.drop_last_incomplete = bool(drop_last_incomplete)
        self.tail_align_last = bool(tail_align_last)
        self.enforce_continuous = bool(enforce_continuous)
        self.interval_candidates_train = tuple(int(x) for x in interval_candidates_train)
        self.interval_candidates_eval = tuple(int(x) for x in interval_candidates_eval)
        self.interval_balanced = bool(interval_balanced)

        root = Path(data_root)
        cand_split = root / self.split
        if (cand_split / "data_2d_raw").exists() and (cand_split / "data_2d_semantics").exists():
            base = cand_split
        elif (root / "data_2d_raw").exists() and (root / "data_2d_semantics").exists():
            base = root
        else:
            raise FileNotFoundError(f"KITTI-360 video layout not found under {data_root} (split={split}).")

        self.base = base
        self.img_root = base / "data_2d_raw"
        self.sem_root = base / "data_2d_semantics"
        self._seq_keys: List[str] = []
        self._seq_img_dirs: List[Path] = []
        self._seq_seg_dirs: List[Path] = []
        self._seq_frame_ids: List[List[int]] = []
        self._seq_label_ids: List[set] = []
        self._seq_id_width: List[int] = []

        super().__init__(
            img_suffix=self.img_suffix,
            seg_map_suffix=self.seg_map_suffix,
            data_root=str(self.base),
            data_prefix=dict(img_path="data_2d_raw", seg_map_path="data_2d_semantics"),
            **kwargs,
        )

    def _scan_sequences(self) -> None:
        self._seq_keys.clear()
        self._seq_img_dirs.clear()
        self._seq_seg_dirs.clear()
        self._seq_frame_ids.clear()
        self._seq_label_ids.clear()
        self._seq_id_width.clear()

        for seq_dir in sorted((p for p in self.img_root.iterdir() if p.is_dir()), key=lambda x: x.name):
            seq_key = seq_dir.name
            img_dir = seq_dir / "image_00" / "data_rect"
            seg_dir = self.sem_root / seq_key / "image_00" / self.sem_dir
            if not img_dir.is_dir() or not seg_dir.is_dir():
                continue

            frame_ids: List[int] = []
            width = 0
            for fp in img_dir.glob(f"*{self.img_suffix}"):
                if fp.is_file() and (fid := _parse_frame_id(fp.stem)) is not None:
                    frame_ids.append(fid)
                    width = max(width, len(fp.stem))
            if not frame_ids:
                continue
            frame_ids.sort()

            label_ids = {
                fid
                for fp in seg_dir.glob(f"*{self.seg_map_suffix}")
                if fp.is_file() and (fid := _parse_frame_id(fp.stem)) is not None
            }
            self._seq_keys.append(seq_key)
            self._seq_img_dirs.append(img_dir)
            self._seq_seg_dirs.append(seg_dir)
            self._seq_frame_ids.append(frame_ids)
            self._seq_label_ids.append(label_ids)
            self._seq_id_width.append(max(width, 1))

    def load_data_list(self) -> List[Dict[str, Any]]:
        self._scan_sequences()
        is_train = self.split == "train"
        intervals = self.interval_candidates_train if is_train else self.interval_candidates_eval
        data_list: List[Dict[str, Any]] = []

        for vid, frame_ids in enumerate(self._seq_frame_ids):
            label_ids = self._seq_label_ids[vid]
            n = len(frame_ids)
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
                    if self.enforce_continuous and any(
                        frame_ids[s + i * interval] - frame_ids[s + (i - 1) * interval] != interval
                        for i in range(1, self.clip_len)
                    ):
                        continue
                    if not all(frame_ids[s + i * interval] in label_ids for i in range(self.clip_len)):
                        continue
                    data_list.append(dict(vid=vid, start=s, interval=interval))

        if is_train and self.interval_balanced:
            data_list = balance_by_interval(data_list)
        if not data_list:
            raise RuntimeError(f"No valid KITTI-360 clips found in {self.img_root}")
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
        img_dir, seg_dir = self._seq_img_dirs[vid], self._seq_seg_dirs[vid]
        frame_ids = self._seq_frame_ids[vid]
        fmt = f"{{:0{self._seq_id_width[vid]}d}}"

        ids = [frame_ids[s + i * interval] for i in range(self.clip_len)]
        img_paths = [str(img_dir / f"{fmt.format(fid)}{self.img_suffix}") for fid in ids]
        seg_paths = [str(seg_dir / f"{fmt.format(fid)}{self.seg_map_suffix}") for fid in ids]
        return dict(
            img_path=img_paths,
            seg_map_path=seg_paths,
            ref_img_paths=img_paths,
            ref_seg_paths=seg_paths,
            video_id=self._seq_keys[vid],
            frame_id=frame_ids[s],
            frame_interval=interval,
        )


@DATASETS.register_module()
class KITTI360ChainDataset(KITTI360VideoDataset):
    """Variable-stride S-clip chained KITTI-360 video dataset for Stage-2 UTR training."""

    def __init__(
        self,
        num_chain_clips: int = 4,
        train_step_max: int = 2,
        min_labeled_in_last: int = 3,
        min_labeled_total: int = 8,
        val_max_clips_per_seq: int = 260,
        interval_candidates_train: Sequence[int] = (1, 2, 5, 10, 20, 40, 80),
        interval_balanced: bool = True,
        **kwargs,
    ):
        self.num_chain_clips = int(num_chain_clips)
        self.train_step_max = int(train_step_max)
        self.min_labeled_in_last = int(min_labeled_in_last)
        self.min_labeled_total = int(min_labeled_total)
        self.val_max_clips_per_seq = int(val_max_clips_per_seq)
        super().__init__(
            interval_candidates_train=tuple(int(x) for x in interval_candidates_train),
            interval_balanced=interval_balanced,
            **kwargs,
        )

    def load_data_list(self) -> List[Dict[str, Any]]:
        if self.split != "train":
            return cap_clips_per_sequence(super().load_data_list(), self.val_max_clips_per_seq)

        self._scan_sequences()
        chain_len = self.num_chain_clips * self.clip_len
        data_list: List[Dict[str, Any]] = []

        for vid, frame_ids in enumerate(self._seq_frame_ids):
            label_ids = self._seq_label_ids[vid]
            n = len(frame_ids)
            for interval in self.interval_candidates_train:
                for s in build_chain_starts(n, chain_len, interval, self.train_step_max, self.tail_align_last):
                    if self.enforce_continuous and any(
                        frame_ids[s + k * interval] - frame_ids[s + (k - 1) * interval] != interval
                        for k in range(1, chain_len)
                    ):
                        continue
                    n_total = sum(frame_ids[s + k * interval] in label_ids for k in range(chain_len))
                    n_last = sum(
                        frame_ids[s + k * interval] in label_ids
                        for k in range(chain_len - self.clip_len, chain_len)
                    )
                    if n_last < self.min_labeled_in_last or n_total < self.min_labeled_total:
                        continue
                    data_list.append(dict(vid=vid, start=s, interval=interval))

        if self.interval_balanced:
            data_list = balance_by_interval(data_list)
        if not data_list:
            raise RuntimeError(f"No valid KITTI-360 chains found in {self.img_root}")
        return data_list

    def get_data_info(self, idx: int) -> Dict[str, Any]:
        if self.split != "train":
            return super().get_data_info(idx)

        info = self._read_indexed_entry(idx)
        vid, s, interval = int(info["vid"]), int(info["start"]), int(info["interval"])
        img_dir, seg_dir = self._seq_img_dirs[vid], self._seq_seg_dirs[vid]
        frame_ids, label_set = self._seq_frame_ids[vid], self._seq_label_ids[vid]
        fmt = f"{{:0{self._seq_id_width[vid]}d}}"

        chain_len = self.num_chain_clips * self.clip_len
        ids = [frame_ids[s + k * interval] for k in range(chain_len)]
        img_paths = [str(img_dir / f"{fmt.format(fid)}{self.img_suffix}") for fid in ids]
        seg_paths = [
            str(seg_dir / f"{fmt.format(fid)}{self.seg_map_suffix}") if fid in label_set else None
            for fid in ids
        ]
        return dict(
            img_path=img_paths,
            seg_map_path=seg_paths,
            ref_img_paths=img_paths,
            ref_seg_paths=seg_paths,
            video_id=self._seq_keys[vid],
            frame_id=frame_ids[s],
            frame_interval=interval,
        )
