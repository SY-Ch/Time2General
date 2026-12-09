from numbers import Number
from typing import Any, Dict, List, Optional, Sequence

import torch
from mmengine.model import BaseDataPreprocessor
from mmseg.registry import MODELS
from mmseg.utils import stack_batch


@MODELS.register_module()
class VideoSegDataPreprocessor(BaseDataPreprocessor):
    """Preprocess single frames or multi-frame video clips into batched tensors."""

    def __init__(
        self,
        mean: Optional[Sequence[Number]] = None,
        std: Optional[Sequence[Number]] = None,
        size: Optional[tuple] = None,
        size_divisor: Optional[int] = None,
        pad_val: Number = 0,
        seg_pad_val: Number = 255,
        bgr_to_rgb: bool = False,
        rgb_to_bgr: bool = False,
        batch_augments: Optional[List[dict]] = None,
        test_cfg: Optional[dict] = None,
        flatten_frames: bool = True,
    ):
        super().__init__()
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        self.seg_pad_val = seg_pad_val
        self.flatten_frames = flatten_frames

        if bgr_to_rgb and rgb_to_bgr:
            raise ValueError("bgr_to_rgb and rgb_to_bgr cannot both be True.")
        self.channel_conversion = rgb_to_bgr or bgr_to_rgb

        if mean is not None:
            if std is None:
                raise ValueError("Both mean and std must be specified for normalization.")
            self._enable_normalize = True
            self.register_buffer("mean", torch.tensor(mean).view(-1, 1, 1), False)
            self.register_buffer("std", torch.tensor(std).view(-1, 1, 1), False)
        else:
            self._enable_normalize = False

        self.batch_augments = batch_augments
        self.test_cfg = test_cfg

    @staticmethod
    def _ensure_chw(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.shape[-1] in (1, 3):
            return x.permute(2, 0, 1).contiguous()
        return x

    def _normalize_frame(self, frame: torch.Tensor) -> torch.Tensor:
        frame = self._ensure_chw(frame)
        if self.channel_conversion and frame.dim() == 3 and frame.size(0) == 3:
            frame = frame[[2, 1, 0], ...]
        frame = frame.float()
        if self._enable_normalize:
            frame = (frame - self.mean) / self.std
        return frame

    def _to_clip_list(self, inputs: Any) -> List[List[torch.Tensor]]:
        clips: List[List[torch.Tensor]] = []
        for clip in inputs:
            if torch.is_tensor(clip) and clip.dim() == 4:
                if clip.shape[-1] in (1, 3):
                    clip = clip.permute(0, 3, 1, 2).contiguous()
                frames = [clip[t] for t in range(clip.shape[0])]
            elif isinstance(clip, (list, tuple)):
                frames = [f if torch.is_tensor(f) else torch.as_tensor(f) for f in clip]
            elif torch.is_tensor(clip) and clip.dim() == 3:
                frames = [clip]
            else:
                raise TypeError(f"Unsupported clip input type: {type(clip)}")
            clips.append([self._normalize_frame(f) for f in frames])
        return clips

    @staticmethod
    def _flatten_samples(data_samples, clip_lens: List[int]):
        if data_samples is None:
            return None
        flat = []
        for idx, ds in enumerate(data_samples):
            target_len = clip_lens[idx]
            if isinstance(ds, (list, tuple)):
                m = min(len(ds), target_len)
                flat.extend(ds[:m])
                if m < target_len:
                    flat.extend([ds[-1]] * (target_len - m))
            else:
                flat.extend([ds] * target_len)
        return flat

    def forward(self, data: dict, training: bool = False) -> Dict[str, Any]:
        data = self.cast_data(data)
        inputs = data["inputs"]
        data_samples = data.get("data_samples", None)

        clips = self._to_clip_list(inputs)
        clip_lens = [len(frames) for frames in clips]
        num_clips = len(clips)

        flat_inputs: List[torch.Tensor] = [f for frames in clips for f in frames]
        flat_samples = self._flatten_samples(data_samples, clip_lens)

        if training:
            batch_inputs, padded_samples = stack_batch(
                inputs=flat_inputs,
                data_samples=flat_samples,
                size=self.size,
                size_divisor=self.size_divisor,
                pad_val=self.pad_val,
                seg_pad_val=self.seg_pad_val,
            )
            if self.batch_augments is not None:
                batch_inputs, padded_samples = self.batch_augments(batch_inputs, padded_samples)
        elif self.test_cfg:
            batch_inputs, padded_samples = stack_batch(
                inputs=flat_inputs,
                data_samples=flat_samples,
                size=self.test_cfg.get("size", None),
                size_divisor=self.test_cfg.get("size_divisor", None),
                pad_val=self.pad_val,
                seg_pad_val=self.seg_pad_val,
            )
        else:
            batch_inputs = torch.stack(flat_inputs, dim=0)
            padded_samples = flat_samples

        if self.flatten_frames:
            return dict(inputs=batch_inputs, data_samples=padded_samples)

        clip_len = clip_lens[0]
        channels, height, width = batch_inputs.shape[1:]
        out_inputs = batch_inputs.view(num_clips, clip_len, channels, height, width)
        out_samples = (
            data_samples
            if (data_samples is not None and isinstance(data_samples[0], (list, tuple)))
            else padded_samples
        )
        return dict(inputs=out_inputs, data_samples=out_samples)
