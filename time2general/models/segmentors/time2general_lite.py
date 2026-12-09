from mmseg.registry import MODELS
from torch import Tensor

from .time2general import Time2GeneralSegmentor


@MODELS.register_module()
class Time2GeneralLiteSegmentor(Time2GeneralSegmentor):
    """Zero-retraining accelerated segmentor with tiered BF16/FP32 execution and O(1) memory."""

    def ensure_lite_precision(self) -> None:
        if hasattr(self.backbone, "ensure_lite_precision"):
            self.backbone.ensure_lite_precision()
        if hasattr(self.decode_head, "ensure_lite_precision"):
            self.decode_head.ensure_lite_precision()

    def extract_feat(self, inputs: Tensor):
        self.ensure_lite_precision()
        return super().extract_feat(inputs)
