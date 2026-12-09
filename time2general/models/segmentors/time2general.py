from mmseg.models.segmentors import EncoderDecoder
from mmseg.registry import MODELS


@MODELS.register_module()
class Time2GeneralSegmentor(EncoderDecoder):
    """Domain-generalized video semantic segmentor supporting two-stage spatial/temporal execution."""

    def reset_memory(self) -> None:
        if hasattr(self.decode_head, "reset_memory"):
            self.decode_head.reset_memory()
