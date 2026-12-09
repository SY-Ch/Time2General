from mmseg.datasets.basesegdataset import BaseSegDataset
from mmseg.registry import DATASETS

from .taxonomy import CLASSES_15, PALETTE_15


@DATASETS.register_module()
class KITTI360ImageDataset(BaseSegDataset):
    """Single-frame 15-class KITTI-360 dataset for Stage-1 spatial training."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(self, img_suffix: str = ".png", seg_map_suffix: str = ".png", **kwargs) -> None:
        super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix, **kwargs)


@DATASETS.register_module()
class CamVidImageDataset(BaseSegDataset):
    """Single-frame 15-class CamVid dataset for Stage-1 spatial training."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(self, img_suffix: str = ".png", seg_map_suffix: str = "_L.png", **kwargs) -> None:
        super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix, **kwargs)


@DATASETS.register_module()
class ApolloScapeImageDataset(BaseSegDataset):
    """Single-frame 15-class ApolloScape dataset for Stage-1 spatial training."""

    METAINFO = dict(classes=CLASSES_15, palette=PALETTE_15)

    def __init__(self, img_suffix: str = ".jpg", seg_map_suffix: str = "_bin.png", **kwargs) -> None:
        super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix, **kwargs)
