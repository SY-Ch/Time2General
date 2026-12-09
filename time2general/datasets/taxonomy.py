from typing import Dict, List, Tuple

CLASSES_15: Tuple[str, ...] = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "sky",
    "person",
    "rider",
    "car",
    "Truck_Bus",
    "motorcycle",
)

PALETTE_15: List[List[int]] = [
    [128, 64, 128],
    [244, 35, 232],
    [70, 70, 70],
    [102, 102, 156],
    [190, 153, 153],
    [153, 153, 153],
    [250, 170, 30],
    [220, 220, 0],
    [107, 142, 35],
    [70, 130, 180],
    [220, 20, 60],
    [255, 0, 0],
    [0, 0, 142],
    [0, 60, 100],
    [0, 0, 230],
]

CITYSCAPES_TARGET_KEYS: Tuple[str, ...] = (
    "citys_origin",
    "citys_fog",
    "citys_frost",
    "citys_snow",
    "citys_spatter",
)

EVAL_EXCLUDED_CLASSES: Dict[str, Dict[str, List[int]]] = {
    "kitti360": {
        "CamVid": [6, 11],
        "ApolloScape": [6, 11, 14],
        "uavid_val": [6, 11],
        **{k: [6, 11] for k in CITYSCAPES_TARGET_KEYS},
    },
    "apolloscape": {
        k: [9, 11, 14]
        for k in ("CamVid", "kitti360_sequence", "uavid_val", *CITYSCAPES_TARGET_KEYS)
    },
    "camvid": {
        "ApolloScape": [9, 11, 14],
        **{k: [14] for k in ("kitti360_sequence", "uavid_val", *CITYSCAPES_TARGET_KEYS)},
    },
}
