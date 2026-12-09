_base_ = [
    "../_base_/datasets/eval_apolloscape_8targets.py",
    "../_base_/models/time2general_dinov2_dav2_mask2former.py",
    "../_base_/default_runtime.py",
]

model = dict(
    data_preprocessor=dict(
        _delete_=True,
        type="VideoSegDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=255,
        size_divisor=16,
    ),
    backbone=dict(stage="spatial", init_cfg=None),
    decode_head=dict(type="Time2GeneralSpatialHead", geo_enabled=True),
    test_cfg=dict(_delete_=True, mode="whole"),
)

val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")
