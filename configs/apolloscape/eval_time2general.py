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
    backbone=dict(
        type="DualFoundationBackbone",
        stage="temporal",
        seq_len=5,
        num_chain_clips=4,
        backbone_chunk=10,
        init_cfg=None,
    ),
    decode_head=dict(
        type="Time2GeneralHead",
        geo_enabled=True,
        seq_len=5,
        num_chain_clips=4,
        utr_enabled=True,
        recall_mode="protected",
        utr_heads=8,
        num_anchors=2,
        tau_write=0.62,
        intra_drop_prob=0.0,
        sky_class_idx=-1,
    ),
    test_cfg=dict(_delete_=True, mode="whole"),
)

val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")
