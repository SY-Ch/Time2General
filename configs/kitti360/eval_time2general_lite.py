_base_ = ["./eval_time2general.py"]

model = dict(
    type="Time2GeneralLiteSegmentor",
    backbone=dict(
        type="DualFoundationBackboneLite",
        depth_scale=0.75,
        depth_keyframes=(0, 1, 2, 3, 4),
        bf16_backbone=True,
        bf16_output=True,
        clip_layout="bt",
    ),
    decode_head=dict(
        type="Time2GeneralLiteHead",
        stream_dqcm=True,
        bf16_head_base=True,
    ),
)
