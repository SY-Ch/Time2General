_base_ = ["./eval_kitti360_8targets.py"]

val_kitti360 = dict(
    type="KITTI360VideoDataset",
    data_root="./data/kitti360_sequence/",
    split="val",
    clip_len=5,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline={{_base_.eval_clip_pipeline}},
)

val_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type="ConcatDataset",
        datasets=[
            {{_base_.val_apolloscape}},
            val_kitti360,
            {{_base_.val_citys_origin}},
            {{_base_.val_citys_fog}},
            {{_base_.val_citys_frost}},
            {{_base_.val_citys_snow}},
            {{_base_.val_citys_spatter}},
            {{_base_.val_uavid}},
        ],
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(source="camvid")
test_evaluator = val_evaluator
