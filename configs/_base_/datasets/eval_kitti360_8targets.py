eval_clip_pipeline = [
    dict(type="SeqLoadImageFromFile"),
    dict(type="SeqResize", scale=(1024, 512)),
    dict(type="SeqLoadAnnotations"),
    dict(type="PackVideoSegInputs"),
]

val_camvid = dict(
    type="CamVidVideoDataset",
    data_root="./data/CamVid/",
    split="val",
    label_suffix="_L.png",
    clip_len=5,
    tail_align_last=True,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_apolloscape = dict(
    type="ApolloScapeVideoDataset",
    data_root="./data/ApolloScape/",
    split="val",
    label_suffix="_bin.png",
    clip_len=5,
    tail_align_last=True,
    img_suffix=".jpg",
    pipeline=eval_clip_pipeline,
)

val_citys_origin = dict(
    type="CityscapesSeqOriginDataset",
    data_root="./data/cityscapes_sequence/",
    clip_len=5,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_citys_fog = dict(
    type="CityscapesSeqFogDataset",
    data_root="./data/cityscapes_sequence/",
    clip_len=5,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_citys_frost = dict(
    type="CityscapesSeqFrostDataset",
    data_root="./data/cityscapes_sequence/",
    clip_len=5,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_citys_snow = dict(
    type="CityscapesSeqSnowDataset",
    data_root="./data/cityscapes_sequence/",
    clip_len=5,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_citys_spatter = dict(
    type="CityscapesSeqSpatterDataset",
    data_root="./data/cityscapes_sequence/",
    clip_len=5,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_uavid = dict(
    type="UAVidVideoDataset",
    data_root="./data/uavid_val/",
    clip_len=5,
    tail_align_last=True,
    img_suffix=".png",
    seg_map_suffix=".png",
    pipeline=eval_clip_pipeline,
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="ConcatDataset",
        datasets=[
            val_camvid,
            val_apolloscape,
            val_citys_origin,
            val_citys_fog,
            val_citys_frost,
            val_citys_snow,
            val_citys_spatter,
            val_uavid,
        ],
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="VideoConsistencyMetric",
    iou_metrics=["mIoU"],
    dataset_keys=[
        "CamVid",
        "ApolloScape",
        "kitti360_sequence",
        "origin_cityscapes_sequence",
        "fog",
        "frost",
        "snow",
        "spatter",
        "uavid_val",
    ],
    mean_used_keys=[
        "CamVid",
        "ApolloScape",
        "kitti360_sequence",
        "origin_cityscapes_sequence",
        "citys_fog",
        "citys_frost",
        "citys_snow",
        "citys_spatter",
        "uavid_val",
    ],
    source="kitti360",
)
test_evaluator = val_evaluator
