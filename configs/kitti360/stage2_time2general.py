_base_ = [
    "../_base_/models/time2general_dinov2_dav2_mask2former.py",
    "../_base_/default_runtime.py",
]

crop_size = (512, 1024)
max_iters = 4500
warmup_iters = 150
seq_len = 5
num_chain_clips = 4
load_from = "checkpoints/time2general_stage1_kitti360.pth"

train_pipeline = [
    dict(type="SeqLoadImageFromFile"),
    dict(type="SeqLoadAnnotations"),
    dict(type="SeqResize", scale=(1024, 512), keep_ratio=False),
    dict(
        type="SeqRandomChoiceResize",
        scales=[256, 384, 512, 640, 768, 896, 1024],
        resize_type="ResizeShortestEdge",
        max_size=2048,
    ),
    dict(type="SeqRandomCrop", crop_size=crop_size, cat_max_ratio=0.75),
    dict(type="SeqRandomFlip", prob=0.5),
    dict(type="SeqPhotoMetricDistortion"),
    dict(type="PackVideoSegInputs"),
]

val_pipeline = [
    dict(type="SeqLoadImageFromFile"),
    dict(type="SeqResize", scale=(1024, 512), keep_ratio=False),
    dict(type="SeqLoadAnnotations"),
    dict(type="PackVideoSegInputs"),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=6,
    persistent_workers=True,
    pin_memory=True,
    drop_last=True,
    sampler=dict(type="InfiniteSampler", shuffle=True),
    dataset=dict(
        type="KITTI360ChainDataset",
        data_root="./data/kitti360_sequence/",
        split="train",
        clip_len=seq_len,
        num_chain_clips=num_chain_clips,
        img_suffix=".png",
        seg_map_suffix=".png",
        train_step_max=2,
        min_labeled_in_last=3,
        min_labeled_total=8,
        interval_candidates_train=(1, 2, 5, 10, 20, 40, 80),
        interval_balanced=True,
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="KITTI360ChainDataset",
        data_root="./data/kitti360_sequence/",
        split="val",
        clip_len=seq_len,
        img_suffix=".png",
        seg_map_suffix=".png",
        val_max_clips_per_seq=260,
        pipeline=val_pipeline,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="VideoConsistencyMetric",
    iou_metrics=["mIoU"],
    dataset_keys=["kitti360_sequence"],
    mean_used_keys=["kitti360_sequence"],
    source="kitti360",
)
test_evaluator = val_evaluator

model = dict(
    data_preprocessor=dict(
        _delete_=True,
        type="VideoSegDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        size=crop_size,
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=255,
    ),
    backbone=dict(
        stage="temporal",
        seq_len=seq_len,
        num_chain_clips=num_chain_clips,
        chain_seed=7272,
        backbone_chunk=10,
        init_cfg=None,
    ),
    decode_head=dict(
        type="Time2GeneralHead",
        geo_enabled=True,
        seq_len=seq_len,
        num_chain_clips=num_chain_clips,
        utr_enabled=True,
        recall_mode="suppressed",
        utr_heads=8,
        num_anchors=2,
        tau_write=0.62,
        intra_drop_prob=0.30,
        sky_class_idx=9,
        loss_cons_weight=2.0,
        loss_temp_weight=1.0,
        loss_rel_weight=1.0,
        drop_seed=7373,
    ),
)

embed_multi = dict(lr_mult=1.0, decay_mult=0.0)
scale_multi = dict(lr_mult=10.0, decay_mult=0.0)
optim_wrapper = dict(
    constructor="ParameterWiseOptimWrapperConstructor",
    optimizer=dict(type="AdamW", lr=2e-4, weight_decay=0.05, eps=1e-8, betas=(0.9, 0.999)),
    clip_grad=dict(max_norm=1.0, norm_type=2),
    paramwise_cfg=dict(
        custom_keys=dict(
            norm=dict(decay_mult=0.0),
            intra_role_embed=embed_multi,
            bank_role_embed=embed_multi,
            intra_query_role=embed_multi,
            bank_query_role=embed_multi,
            intra_mask_scale=scale_multi,
            intra_pyramid_scale=scale_multi,
            bank_mask_scale=scale_multi,
            bank_pyramid_scale=scale_multi,
            boundary_scale=scale_multi,
            intra_query_scale=scale_multi,
            bank_query_scale=scale_multi,
        ),
        norm_decay_mult=0.0,
    ),
)

param_scheduler = [
    dict(type="LinearLR", start_factor=0.1, by_epoch=False, begin=0, end=warmup_iters),
    dict(type="PolyLR", eta_min=1e-6, power=0.9, begin=warmup_iters, end=max_iters, by_epoch=False),
]

train_cfg = dict(type="IterBasedTrainLoop", max_iters=max_iters, val_interval=2250)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", by_epoch=False, interval=2250, max_keep_ckpts=3, save_last=True)
)
