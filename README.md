<div align="center">

# Time2General
### Unconstrained Temporal Context for Domain-Generalized Video Semantic Segmentation

Siyu Chen<sup>1</sup>, Ting Han<sup>2</sup>, Chaolei Wang<sup>3,4*</sup>, Haoling Huang<sup>5,2*</sup>, Chengzheng Fu<sup>6*</sup>, Duxin Zhu<sup>7</sup>, Guorong Cai<sup>1</sup>, Jinhe Su<sup>1&#8224;</sup>

<sup>1</sup>Jimei University &nbsp;&middot;&nbsp; <sup>2</sup>Sun Yat-sen University &nbsp;&middot;&nbsp; <sup>3</sup>University of Trento &nbsp;&middot;&nbsp; <sup>4</sup>Fondazione Bruno Kessler<br>
<sup>5</sup>Wuhan University &nbsp;&middot;&nbsp; <sup>6</sup>Nanjing University of Aeronautics and Astronautics &nbsp;&middot;&nbsp; <sup>7</sup>Xiamen University<br>
<sub>* Equal contribution &nbsp;&middot;&nbsp; &#8224; Corresponding author</sub>

<p>
  <a href="#model-zoo"><img src="https://img.shields.io/badge/Model_Zoo-24_Cross--Domain_Pairs-1f6feb?style=flat-square" alt="Model Zoo"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?style=flat-square" alt="PyTorch"></a>
  <a href="https://github.com/open-mmlab/mmsegmentation"><img src="https://img.shields.io/badge/MMSegmentation-1.2.2-007ec6?style=flat-square" alt="MMSegmentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2ea44f?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="#overview">Overview</a> &middot;
  <a href="#model-zoo">Model Zoo</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#dataset-preparation">Dataset Preparation</a> &middot;
  <a href="#evaluation">Evaluation</a> &middot;
  <a href="#training">Training</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Time2General motivation and overview">
</p>

**Time2General** is a single-source domain-generalized video semantic segmentation (DGVSS) framework built on frozen RGB and monocular depth foundation models. Trained on one clear-weather driving dataset, it transfers zero-shot across unseen cities, severe weather corruptions, arbitrary frame rates, and oblique aerial views without optical flow or test-time adaptation. **Time2General-Lite** executes the exact same trained weights `3.0x` faster (`15.55 FPS` on RTX 4090, `24.37 FPS` on RTX PRO 6000) in `5.0 GiB` peak VRAM without retraining.

## Overview

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Time2General architecture">
</p>

Adapting frozen RGB and depth backbones (`DINOv2-L` + `Depth Anything V2-L`) transfers well across clear-weather cities, but fusing depth only inside the backbone leaves the mask decoder vulnerable once dense fog, frost, or lens spray corrupts RGB texture. Existing video segmenters break for different reasons: optical flow and homography warping fail when bad weather erases local texture, fixed dilated clips degrade under frame-rate changes, and rolling memory banks overwrite clean history within a few corrupted clips.

Time2General decouples spatial geometry grounding from correspondence-free temporal recall while keeping both foundation encoders frozen (`35.20M` trainable parameters out of `674.55M` total):

1. **Stage 1 (`Geometric Tempering`)** masks random RGB patches during training while feeding intact images to the frozen depth branch, and routes dense DPT disparity features directly into stride-4 mask features and multi-scale decoder memories through zero-initialized gates.
2. **Stage 2 (`Unconstrained Temporal Recall`, UTR)** freezes all Stage-1 weights and recalls temporal context over `T=5` clips across pyramid features, stride-4 geometric boundary affinities, and Mask2Former object queries without pixel warping. Across clips, a fixed-size memory bank maintains one boundary slot and two reliability-scored reference slots (`tau_write=0.62`). High-reliability frames lock into a protected slot against overwrite during sustained corruption, keeping resident memory strictly `O(1)` (`3.1 GiB` flat over `10,405` frames) and accuracy stable within `0.23 mIoU` across temporal strides `1` to `40`.
3. **Zero-Retraining `Time2General-Lite`** loads the trained Stage-2 checkpoint (`strict=True`) and accelerates streaming inference by running per-frame `0.75x` depth (`768x384` depth paired with `1024x512` RGB), accumulating DQCM pyramid features in place, and executing frozen backbones and pixel decoding in native `BF16` via a custom multi-scale deformable attention CUDA extension (`time2general/models/ops`) while keeping geometric gates, query decoding, and memory bank states in `FP32`.

## Model Zoo

### Cross-Domain Comparison Across 24 Video Pairs

All models are trained on a single source split (`KITTI-360`, `CamVid`, or `ApolloScape`) and evaluated zero-shot across 8 unseen target video domains at `1024x512` (`24` source-target pairs in total). Throughput and peak VRAM are measured on `T=5` Cityscapes clips at `1024x512`.

| Method | Precision | Params (Train / Total) | Peak VRAM (MiB) | RTX 4090 FPS | Clean-12 (mIoU / mVC8) | Weather-12 (mIoU / mVC8) | All-24 Mean (mIoU / mVC8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| REIN | FP32 | 29.8M / 334.1M | 4672.2 | 9.15 | 58.16 / 79.63 | 49.79 / 72.71 | 53.97 / 76.17 |
| FADA | FP32 | 34.4M / 338.7M | 4825.4 | 9.14 | 58.54 / 79.56 | 49.70 / 71.55 | 54.12 / 75.56 |
| DepthForge | FP32 | 27.9M / 667.3M | 8864.1 | 5.06 | 58.76 / 80.59 | 50.50 / 72.67 | 54.63 / 76.63 |
| NSFRC | FP32 | 47.0M / 209.5M | 6019.5 | 23.24 | 42.68 / 70.36 | 18.95 / 43.28 | 30.81 / 56.82 |
| SSP | FP32 | 68.7M / 68.7M | 3842.0 | 11.09 | 47.81 / 78.02 | 27.41 / 64.48 | 37.61 / 71.25 |
| TV3S | FP32 | 85.5M / 85.5M | 2345.9 | 7.28 | 30.77 / 66.08 | 12.54 / 33.01 | 21.66 / 49.55 |
| **Time2General (ours)** | FP32 | 35.2M / 674.6M | 9073.9 | 5.16 | **60.28 / 81.21** | **55.24 / 75.39** | **57.76 / 78.30** |
| **Time2General-Lite (ours)** | BF16/FP32 | 35.2M / 674.6M | 5007.6 | 15.55 | 59.22 / 80.76 | 54.48 / 74.58 | 56.85 / 77.67 |

### Model Checkpoints

The complete training, evaluation, and `Time2General-Lite` CUDA inference codebase is released in this repository. Official pretrained foundation weights (`DINOv2-L` and `Depth Anything V2-L`) can be downloaded directly (see [Pretrained Backbone Preparation](#pretrained-backbone-preparation)) to train all models from scratch. Trained Stage-1 and Stage-2 checkpoints across all three source domains will be publicly released upon completion of peer review.

`Time2General-Lite` loads the exact same Stage-2 `.pth` checkpoint as `Time2General` (`strict=True`, zero missing or unexpected keys). On an RTX PRO 6000, `Time2General` runs at `8.30 FPS` and `Time2General-Lite` reaches `24.37 FPS`.

| Source | Variant | Precision | Config | Checkpoint | 8-Target (mIoU / mVC8) | 7-Target mVC16 | Weights |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| KITTI-360 | Stage 1 (Geometric Tempering) | FP32 | [eval_stage1.py](configs/kitti360/eval_stage1.py) | `time2general_stage1_kitti360.pth` | 59.53 / 75.90 | 78.66 | After review |
| KITTI-360 | **Time2General** | FP32 | [eval_time2general.py](configs/kitti360/eval_time2general.py) | `time2general_kitti360.pth` | **60.44 / 78.19** | **81.02** | After review |
| KITTI-360 | **Time2General-Lite** | BF16/FP32 | [eval_time2general_lite.py](configs/kitti360/eval_time2general_lite.py) | `time2general_kitti360.pth` | 59.45 / 77.50 | 80.54 | After review |
| CamVid | Stage 1 (Geometric Tempering) | FP32 | [eval_stage1.py](configs/camvid/eval_stage1.py) | `time2general_stage1_camvid.pth` | 56.68 / 79.09 | 80.22 | After review |
| CamVid | **Time2General** | FP32 | [eval_time2general.py](configs/camvid/eval_time2general.py) | `time2general_camvid.pth` | **56.97 / 80.04** | **81.07** | After review |
| CamVid | **Time2General-Lite** | BF16/FP32 | [eval_time2general_lite.py](configs/camvid/eval_time2general_lite.py) | `time2general_camvid.pth` | 56.09 / 79.56 | 80.66 | After review |
| ApolloScape | Stage 1 (Geometric Tempering) | FP32 | [eval_stage1.py](configs/apolloscape/eval_stage1.py) | `time2general_stage1_apolloscape.pth` | 55.75 / 75.98 | 77.90 | After review |
| ApolloScape | **Time2General** | FP32 | [eval_time2general.py](configs/apolloscape/eval_time2general.py) | `time2general_apolloscape.pth` | **55.87 / 76.67** | **78.37** | After review |
| ApolloScape | **Time2General-Lite** | BF16/FP32 | [eval_time2general_lite.py](configs/apolloscape/eval_time2general_lite.py) | `time2general_apolloscape.pth` | 55.03 / 75.95 | 77.64 | After review |

<details>
<summary><b>Expand per-target results across all 24 cross-domain pairs and qualitative comparisons</b></summary>

<br>

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative and spatio-temporal y-t slice comparison">
</p>

#### Source: KITTI-360 (`15,162` evaluation clips)

| Variant | CamVid | ApolloScape | Citys.-Origin | UAVid | Citys.-Fog | Citys.-Frost | Citys.-Snow | Citys.-Spatter | 8-Target Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Time2General** | 75.39 / 94.80 | 59.74 / 92.96 | 68.52 / 88.63 | 52.39 / 45.22 | 65.15 / 86.46 | 44.08 / 44.37 | 55.01 / 85.23 | 63.24 / 87.87 | **60.44 / 78.19** |
| **Time2General-Lite** | 74.33 / 94.42 | 58.65 / 92.61 | 67.49 / 88.49 | 50.71 / 43.29 | 64.30 / 86.35 | 42.41 / 41.92 | 54.86 / 85.12 | 62.81 / 87.77 | **59.45 / 77.50** |

#### Source: CamVid (`18,258` evaluation clips)

| Variant | ApolloScape | KITTI-360 | Citys.-Origin | UAVid | Citys.-Fog | Citys.-Frost | Citys.-Snow | Citys.-Spatter | 8-Target Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Time2General** | 48.77 / 91.63 | 59.74 / 90.65 | 68.90 / 89.50 | 52.20 / 59.22 | 64.54 / 87.58 | 44.43 / 49.97 | 55.28 / 84.33 | 61.92 / 87.41 | **56.97 / 80.04** |
| **Time2General-Lite** | 47.55 / 91.27 | 59.69 / 90.77 | 67.80 / 89.47 | 50.75 / 58.23 | 63.54 / 87.44 | 43.01 / 47.51 | 54.96 / 84.32 | 61.38 / 87.47 | **56.09 / 79.56** |

#### Source: ApolloScape (`16,680` evaluation clips)

| Variant | CamVid | KITTI-360 | Citys.-Origin | UAVid | Citys.-Fog | Citys.-Frost | Citys.-Snow | Citys.-Spatter | 8-Target Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Time2General** | 68.55 / 94.39 | 53.84 / 88.99 | 63.98 / 86.45 | 51.29 / 52.09 | 60.98 / 85.72 | 39.94 / 44.32 | 50.01 / 78.14 | 58.34 / 83.25 | **55.87 / 76.67** |
| **Time2General-Lite** | 67.83 / 94.17 | 53.93 / 89.05 | 62.95 / 86.37 | 48.99 / 50.98 | 60.07 / 85.65 | 38.63 / 40.35 | 49.91 / 77.75 | 57.92 / 83.29 | **55.03 / 75.95** |

</details>

## Installation

### Requirements

- Linux with Python 3.10+, CUDA 11.8 or 12.x, and GCC 9+
- PyTorch 2.2+ and OpenMMLab (`mmengine>=0.10.0`, `mmcv>=2.1.0`, `mmdet>=3.2.0`, `mmsegmentation>=1.2.2`)

### Setup

```bash
git clone https://github.com/SY-Ch/Time2General.git
cd Time2General

conda create -n time2general python=3.10 -y
conda activate time2general

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install openmim
mim install "mmengine>=0.10.0" "mmcv>=2.1.0" "mmdet>=3.2.0" "mmsegmentation>=1.2.2"
pip install -r requirements.txt
pip install -e . --no-build-isolation

# Compile the native BF16/FP16/FP32 multi-scale deformable attention CUDA kernel
python time2general/models/ops/setup.py build_ext --inplace
```

## Dataset Preparation

All five datasets map to a shared 15-class taxonomy (`road`, `sidewalk`, `building`, `wall`, `fence`, `pole`, `traffic light`, `traffic sign`, `vegetation`, `sky`, `person`, `rider`, `car`, `Truck_Bus`, `motorcycle`) defined in [time2general/datasets/taxonomy.py](time2general/datasets/taxonomy.py). Place or symlink the datasets under `./data`:

```text
data/
├── kitti360/                                  # Single-frame split for Stage-1 KITTI-360 training
│   ├── img_dir/{train,val}/
│   └── ann_dir/{train,val}/
├── kitti360_sequence/                         # Video sequences for Stage-2 training & evaluation
│   ├── train/{data_2d_raw,data_2d_semantics}/
│   └── val/{data_2d_raw,data_2d_semantics}/   # 15-class masks under image_00/15semantic/
├── CamVid/
│   ├── train/{images,15labels}/               # Label suffix: _L.png
│   └── val/{images,15labels}/
├── ApolloScape/
│   ├── train/{ColorImage,15Label}/            # Cropped rows 1018:2710 (3384x1692), suffix: _bin.png
│   └── val/{ColorImage,15Label}/
├── cityscapes_sequence/
│   ├── origin_leftImg8bit_sequence/<city>/<seq>/*_leftImg8bit.png
│   ├── leftImg8bit_sequence_Corruptions/{fog,frost,snow,spatter}/<city>/<seq>/*_leftImg8bit.png
│   └── gtFine/<city>/<seq>/*_gtFine_label14TrainIds.png
└── uavid_val/
    └── seq*/{Images,Labels_classes15}/*.png
```

### Pretrained Backbone Preparation

Download the official [DINOv2 ViT-L/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) (`dinov2_vitl14_pretrain.pth`) and [Depth Anything V2 ViT-L](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) (`depth_anything_v2_vitl.pth`) weights into `./checkpoints`, then assemble the dual-foundation ViT-L/16 initialization checkpoint used for Stage-1 training:

```bash
python tools/prepare_backbone.py \
    checkpoints/dinov2_vitl14_pretrain.pth \
    checkpoints/depth_anything_v2_vitl.pth \
    checkpoints/dual_backbone_vitl16.pth
```

## Evaluation

### Standard Time2General (FP32)

Evaluate a trained checkpoint across all 8 unseen target video domains (`mIoU`, `mVC8`, and `mVC16`):

```bash
python tools/test.py \
    configs/kitti360/eval_time2general.py \
    checkpoints/time2general_kitti360.pth \
    --fast \
    --json-out work_dirs/eval_kitti360_fp32.json
```

`--fast` runs the direct streaming evaluation loop with `strict=True` weight verification. Omitting `--fast` runs MMEngine's `Runner.test()` with identical scores. To test on a specific target subset (for example `0` for the first target domain in the suite), pass `--targets 0`.

### Zero-Retraining Time2General-Lite (BF16/FP32)

Run `Time2General-Lite` on the exact same checkpoint via its dedicated config or by appending `--lite` to any standard evaluation config:

```bash
python tools/test.py \
    configs/kitti360/eval_time2general_lite.py \
    checkpoints/time2general_kitti360.pth \
    --fast \
    --json-out work_dirs/eval_kitti360_lite.json
```

### Latency, Memory, and Compute Profiling

Measure per-clip and per-frame latency, FPS, peak VRAM, parameter counts, and GFLOPs/frame at `1024x512` (`T=5`):

```bash
# Full FP32 Time2General (TF32 disabled)
python tools/benchmark.py configs/kitti360/eval_time2general.py \
    --checkpoint checkpoints/time2general_kitti360.pth \
    --strict-fp32

# Time2General-Lite (tiered BF16/FP32, 0.75x depth, streaming DQCM)
python tools/benchmark.py configs/kitti360/eval_time2general_lite.py \
    --checkpoint checkpoints/time2general_kitti360.pth
```

## Training

Each source domain (`kitti360`, `camvid`, `apolloscape`) trains in two stages.

### Stage 1: Geometric Tempering

```bash
python tools/train.py configs/kitti360/stage1_geometric_tempering.py \
    --work-dir work_dirs/stage1_kitti360
```

### Stage 2: Unconstrained Temporal Recall

Stage 2 freezes all Stage-1 weights and trains the temporal recall modules and reliability head on variable-stride `S=4` degraded clip chains:

```bash
python tools/train.py configs/kitti360/stage2_time2general.py \
    --work-dir work_dirs/stage2_kitti360 \
    --cfg-options load_from=work_dirs/stage1_kitti360/iter_25000.pth
```

For multi-GPU distributed training, launch with `torchrun`:

```bash
torchrun --nproc_per_node=2 tools/train.py configs/kitti360/stage1_geometric_tempering.py \
    --launcher pytorch \
    --work-dir work_dirs/stage1_kitti360
```

<details>
<summary><b>Expand repository layout</b></summary>

```text
Time2General/
├── assets/                  # Overview, architecture, and qualitative comparison figures
├── configs/
│   ├── _base_/              # Base runtime, dual-VFM Mask2Former model, and 8-target suites
│   ├── kitti360/            # KITTI-360 Stage-1, Stage-2, FP32 eval, and Lite eval configs
│   ├── camvid/              # CamVid Stage-1, Stage-2, FP32 eval, and Lite eval configs
│   └── apolloscape/         # ApolloScape Stage-1, Stage-2, FP32 eval, and Lite eval configs
├── time2general/
│   ├── datasets/            # 15-class shared taxonomy, video clip & variable-stride chain loaders
│   ├── engine/              # Parameter-wise optimizer constructor and backbone loading hook
│   ├── evaluation/          # Per-domain mIoU and dense/sparse accuracy-aware mVC8/mVC16 metric
│   └── models/
│       ├── backbones/       # DINOv2-L, Depth Anything V2-L + DPT, cross-modal adapter, DQCM
│       ├── heads/           # Spatial head, UTR temporal head, and Lite tiered-precision head
│       ├── ops/             # Native BF16/FP16/FP32 Multi-Scale Deformable Attention CUDA op
│       ├── segmentors/      # Time2GeneralSegmentor and Time2GeneralLiteSegmentor
│       ├── geometric_tempering.py
│       ├── memory_bank.py
│       ├── temporal_losses.py
│       └── temporal_recall.py
└── tools/
    ├── prepare_backbone.py  # Assemble dual_backbone_vitl16.pth from DINOv2-L & Depth Anything V2-L
    ├── merge_backbone.py    # Merge frozen backbone weights into adapter-only checkpoints
    ├── train.py             # Stage-1 and Stage-2 training entrypoint
    ├── test.py              # Standard and fast streaming evaluation (--fast, --lite)
    └── benchmark.py         # Throughput, latency, peak VRAM, parameter, and GFLOPs profiler
```

</details>

## Acknowledgement

This codebase builds upon [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), [Mask2Former](https://github.com/facebookresearch/Mask2Former), [DINOv2](https://github.com/facebookresearch/dinov2), and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). We thank the authors for releasing their code and pretrained weights.

## Citation

If you find Time2General useful in your research, please consider citing:

```bibtex
@article{chen2026time2general,
  title   = {Unconstrained Temporal Context for Domain-Generalized Video Semantic Segmentation},
  author  = {Chen, Siyu and Han, Ting and Wang, Chaolei and Huang, Haoling and Fu, Chengzheng and Zhu, Duxin and Cai, Guorong and Su, Jinhe},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026}
}
```

## License

This project is released under the [Apache 2.0 License](LICENSE). Third-party notices for the custom deformable attention CUDA kernel are provided in [time2general/models/ops/NOTICE](time2general/models/ops/NOTICE).
