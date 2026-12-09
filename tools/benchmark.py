import argparse
import copy
import json
import os
import os.path as osp
import statistics
import sys
from typing import Callable, Dict, List, Tuple

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample
from PIL import Image

import time2general  # noqa: F401


def apply_lite_override(cfg: Config, depth_scale: float) -> None:
    cfg.model.type = "Time2GeneralLiteSegmentor"
    cfg.model.backbone.type = "DualFoundationBackboneLite"
    cfg.model.backbone.depth_scale = float(depth_scale)
    cfg.model.backbone.depth_keyframes = (0, 1, 2, 3, 4)
    cfg.model.backbone.bf16_backbone = True
    cfg.model.backbone.bf16_output = True
    cfg.model.backbone.clip_layout = "bt"
    cfg.model.backbone.init_cfg = None
    cfg.model.decode_head.type = "Time2GeneralLiteHead"
    cfg.model.decode_head.stream_dqcm = True
    cfg.model.decode_head.bf16_head_base = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile latency, FPS, peak VRAM, parameters, and GFLOPs for Time2General / Lite."
    )
    parser.add_argument("config", help="Path to evaluation config file")
    parser.add_argument("--checkpoint", default="", help="Optional trained .pth checkpoint to verify strict=True")
    parser.add_argument("--lite", action="store_true", default=False, help="Enable Time2General-Lite acceleration")
    parser.add_argument("--depth-scale", type=float, default=0.75, help="Depth resolution scale for --lite")
    parser.add_argument(
        "--strict-fp32",
        action="store_true",
        default=False,
        help="Disable TF32 matmul/cuDNN allowances during strict FP32 baseline profiling",
    )
    parser.add_argument(
        "--seq-root",
        default="./data/cityscapes_sequence/origin_leftImg8bit_sequence",
        help="Cityscapes sequence directory for real-clip profiling",
    )
    parser.add_argument("--synthetic", action="store_true", default=False, help="Use synthetic 1024x512 clips")
    parser.add_argument("--num-seqs", type=int, default=8, help="Number of 30-frame sequences to time")
    parser.add_argument("--warmup-clips", type=int, default=6, help="Warmup 5-frame clips before timing")
    parser.add_argument("--skip-flops", action="store_true", default=False, help="Skip FlopCounterMode pass")
    parser.add_argument("--json-out", default="", help="Optional path to save benchmark summary JSON")
    return parser.parse_args()


def configure_strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def build_clip_batches(
    seq_root: str,
    use_synthetic: bool,
    num_seqs: int,
    frames_per_seq: int = 30,
    clip_len: int = 5,
    hw: Tuple[int, int] = (512, 1024),
) -> List[dict]:
    h, w = hw
    batches: List[dict] = []
    city_dir = osp.join(seq_root, "frankfurt")
    use_real = (not use_synthetic) and osp.isdir(city_dir)

    if use_real:
        seq_names = sorted(d for d in os.listdir(city_dir) if osp.isdir(osp.join(city_dir, d)))[:num_seqs]
        for seq_name in seq_names:
            seq_dir = osp.join(city_dir, seq_name)
            files = sorted(f for f in os.listdir(seq_dir) if f.endswith(".png"))[:frames_per_seq]
            tensors, samples = [], []
            for fname in files:
                fpath = osp.join(seq_dir, fname)
                with Image.open(fpath) as im:
                    rgb = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.uint8)
                bgr = np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1))
                tensors.append(torch.from_numpy(bgr))
                ds = SegDataSample()
                ds.set_metainfo(
                    {"img_path": fpath, "ori_shape": (h, w), "img_shape": (h, w), "pad_shape": (h, w)}
                )
                samples.append(ds)
            for s in range(0, len(tensors) - clip_len + 1, clip_len):
                batches.append({"inputs": [tensors[s + i] for i in range(clip_len)], "data_samples": [samples[s + i] for i in range(clip_len)]})
        return batches

    rng = np.random.default_rng(42)
    for seq_idx in range(num_seqs):
        for clip_idx in range(frames_per_seq // clip_len):
            tensors, samples = [], []
            for t in range(clip_len):
                arr = rng.integers(0, 256, size=(3, h, w), dtype=np.uint8)
                tensors.append(torch.from_numpy(arr))
                fpath = f"synthetic/seq_{seq_idx:02d}/frame_{clip_idx * clip_len + t:04d}.png"
                ds = SegDataSample()
                ds.set_metainfo({"img_path": fpath, "ori_shape": (h, w), "img_shape": (h, w), "pad_shape": (h, w)})
                samples.append(ds)
            batches.append({"inputs": tensors, "data_samples": samples})
    return batches


def _msda_flops(mod: nn.Module, args, kwargs) -> int:
    query = args[0] if len(args) > 0 else kwargs["query"]
    b, nq = (query.shape[1], query.shape[0]) if (not mod.batch_first and query.dim() == 3) else query.shape[:2]
    num_heads = int(getattr(mod, "num_heads", 8))
    num_levels = int(getattr(mod, "num_levels", 3))
    num_points = int(getattr(mod, "num_points", 4))
    head_dim = int(getattr(mod, "embed_dims", 256)) // num_heads
    return 9 * b * nq * num_heads * num_levels * num_points * head_dim


def measure_gflops(model: nn.Module, step_fn: Callable[[], None], clip_len: int) -> Dict[str, float]:
    from torch.utils.flop_counter import FlopCounterMode

    msda_total = 0
    handles = []
    for mod in model.modules():
        if "MultiScaleDeformableAttention" in type(mod).__name__:
            def _hook(m, a, kw=None):
                nonlocal msda_total
                msda_total += _msda_flops(m, a, kw or {})

            try:
                handles.append(mod.register_forward_pre_hook(_hook, with_kwargs=True))
            except TypeError:
                handles.append(mod.register_forward_pre_hook(lambda m, a: _hook(m, a, {})))

    counter = FlopCounterMode(display=False)
    try:
        with counter:
            step_fn()
    finally:
        for h in handles:
            h.remove()

    aten = int(counter.get_total_flops())
    total = aten + int(msda_total)
    return {
        "gflops_per_clip": round(total / 1e9, 2),
        "gflops_per_frame": round(total / 1e9 / clip_len, 2),
        "msda_gflops_per_frame": round(msda_total / 1e9 / clip_len, 3),
    }


def run_single_clip(model: nn.Module, batch: dict) -> None:
    prep = model.data_preprocessor(copy.deepcopy(batch), training=False)
    feats = model.extract_feat(prep["inputs"])
    metas = [ds.metainfo for ds in prep["data_samples"]]
    logits = model.decode_head.predict(feats, metas, model.test_cfg)
    _ = model.postprocess_result(logits, prep["data_samples"])


def main() -> None:
    args = parse_args()
    if args.strict_fp32 and not args.lite:
        configure_strict_fp32()

    cfg = Config.fromfile(args.config)
    if args.lite:
        apply_lite_override(cfg, args.depth_scale)

    init_default_scope(cfg.get("default_scope", "mmseg"))
    model_cfg = copy.deepcopy(cfg.model)
    model_cfg.backbone.init_cfg = None
    model = MODELS.build(model_cfg)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)

    model = model.cuda().eval()
    if hasattr(model, "ensure_lite_precision"):
        model.ensure_lite_precision()
    if hasattr(model, "reset_memory"):
        model.reset_memory()

    clip_len = int(getattr(model.decode_head, "seq_len", 5))
    batches = build_clip_batches(args.seq_root, args.synthetic, args.num_seqs, clip_len=clip_len)
    total_params = sum(p.numel() for p in model.parameters())

    flops_info = {}
    if not args.skip_flops:
        with torch.no_grad():
            flops_info = measure_gflops(model, lambda: run_single_clip(model, batches[0]), clip_len=clip_len)
        if hasattr(model, "reset_memory"):
            model.reset_memory()

    with torch.no_grad():
        for b in batches[: args.warmup_clips]:
            run_single_clip(model, b)
        if hasattr(model, "reset_memory"):
            model.reset_memory()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        clip_ms: List[float] = []
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for b in batches:
            start_ev.record()
            run_single_clip(model, b)
            end_ev.record()
            torch.cuda.synchronize()
            clip_ms.append(float(start_ev.elapsed_time(end_ev)))

    peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
    mean_clip_ms = float(statistics.mean(clip_ms))
    mean_frame_ms = mean_clip_ms / clip_len
    fps = 1000.0 / mean_frame_ms

    summary = {
        "model": type(model).__name__,
        "device": torch.cuda.get_device_name(0),
        "resolution": "1024x512",
        "clip_len": clip_len,
        "clips_timed": len(clip_ms),
        "total_params_m": round(total_params / 1e6, 2),
        **flops_info,
        "ms_per_clip": round(mean_clip_ms, 2),
        "ms_per_frame": round(mean_frame_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_mib": round(peak_mib, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.json_out:
        out_dir = osp.dirname(osp.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
