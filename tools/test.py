import argparse
import copy
import json
import os
import os.path as osp
import sys
import time
from typing import Sequence

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2
import torch
from mmengine.config import Config, DictAction
from mmengine.dataset import ConcatDataset, pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmseg.registry import DATASETS, METRICS, MODELS, RUNNERS

import time2general  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Time2General or Time2General-Lite.")
    parser.add_argument("config", help="Path to evaluation config file")
    parser.add_argument("checkpoint", help="Path to trained .pth checkpoint")
    parser.add_argument("--work-dir", help="Directory to save evaluation logs")
    parser.add_argument("--json-out", help="Optional path to save evaluation metrics as JSON")
    parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Use direct streaming evaluation loop with strict=True state_dict verification",
    )
    parser.add_argument(
        "--lite",
        action="store_true",
        default=False,
        help="Apply zero-retraining Time2General-Lite acceleration to a standard config",
    )
    parser.add_argument("--depth-scale", type=float, default=0.75, help="Depth resolution scale for --lite")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes for --fast")
    parser.add_argument(
        "--targets",
        type=str,
        default="",
        help="Optional comma-separated subset of target dataset indices (e.g. '0' for first target)",
    )
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="Override config fields in key=value format",
    )
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="Distributed job launcher",
    )
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    return args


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


def slim_sample(sample) -> dict:
    keep = ("img_path", "seg_map_path", "ori_shape", "img_shape", "pad_shape", "scale_factor")
    out = {k: v for k, v in sample.metainfo.items() if k in keep}
    out["pred_sem_seg"] = {"data": sample.pred_sem_seg.data}
    if "gt_sem_seg" in sample and sample.gt_sem_seg is not None and sample.gt_sem_seg.data is not None:
        out["gt_sem_seg"] = {"data": sample.gt_sem_seg.data}
    return out


def filter_target_datasets(ds_cfgs: Sequence[dict], targets_arg: str) -> list:
    if not targets_arg.strip():
        return list(ds_cfgs)
    indices = [int(x.strip()) for x in targets_arg.split(",") if x.strip()]
    return [ds_cfgs[i] for i in indices]


def run_fast_eval(cfg: Config, ckpt_path: str, workers: int, targets_arg: str) -> dict:
    cv2.setNumThreads(0)
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    init_default_scope(cfg.get("default_scope", "mmseg"))
    model_cfg = copy.deepcopy(cfg.model)
    model_cfg.backbone.init_cfg = None
    model = MODELS.build(model_cfg)

    raw_ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt
    model.load_state_dict(state_dict, strict=True)
    model = model.cuda().eval()
    if hasattr(model, "ensure_lite_precision"):
        model.ensure_lite_precision()
    if hasattr(model, "reset_memory"):
        model.reset_memory()

    ds_root_cfg = cfg.test_dataloader.dataset
    if ds_root_cfg.get("type") == "ConcatDataset":
        sub_cfgs = filter_target_datasets(ds_root_cfg.datasets, targets_arg)
        datasets = [DATASETS.build(copy.deepcopy(dc)) for dc in sub_cfgs]
        eval_ds = ConcatDataset(datasets=datasets) if len(datasets) > 1 else datasets[0]
        first_ds = datasets[0]
    else:
        eval_ds = DATASETS.build(copy.deepcopy(ds_root_cfg))
        first_ds = eval_ds

    eval_cfg = copy.deepcopy(cfg.get("test_evaluator", cfg.val_evaluator))
    metric = METRICS.build(eval_cfg)
    metric.dataset_meta = first_ds.metainfo

    loader = torch.utils.data.DataLoader(
        eval_ds,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        collate_fn=pseudo_collate,
    )

    total_clips = len(eval_ds)
    t_start = time.time()
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            prep = model.data_preprocessor(copy.deepcopy(batch), training=False)
            feats = model.extract_feat(prep["inputs"])
            metas = [ds.metainfo for ds in prep["data_samples"]]
            seg_logits = model.decode_head.predict(feats, metas, model.test_cfg)
            preds = model.postprocess_result(seg_logits, prep["data_samples"])
            metric.process(batch, [slim_sample(p) for p in preds])
            del prep, feats, seg_logits, preds
            if step % 500 == 0 or step == total_clips:
                elapsed = time.time() - t_start
                print(f"[eval] {step}/{total_clips} clips ({elapsed:.1f}s)", flush=True)

    if hasattr(model, "reset_memory"):
        model.reset_memory()
    raw_metrics = metric.compute_metrics(metric.results)
    clean_metrics = {k: round(float(v), 4) for k, v in raw_metrics.items() if isinstance(v, (int, float))}
    elapsed = round(time.time() - t_start, 2)
    print(
        f"[summary] clips={total_clips} time={elapsed}s "
        f"mean_mIoU={clean_metrics.get('mean_mIoU', float('nan')):.2f} "
        f"mean_mVC8={clean_metrics.get('mean_mVC8', float('nan')):.2f} "
        f"mean_mVC16={clean_metrics.get('mean_mVC16', float('nan')):.2f}",
        flush=True,
    )
    return {"clips": total_clips, "elapsed_sec": elapsed, "metrics": clean_metrics}


def main() -> None:
    args = parse_args()
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if args.lite:
        apply_lite_override(cfg, args.depth_scale)

    if args.fast:
        payload = run_fast_eval(cfg, args.checkpoint, args.workers, args.targets)
        if args.json_out:
            out_dir = osp.dirname(osp.abspath(args.json_out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.json_out, "w") as f:
                json.dump(payload, f, indent=2)
        return

    if args.targets.strip() and cfg.test_dataloader.dataset.get("type") == "ConcatDataset":
        cfg.test_dataloader.dataset.datasets = filter_target_datasets(
            cfg.test_dataloader.dataset.datasets, args.targets
        )
        cfg.val_dataloader = cfg.test_dataloader

    cfg.load_from = args.checkpoint
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(args.config))[0])

    runner = Runner.from_cfg(cfg) if "runner_type" not in cfg else RUNNERS.build(cfg)
    metrics = runner.test()
    if args.json_out:
        out_dir = osp.dirname(osp.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        clean = {k: round(float(v), 4) for k, v in metrics.items() if isinstance(v, (int, float))}
        with open(args.json_out, "w") as f:
            json.dump({"metrics": clean}, f, indent=2)


if __name__ == "__main__":
    main()
