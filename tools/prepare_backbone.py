import argparse
import os
import os.path as osp
from typing import Dict, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assemble dual-foundation ViT-L/16 weights from DINOv2-L and Depth Anything V2-L."
    )
    parser.add_argument("dinov2", type=str, help="Path to dinov2_vitl14_pretrain.pth")
    parser.add_argument("depth_anything_v2", type=str, help="Path to depth_anything_v2_vitl.pth")
    parser.add_argument("output", type=str, help="Output path for dual_backbone_vitl16.pth")
    parser.add_argument("--patch-size", default=16, type=int, help="Target patch size (default: 16)")
    parser.add_argument("--height", default=512, type=int, help="Reference positional grid height")
    parser.add_argument("--width", default=512, type=int, help="Reference positional grid width")
    return parser.parse_args()


def load_raw_state_dict(path: str) -> Dict[str, torch.Tensor]:
    if not osp.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    return {k[len("pipeline.") :] if k.startswith("pipeline.") else k: v for k, v in ckpt.items()}


def interpolate_patch_kernel(state: Dict[str, torch.Tensor], patch_size: int, key: str = "patch_embed.proj.weight") -> None:
    state[key] = F.interpolate(
        state[key].float(),
        size=(patch_size, patch_size),
        mode="bicubic",
        align_corners=False,
    )


def interpolate_pos_embed(
    state: Dict[str, torch.Tensor], crop_size: Tuple[int, int], patch_size: int, key: str = "pos_embed"
) -> None:
    pos_cls, pos_tokens = state[key][:, :1, :], state[key][:, 1:, :]
    embed_dim = pos_tokens.shape[-1]
    orig_grid = int(pos_tokens.shape[-2] ** 0.5)
    target_grid = (crop_size[0] // patch_size, crop_size[1] // patch_size)

    resized = F.interpolate(
        pos_tokens.reshape(-1, orig_grid, orig_grid, embed_dim).permute(0, 3, 1, 2),
        size=target_grid,
        mode="bicubic",
        align_corners=False,
    )
    resized = resized.permute(0, 2, 3, 1).reshape(-1, int(np.prod(target_grid)), embed_dim)
    state[key] = torch.cat((pos_cls, resized), dim=1)


def strip_prefix(state: Dict[str, torch.Tensor], prefix: str = "pretrained.") -> Tuple[Dict[str, torch.Tensor], Set[str]]:
    out, stripped = {}, set()
    for key, val in state.items():
        if key.startswith(prefix):
            short = key[len(prefix) :]
            out[short] = val
            stripped.add(short)
        else:
            out[key] = val
    return out, stripped


def restore_prefix(state: Dict[str, torch.Tensor], stripped: Set[str], prefix: str = "pretrained.") -> Dict[str, torch.Tensor]:
    return {(f"{prefix}{k}" if k in stripped else k): v for k, v in state.items()}


def main() -> None:
    args = parse_args()
    crop_hw = (args.height, args.width)

    dino_sd = load_raw_state_dict(args.dinov2)
    interpolate_patch_kernel(dino_sd, patch_size=args.patch_size)
    interpolate_pos_embed(dino_sd, crop_size=crop_hw, patch_size=args.patch_size)

    depth_sd = load_raw_state_dict(args.depth_anything_v2)
    depth_inner, stripped = strip_prefix(depth_sd, prefix="pretrained.")
    interpolate_patch_kernel(depth_inner, patch_size=args.patch_size)
    interpolate_pos_embed(depth_inner, crop_size=crop_hw, patch_size=args.patch_size)
    depth_restored = restore_prefix(depth_inner, stripped, prefix="pretrained.")

    dino_sd.update({f"depth_anything.{k}": v for k, v in depth_restored.items()})
    out_dir = osp.dirname(osp.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(dino_sd, args.output)
    print(f"Saved dual-foundation backbone ({len(dino_sd)} tensors) to {args.output}")


if __name__ == "__main__":
    main()
