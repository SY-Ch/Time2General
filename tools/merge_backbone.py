import argparse
import os
import os.path as osp

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge frozen dual-foundation backbone weights into an adapter-only checkpoint."
    )
    parser.add_argument("--backbone", required=True, help="Path to dual_backbone_vitl16.pth")
    parser.add_argument("--head", required=True, help="Path to adapter/head checkpoint")
    parser.add_argument("--output", required=True, help="Path to save standalone full checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.head, map_location="cpu")
    backbone = torch.load(args.backbone, map_location="cpu")
    if isinstance(backbone, dict) and "state_dict" in backbone:
        backbone = backbone["state_dict"]

    prefixed = {(k if k.startswith("backbone.") else f"backbone.{k}"): v for k, v in backbone.items()}
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt["state_dict"].update(prefixed)
    else:
        ckpt.update(prefixed)

    out_dir = osp.dirname(osp.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(ckpt, args.output)
    print(f"Saved merged checkpoint to {args.output}")


if __name__ == "__main__":
    main()
