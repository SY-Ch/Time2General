# Copyright (c) Meta Platforms, Inc. and affiliates. Apache License 2.0.
from functools import partial
import math
from typing import Callable, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmseg.registry import MODELS

from .dino_layers import (
    MemEffAttention,
    Mlp,
    NestedTensorBlock as Block,
    PatchEmbed,
    SwiGLUFFNFused,
)


class BlockChunk(nn.ModuleList):
    def forward(self, x):
        for blk in self:
            x = blk(x)
        return x


@MODELS.register_module()
class DinoVisionTransformer(BaseModule):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        ffn_bias: bool = True,
        proj_bias: bool = True,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        init_values=None,
        embed_layer: Callable = PatchEmbed,
        act_layer: Callable = nn.GELU,
        block_fn: Callable = partial(Block, attn_class=MemEffAttention),
        ffn_layer: str = "mlp",
        block_chunks: int = 1,
        out_indices: Sequence[int] = (7, 11, 15, 23),
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.out_indices = list(out_indices)
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 1
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))

        if drop_path_uniform:
            dpr = [drop_path_rate] * depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        if ffn_layer == "mlp":
            ffn_cls = Mlp
        elif ffn_layer in ("swiglufused", "swiglu"):
            ffn_cls = SwiGLUFFNFused
        elif ffn_layer == "identity":
            ffn_cls = lambda *args, **kwargs: nn.Identity()
        else:
            raise NotImplementedError(f"Unsupported ffn_layer: {ffn_layer}")

        blocks_list = [
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_cls,
                init_values=init_values,
            )
            for i in range(depth)
        ]
        if block_chunks > 0:
            self.chunked_blocks = True
            chunked_blocks = []
            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                chunked_blocks.append([nn.Identity()] * i + blocks_list[i : i + chunksize])
            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])
        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        num_pos = self.pos_embed.shape[1] - 1
        if npatch == num_pos and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size + 0.1
        h0 = h // self.patch_size + 0.1
        sqrt_n = math.sqrt(num_pos)
        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, int(sqrt_n), int(sqrt_n), dim).permute(0, 3, 1, 2),
            scale_factor=(float(w0) / sqrt_n, float(h0) / sqrt_n),
            mode="bicubic",
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def prepare_tokens_with_masks(self, x: torch.Tensor, masks=None) -> torch.Tensor:
        _, _, w, h = x.shape
        x = self.patch_embed(x)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        return x + self.interpolate_pos_encoding(x, w, h)

    def forward_features_list(self, x_list, masks_list):
        x = [self.prepare_tokens_with_masks(xi, mi) for xi, mi in zip(x_list, masks_list)]
        for blk in self.blocks:
            x = blk(x)
        output = []
        for xi, mi in zip(x, masks_list):
            x_norm = self.norm(xi)
            output.append(
                {
                    "x_norm_clstoken": x_norm[:, 0],
                    "x_norm_patchtokens": x_norm[:, 1:],
                    "x_prenorm": xi,
                    "masks": mi,
                }
            )
        return output

    def forward_features_extra(self, x, masks=None) -> List[torch.Tensor]:
        if isinstance(x, list):
            return self.forward_features_list(x, masks)
        x = self.prepare_tokens_with_masks(x, masks)
        out = []
        for blk in self.blocks:
            x = blk(x)
            out.append(x)
        return out

    def forward_features(self, x, masks=None):
        if isinstance(x, list):
            return self.forward_features_list(x, masks)
        batch_size, _, h, w = x.shape
        x = self.prepare_tokens_with_masks(x, masks)
        outs = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if idx in self.out_indices:
                outs.append(
                    x[:, 1:, :]
                    .permute(0, 2, 1)
                    .reshape(batch_size, -1, h // self.patch_size, w // self.patch_size)
                    .contiguous()
                )
        return outs

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence[int]] = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        norm: bool = True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], ...]:
        x_tok = self.prepare_tokens_with_masks(x)
        outputs = []
        total = len(self.blocks[-1]) if self.chunked_blocks else len(self.blocks)
        blocks_to_take = range(total - n, total) if isinstance(n, int) else n

        if self.chunked_blocks:
            i = 0
            for block_chunk in self.blocks:
                for blk in block_chunk[i:]:
                    x_tok = blk(x_tok)
                    if i in blocks_to_take:
                        outputs.append(x_tok)
                    i += 1
        else:
            for i, blk in enumerate(self.blocks):
                x_tok = blk(x_tok)
                if i in blocks_to_take:
                    outputs.append(x_tok)

        if norm:
            outputs = [self.norm(out) for out in outputs]
        class_tokens = [out[:, 0] for out in outputs]
        outputs = [out[:, 1:] for out in outputs]
        if reshape:
            batch_size, _, w, h = x.shape
            outputs = [
                out.reshape(batch_size, w // self.patch_size, h // self.patch_size, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
                for out in outputs
            ]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)

    @staticmethod
    def _resize_pyramid(outs: List[torch.Tensor]) -> List[torch.Tensor]:
        outs[0] = F.interpolate(outs[0], scale_factor=4, mode="bilinear", align_corners=False)
        outs[1] = F.interpolate(outs[1], scale_factor=2, mode="bilinear", align_corners=False)
        outs[3] = F.interpolate(outs[3], scale_factor=0.5, mode="bilinear", align_corners=False)
        return outs

    def forward(self, *args, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        if isinstance(ret[0], torch.Tensor):
            return self._resize_pyramid(ret)
        ret[0] = self._resize_pyramid(ret[0])
        return ret
