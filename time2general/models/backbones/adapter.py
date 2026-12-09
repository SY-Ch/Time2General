from functools import reduce
import math
from operator import mul

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS
from torch import Tensor


@MODELS.register_module()
class CrossModalTokenAdapter(nn.Module):
    """Cross-modal token adapter coupling frozen RGB and depth ViT layers."""

    def __init__(
        self,
        num_layers: int,
        embed_dims: int,
        patch_size: int,
        query_dims: int = 256,
        token_length: int = 100,
        use_softmax: bool = True,
        link_token_to_query: bool = True,
        scale_init: float = 0.001,
        zero_mlp_delta_f: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.embed_dims = embed_dims
        self.patch_size = patch_size
        self.query_dims = query_dims
        self.token_length = token_length
        self.link_token_to_query = link_token_to_query
        self.scale_init = scale_init
        self.use_softmax = use_softmax
        self.zero_mlp_delta_f = zero_mlp_delta_f
        self._build_layers()

    def _build_layers(self) -> None:
        self.learnable_tokens = nn.Parameter(
            torch.empty([self.num_layers, self.token_length, self.embed_dims])
        )
        self.scale = nn.Parameter(torch.tensor(self.scale_init))
        self.mlp_token2feat = nn.Linear(self.embed_dims, self.embed_dims)
        self.mlp_delta_f = nn.Linear(self.embed_dims, self.embed_dims)

        bound = math.sqrt(
            6.0 / float(3 * reduce(mul, (self.patch_size, self.patch_size), 1) + self.embed_dims)
        )
        nn.init.uniform_(self.learnable_tokens.data, -bound, bound)
        nn.init.kaiming_uniform_(self.mlp_delta_f.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.mlp_token2feat.weight, a=math.sqrt(5))

        self.transform = nn.Linear(self.embed_dims, self.query_dims)
        self.merge = nn.Linear(self.query_dims * 3, self.query_dims)
        if self.zero_mlp_delta_f:
            del self.scale
            self.scale = 1.0
            nn.init.zeros_(self.mlp_delta_f.weight)
            nn.init.zeros_(self.mlp_delta_f.bias)

    def get_tokens(self, layer: int) -> Tensor:
        if layer == -1:
            return self.learnable_tokens
        return self.learnable_tokens[layer]

    def return_auto(self, feats):
        if not self.link_token_to_query:
            return feats
        tokens = self.transform(self.get_tokens(-1)).permute(1, 2, 0)
        tokens = torch.cat(
            [
                F.max_pool1d(tokens, kernel_size=self.num_layers),
                F.avg_pool1d(tokens, kernel_size=self.num_layers),
                tokens[:, :, -1].unsqueeze(-1),
            ],
            dim=-1,
        )
        queries = self.merge(tokens.flatten(-2, -1))
        return feats, queries

    def forward_delta_feat(self, feats: Tensor, tokens: Tensor, depth_features: Tensor) -> Tensor:
        attn = torch.einsum("nbc,mc->nbm", feats, tokens)
        depth_attn = torch.einsum("nbc,mc->nbm", depth_features, tokens)
        if self.use_softmax:
            inv_sqrt_d = self.embed_dims**-0.5
            attn = F.softmax(attn * inv_sqrt_d + depth_attn * inv_sqrt_d, dim=-1)
        delta_f = torch.einsum("nbm,mc->nbc", attn[:, :, 1:], self.mlp_token2feat(tokens[1:, :]))
        return self.mlp_delta_f(delta_f + feats)

    def forward(
        self,
        feats: Tensor,
        depth_features: Tensor,
        layer: int,
        batch_first: bool = False,
        has_cls_token: bool = True,
    ) -> Tensor:
        if batch_first:
            feats = feats.permute(1, 0, 2)
            depth_features = depth_features.permute(1, 0, 2)
        if has_cls_token:
            _, depth_features = torch.tensor_split(depth_features, [1], dim=0)
            cls_token, feats = torch.tensor_split(feats, [1], dim=0)

        delta_feat = self.forward_delta_feat(feats, self.get_tokens(layer), depth_features) * self.scale
        feats = feats + delta_feat

        if has_cls_token:
            feats = torch.cat([cls_token, feats], dim=0)
        if batch_first:
            feats = feats.permute(1, 0, 2)
        return feats


@MODELS.register_module()
class LoRACrossModalAdapter(CrossModalTokenAdapter):
    """Low-rank factorized cross-modal token adapter."""

    def __init__(self, lora_dim: int = 16, **kwargs) -> None:
        self.lora_dim = lora_dim
        super().__init__(**kwargs)

    def _build_layers(self) -> None:
        super()._build_layers()
        del self.learnable_tokens
        self.learnable_tokens_a = nn.Parameter(
            torch.empty([self.num_layers, self.token_length, self.lora_dim])
        )
        self.learnable_tokens_b = nn.Parameter(
            torch.empty([self.num_layers, self.lora_dim, self.embed_dims])
        )
        bound = math.sqrt(
            6.0
            / float(
                3 * reduce(mul, (self.patch_size, self.patch_size), 1)
                + (self.embed_dims * self.lora_dim) ** 0.5
            )
        )
        nn.init.uniform_(self.learnable_tokens_a.data, -bound, bound)
        nn.init.uniform_(self.learnable_tokens_b.data, -bound, bound)

    def get_tokens(self, layer: int) -> Tensor:
        if layer == -1:
            return self.learnable_tokens_a @ self.learnable_tokens_b
        return self.learnable_tokens_a[layer] @ self.learnable_tokens_b[layer]
