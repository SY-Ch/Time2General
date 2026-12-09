from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import caffe2_xavier_init


class AsymmetricPatchMasker:
    """Sample training-only asymmetric RGB patch masks and feature smoothing weights."""

    def __init__(self, mask_prob: float = 0.5, num_blocks: int = 3, seed: int = 4242):
        self.mask_prob = float(mask_prob)
        self.num_blocks = int(num_blocks)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))

    def sample(
        self, batch_size: int, grid_h: int, grid_w: int, device: torch.device
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.mask_prob <= 0.0:
            return None, None
        active = torch.rand(batch_size, generator=self.generator) < self.mask_prob
        if not bool(active.any()):
            return None, None

        mask_grid = torch.zeros((batch_size, grid_h, grid_w), dtype=torch.bool)
        min_bh = max(1, grid_h // 8)
        max_bh = max(min_bh + 1, min(grid_h, max(2, grid_h // 3 + 1)))
        min_bw = max(1, grid_w // 8)
        max_bw = max(min_bw + 1, min(grid_w, max(2, grid_w // 3 + 1)))

        for b in range(batch_size):
            if not active[b]:
                continue
            for _ in range(self.num_blocks):
                bh = min(grid_h, int(torch.randint(min_bh, max_bh, (1,), generator=self.generator).item()))
                bw = min(grid_w, int(torch.randint(min_bw, max_bw, (1,), generator=self.generator).item()))
                top = int(torch.randint(0, max(1, grid_h - bh + 1), (1,), generator=self.generator).item())
                left = int(torch.randint(0, max(1, grid_w - bw + 1), (1,), generator=self.generator).item())
                mask_grid[b, top : top + bh, left : left + bw] = True

        alpha = (
            torch.empty((batch_size, 1, 1, 1), dtype=torch.float32).uniform_(
                0.25, 0.65, generator=self.generator
            )
            * active.float().view(batch_size, 1, 1, 1)
        )
        return (
            mask_grid.flatten(1).to(device=device, non_blocking=True),
            alpha.to(device=device, non_blocking=True),
        )


def apply_feature_smoothing(
    sem_feat: torch.Tensor,
    pyramid_feats: List[torch.Tensor],
    alpha: Optional[torch.Tensor],
    num_levels: Optional[int] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Attenuate high-frequency RGB decoder texture during training (Eq. 2)."""
    levels = pyramid_feats if num_levels is None else list(pyramid_feats[:num_levels])
    if alpha is None:
        return sem_feat, list(levels)

    sem_low = F.avg_pool2d(sem_feat, kernel_size=17, stride=1, padding=8, count_include_pad=False)
    sem_smoothed = (1.0 - alpha) * sem_feat + alpha * sem_low
    pyr_smoothed = [
        (1.0 - alpha) * feat
        + alpha * F.avg_pool2d(feat, kernel_size=5, stride=1, padding=2, count_include_pad=False)
        for feat in levels
    ]
    return sem_smoothed, pyr_smoothed


class GeometricTempering(nn.Module):
    """Gated dense geometric residual routing into stride-4 mask and multi-scale pyramid features."""

    def __init__(self, feat_channels: int = 256, num_levels: int = 3, enabled: bool = True):
        super().__init__()
        self.enabled = bool(enabled)
        self.num_levels = int(num_levels)

        self.input_norm = nn.GroupNorm(32, 256)
        self.geo_proj = nn.Sequential(
            nn.Conv2d(258, feat_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, feat_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels, kernel_size=1),
        )
        self.geo_gate = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels // 2, kernel_size=3, padding=1),
            nn.GroupNorm(16, feat_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_channels // 2, feat_channels, kernel_size=1),
        )
        self.res_scale = nn.Parameter(torch.zeros(1, feat_channels, 1, 1))
        self.pyramid_projs = nn.ModuleList(
            [nn.Conv2d(feat_channels, feat_channels, kernel_size=1) for _ in range(self.num_levels)]
        )

    def init_weights(self) -> None:
        nn.init.ones_(self.input_norm.weight)
        nn.init.zeros_(self.input_norm.bias)

        caffe2_xavier_init(self.geo_proj[0], bias=0)
        nn.init.ones_(self.geo_proj[1].weight)
        nn.init.zeros_(self.geo_proj[1].bias)
        caffe2_xavier_init(self.geo_proj[3], bias=0)

        caffe2_xavier_init(self.geo_gate[0], bias=0)
        nn.init.ones_(self.geo_gate[1].weight)
        nn.init.zeros_(self.geo_gate[1].bias)
        nn.init.zeros_(self.geo_gate[3].weight)
        nn.init.zeros_(self.geo_gate[3].bias)

        nn.init.zeros_(self.res_scale)
        for conv in self.pyramid_projs:
            caffe2_xavier_init(conv, bias=0)

    def project_geometry(
        self, geo_raw: torch.Tensor, d_sig: torch.Tensor, d_rel: torch.Tensor
    ) -> torch.Tensor:
        return self.geo_proj(torch.cat([self.input_norm(geo_raw), d_sig, d_rel], dim=1))

    def inject(
        self,
        sem_feat: torch.Tensor,
        decoder_inputs: List[torch.Tensor],
        pyramid_shapes: List[Tuple[int, int]],
        geo_raw: torch.Tensor,
        d_sig: torch.Tensor,
        d_rel: torch.Tensor,
        always_compute_geo_feat: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        geo_feat = (
            self.project_geometry(geo_raw, d_sig, d_rel)
            if (self.enabled or always_compute_geo_feat)
            else None
        )
        if not self.enabled:
            return sem_feat, decoder_inputs, geo_feat

        gate = torch.sigmoid(self.geo_gate(torch.cat([sem_feat, geo_feat], dim=1)))
        delta_geo = self.res_scale * (gate * geo_feat)
        mask_base = sem_feat + delta_geo

        fused_inputs = [
            di + self.pyramid_projs[i](F.adaptive_avg_pool2d(delta_geo, pyramid_shapes[i]))
            for i, di in enumerate(decoder_inputs)
        ]
        return mask_base, fused_inputs, geo_feat
