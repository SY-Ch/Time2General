from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov2 import DinoVisionTransformer

ENCODER_CONFIGS = {
    "vits": dict(embed_dim=384, depth=12, num_heads=6, features=64, out_channels=[48, 96, 192, 384]),
    "vitb": dict(embed_dim=768, depth=12, num_heads=12, features=128, out_channels=[96, 192, 384, 768]),
    "vitl": dict(embed_dim=1024, depth=24, num_heads=16, features=256, out_channels=[256, 512, 1024, 1024]),
    "vitg": dict(embed_dim=1536, depth=40, num_heads=24, features=384, out_channels=[1536, 1536, 1536, 1536]),
}


def _make_scratch(in_shape: Sequence[int], out_shape: int, groups: int = 1, expand: bool = False) -> nn.Module:
    scratch = nn.Module()
    s1 = out_shape
    s2 = out_shape * 2 if expand else out_shape
    s3 = out_shape * 4 if expand else out_shape
    scratch.layer1_rn = nn.Conv2d(in_shape[0], s1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], s2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], s3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        s4 = out_shape * 8 if expand else out_shape
        scratch.layer4_rn = nn.Conv2d(in_shape[3], s4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module, bn: bool):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.activation(x))
        if self.bn:
            out = self.bn1(out)
        out = self.conv2(self.activation(out))
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(
        self,
        features: int,
        activation: nn.Module,
        deconv: bool = False,
        bn: bool = False,
        expand: bool = False,
        align_corners: bool = True,
        size=None,
    ):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.expand = expand
        self.size = size
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

    def forward(self, *xs: torch.Tensor, size=None) -> torch.Tensor:
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)

        if size is None and self.size is None:
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": self.size}
        else:
            modifier = {"size": size}

        output = F.interpolate(output, **modifier, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(output)


def _make_fusion_block(features: int, use_bn: bool, size=None) -> FeatureFusionBlock:
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
    )


class DPTHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        features: int = 256,
        use_bn: bool = False,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        use_clstoken: bool = False,
    ):
        super().__init__()
        self.use_clstoken = use_clstoken
        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )
        if use_clstoken:
            self.readout_projects = nn.ModuleList(
                [nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(len(self.projects))]
            )

        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.stem_transpose = None
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, kernel_size=3, stride=1, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
            nn.ReLU(True),
            nn.Identity(),
        )

    def forward(self, out_features, patch_h: int, patch_w: int) -> torch.Tensor:
        out = []
        for i, x in enumerate(out_features):
            if self.use_clstoken:
                x, cls_token = x[0], x[1]
                readout = cls_token.unsqueeze(1).expand_as(x)
                x = self.readout_projects[i](torch.cat((x, readout), -1))
            else:
                x = x[0]
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.resize_layers[i](self.projects[i](x))
            out.append(x)

        l1 = self.scratch.layer1_rn(out[0])
        l2 = self.scratch.layer2_rn(out[1])
        l3 = self.scratch.layer3_rn(out[2])
        l4 = self.scratch.layer4_rn(out[3])

        p4 = self.scratch.refinenet4(l4, size=l3.shape[2:])
        p3 = self.scratch.refinenet3(p4, l3, size=l2.shape[2:])
        p2 = self.scratch.refinenet2(p3, l2, size=l1.shape[2:])
        p1 = self.scratch.refinenet1(p2, l1)

        out_map = self.scratch.output_conv1(p1)
        out_map = F.interpolate(out_map, (int(patch_h * 14), int(patch_w * 14)), mode="bilinear", align_corners=True)
        return self.scratch.output_conv2(out_map)


class DepthAnythingV2(nn.Module):
    INTERMEDIATE_LAYERS = {
        "vits": [2, 5, 8, 11],
        "vitb": [2, 5, 8, 11],
        "vitl": [4, 11, 17, 23],
        "vitg": [9, 19, 29, 39],
    }

    def __init__(
        self,
        encoder: str = "vitl",
        features: Optional[int] = None,
        out_channels: Optional[Sequence[int]] = None,
        use_bn: bool = False,
        use_clstoken: bool = False,
    ):
        super().__init__()
        spec = ENCODER_CONFIGS[encoder]
        features = spec["features"] if features is None else features
        out_channels = spec["out_channels"] if out_channels is None else list(out_channels)

        self.intermediate_layer_idx = self.INTERMEDIATE_LAYERS
        self.encoder = encoder
        self.pretrained = DinoVisionTransformer(
            img_size=512,
            patch_size=16,
            embed_dim=spec["embed_dim"],
            depth=spec["depth"],
            num_heads=spec["num_heads"],
            mlp_ratio=4.0,
            ffn_layer="mlp" if encoder != "vitg" else "swiglufused",
            init_values=1.0,
            block_chunks=0,
        )
        self.depth_head = DPTHead(
            self.pretrained.embed_dim,
            features=features,
            use_bn=use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
        )

    @torch.no_grad()
    def extract_geometry(
        self, depth_features: List[torch.Tensor], patch_h: int, patch_w: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return stride-4 DPT features G, log-compressed disparity d_sig, and relative disparity d_rel."""
        head = self.depth_head
        batch_size = depth_features[0].shape[0]
        layers = []
        for i, idx in enumerate(self.intermediate_layer_idx[self.encoder]):
            tok = self.pretrained.norm(depth_features[idx])[:, 1:]
            tok = tok.permute(0, 2, 1).reshape(batch_size, -1, patch_h, patch_w)
            layers.append(head.resize_layers[i](head.projects[i](tok)))

        s = head.scratch
        l1 = s.layer1_rn(layers[0])
        l2 = s.layer2_rn(layers[1])
        l3 = s.layer3_rn(layers[2])
        l4 = s.layer4_rn(layers[3])

        p4 = s.refinenet4(l4, size=l3.shape[2:])
        p3 = s.refinenet3(p4, l3, size=l2.shape[2:])
        p2 = s.refinenet2(p3, l2, size=l1.shape[2:])
        p1 = s.refinenet1(p2, l1)

        out = s.output_conv1(p1)
        out = F.interpolate(out, (int(patch_h * 14), int(patch_w * 14)), mode="bilinear", align_corners=True)
        out = F.relu(s.output_conv2[0](out), inplace=False)
        d_raw = s.output_conv2[2](out).float()

        target_hw = p2.shape[-2:]
        d_sig = F.adaptive_avg_pool2d(d_raw.asinh(), target_hw)
        d_pos = F.adaptive_avg_pool2d(F.relu(d_raw), target_hw)
        d_rel = d_pos / d_pos.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return p2.float(), d_sig, d_rel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patch_h = x.shape[-2] // self.pretrained.patch_size
        patch_w = x.shape[-1] // self.pretrained.patch_size
        features = self.pretrained.get_intermediate_layers(
            x, self.intermediate_layer_idx[self.encoder], return_class_token=True
        )
        return F.relu(self.depth_head(features, patch_h, patch_w)).squeeze(1)
