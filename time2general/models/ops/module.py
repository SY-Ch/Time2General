import torch
from mmcv.ops import MultiScaleDeformableAttention
from torch import Tensor, nn

from .functional import ms_deform_attn


class BF16MultiScaleDeformableAttention(MultiScaleDeformableAttention):
    """MultiScaleDeformableAttention supporting BF16/FP16 values with FP32 sampling coordinates."""

    @classmethod
    def from_mmcv(cls, module: MultiScaleDeformableAttention) -> "BF16MultiScaleDeformableAttention":
        replaced = cls(
            embed_dims=module.embed_dims,
            num_heads=module.num_heads,
            num_levels=module.num_levels,
            num_points=module.num_points,
            im2col_step=module.im2col_step,
            dropout=module.dropout.p,
            batch_first=module.batch_first,
            value_proj_ratio=module.value_proj.out_features / module.embed_dims,
        )
        replaced.load_state_dict(module.state_dict())
        return replaced.to(module.value_proj.weight.device)

    def forward(
        self,
        query: Tensor,
        key: Tensor = None,
        value: Tensor = None,
        identity: Tensor = None,
        query_pos: Tensor = None,
        key_padding_mask: Tensor = None,
        reference_points: Tensor = None,
        spatial_shapes: Tensor = None,
        level_start_index: Tensor = None,
        **kwargs,
    ) -> Tensor:
        if value is None:
            value = query
        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos.to(query.dtype)
        if not self.batch_first:
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)
        batch_size, num_queries, _ = query.shape
        spatial_len = value.shape[1]

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(batch_size, spatial_len, self.num_heads, -1)

        with torch.autocast("cuda", enabled=False):
            q_fp32 = query.float()
            offsets = self.sampling_offsets(q_fp32).view(
                batch_size, num_queries, self.num_heads, self.num_levels, self.num_points, 2
            )
            weights = self.attention_weights(q_fp32).view(
                batch_size, num_queries, self.num_heads, self.num_levels * self.num_points
            )
            weights = weights.softmax(-1).view(
                batch_size, num_queries, self.num_heads, self.num_levels, self.num_points
            )
            ref = reference_points.float()
            if ref.shape[-1] == 2:
                normalizer = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1).float()
                locations = ref[:, :, None, :, None, :] + offsets / normalizer[None, None, None, :, None, :]
            elif ref.shape[-1] == 4:
                locations = (
                    ref[:, :, None, :, None, :2]
                    + offsets / self.num_points * ref[:, :, None, :, None, 2:] * 0.5
                )
            else:
                raise ValueError(f"Expected reference_points last dim in (2, 4), got {ref.shape[-1]}")

        output = ms_deform_attn(value, spatial_shapes, level_start_index, locations, weights, self.im2col_step)
        output = self.output_proj(output)
        if not self.batch_first:
            output = output.permute(1, 0, 2)
        return self.dropout(output) + identity.to(output.dtype)


def replace_deformable_attention(model: nn.Module) -> int:
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is MultiScaleDeformableAttention:
                setattr(parent, name, BF16MultiScaleDeformableAttention.from_mmcv(child))
                count += 1
    return count
