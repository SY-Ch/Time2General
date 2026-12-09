import importlib
from functools import lru_cache

import torch
from torch.autograd.function import Function, once_differentiable


@lru_cache(maxsize=1)
def _ext():
    try:
        return importlib.import_module(f"{__package__}._C")
    except ImportError as exc:
        raise RuntimeError(
            "Deformable attention CUDA extension is not built. Run:\n"
            "  python time2general/models/ops/setup.py build_ext --inplace"
        ) from exc


def extension_available() -> bool:
    try:
        _ext()
        return True
    except RuntimeError:
        return False


class MSDeformAttnFunction(Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=None)
    def forward(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        args = [
            t.contiguous()
            for t in (value, spatial_shapes, level_start_index, sampling_locations, attention_weights)
        ]
        output = _ext().forward(*args, im2col_step)
        ctx.im2col_step = im2col_step
        ctx.save_for_backward(*args)
        return output

    @staticmethod
    @once_differentiable
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        grad_value, grad_loc, grad_weight = _ext().backward(
            *ctx.saved_tensors, grad_output.contiguous(), ctx.im2col_step
        )
        return grad_value, None, None, grad_loc, grad_weight, None


def ms_deform_attn(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=64):
    return MSDeformAttnFunction.apply(
        value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step
    )
