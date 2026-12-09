// Mixed-precision multi-scale deformable attention (derived from MMCV / Deformable DETR, Apache 2.0).
#include <torch/extension.h>

#include <vector>

at::Tensor ms_deform_attn_forward_cuda(
    const at::Tensor& value, const at::Tensor& spatial_shapes,
    const at::Tensor& level_start_index, const at::Tensor& sampling_locations,
    const at::Tensor& attention_weights, int64_t im2col_step);

std::vector<at::Tensor> ms_deform_attn_backward_cuda(
    const at::Tensor& value, const at::Tensor& spatial_shapes,
    const at::Tensor& level_start_index, const at::Tensor& sampling_locations,
    const at::Tensor& attention_weights, const at::Tensor& grad_output,
    int64_t im2col_step);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward", &ms_deform_attn_forward_cuda, "MSDeformAttn forward (CUDA, bf16/fp16/fp32 values)");
  module.def("backward", &ms_deform_attn_backward_cuda, "MSDeformAttn backward (CUDA)");
}
