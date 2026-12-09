/*
 * Mixed-precision multi-scale deformable attention CUDA operator.
 *
 * Derived from MMCV 2.2.0 and Deformable DETR under Apache License 2.0.
 * Copyright (c) 2020 SenseTime. Copyright (c) OpenMMLab.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kForwardThreads = 256;
constexpr int kMaxBackwardThreads = 1024;

#define CHECK_CUDA(tensor) \
  TORCH_CHECK((tensor).is_cuda(), #tensor " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(tensor) \
  TORCH_CHECK((tensor).is_contiguous(), #tensor " must be contiguous")

struct MetadataValidationCache {
  at::Tensor spatial_shapes;
  at::Tensor level_start_index;
  int64_t spatial_size = -1;
  int64_t spatial_shapes_version = -1;
  int64_t level_start_index_version = -1;
};

thread_local MetadataValidationCache metadata_cache;

void validate_layout_metadata(const at::Tensor& spatial_shapes,
                              const at::Tensor& level_start_index,
                              int64_t spatial_size) {
  const bool cacheable = !spatial_shapes.is_inference() &&
                         !level_start_index.is_inference();
  const int64_t shapes_version = cacheable ? spatial_shapes._version() : -1;
  const int64_t starts_version =
      cacheable ? level_start_index._version() : -1;
  if (cacheable && metadata_cache.spatial_shapes.defined() &&
      metadata_cache.spatial_shapes.is_same(spatial_shapes) &&
      metadata_cache.level_start_index.is_same(level_start_index) &&
      metadata_cache.spatial_size == spatial_size &&
      metadata_cache.spatial_shapes_version == shapes_version &&
      metadata_cache.level_start_index_version == starts_version) {
    return;
  }

  auto packed_metadata =
      at::cat({spatial_shapes.reshape({-1}), level_start_index}, 0).cpu();
  const int64_t* metadata = packed_metadata.data_ptr<int64_t>();
  const int64_t levels = spatial_shapes.size(0);
  const int64_t* starts = metadata + levels * 2;
  int64_t covered_spatial_size = 0;
  for (int64_t level = 0; level < levels; ++level) {
    const int64_t height = metadata[level * 2];
    const int64_t width = metadata[level * 2 + 1];
    TORCH_CHECK(height > 0 && width > 0,
                "every spatial_shapes entry must have positive H and W; "
                "level ", level, " is (", height, ", ", width, ")");
    TORCH_CHECK(starts[level] == covered_spatial_size,
                "level_start_index must equal exact zero-based prefix sums; "
                "level ", level, " expected ", covered_spatial_size,
                " but got ", starts[level]);
    TORCH_CHECK(height <= std::numeric_limits<int64_t>::max() / width,
                "spatial_shapes area overflows int64 at level ", level);
    const int64_t area = height * width;
    TORCH_CHECK(covered_spatial_size <=
                    std::numeric_limits<int64_t>::max() - area,
                "sum(H * W) over spatial_shapes overflows int64");
    covered_spatial_size += area;
  }
  TORCH_CHECK(covered_spatial_size == spatial_size,
              "sum(H * W) over spatial_shapes must equal value spatial size "
              "S; got ", covered_spatial_size, " and ", spatial_size);

  if (cacheable) {
    metadata_cache.spatial_shapes = spatial_shapes;
    metadata_cache.level_start_index = level_start_index;
    metadata_cache.spatial_size = spatial_size;
    metadata_cache.spatial_shapes_version = shapes_version;
    metadata_cache.level_start_index_version = starts_version;
  }
}

void validate_common(const at::Tensor& value,
                     const at::Tensor& spatial_shapes,
                     const at::Tensor& level_start_index,
                     const at::Tensor& sampling_locations,
                     const at::Tensor& attention_weights,
                     int64_t im2col_step) {
  CHECK_CUDA(value);
  CHECK_CUDA(spatial_shapes);
  CHECK_CUDA(level_start_index);
  CHECK_CUDA(sampling_locations);
  CHECK_CUDA(attention_weights);
  CHECK_CONTIGUOUS(value);
  CHECK_CONTIGUOUS(spatial_shapes);
  CHECK_CONTIGUOUS(level_start_index);
  CHECK_CONTIGUOUS(sampling_locations);
  CHECK_CONTIGUOUS(attention_weights);
  TORCH_CHECK(value.device() == spatial_shapes.device() &&
                  value.device() == level_start_index.device() &&
                  value.device() == sampling_locations.device() &&
                  value.device() == attention_weights.device(),
              "all inputs must share one CUDA device");
  TORCH_CHECK(value.scalar_type() == at::kFloat ||
                  value.scalar_type() == at::kHalf ||
                  value.scalar_type() == at::kBFloat16,
              "value must be FP32, FP16, or BF16");
  TORCH_CHECK(sampling_locations.scalar_type() == at::kFloat,
              "sampling_locations must be FP32");
  TORCH_CHECK(attention_weights.scalar_type() == at::kFloat,
              "attention_weights must be FP32");
  TORCH_CHECK(spatial_shapes.scalar_type() == at::kLong,
              "spatial_shapes must be int64");
  TORCH_CHECK(level_start_index.scalar_type() == at::kLong,
              "level_start_index must be int64");
  TORCH_CHECK(value.dim() == 4,
              "value must have shape [B, S, heads, channels]");
  TORCH_CHECK(spatial_shapes.dim() == 2 && spatial_shapes.size(1) == 2,
              "spatial_shapes must have shape [levels, 2]");
  TORCH_CHECK(level_start_index.dim() == 1 &&
                  level_start_index.size(0) == spatial_shapes.size(0),
              "level_start_index must have one entry per level");
  TORCH_CHECK(sampling_locations.dim() == 6 &&
                  sampling_locations.size(5) == 2,
              "sampling_locations must have shape [B, Q, heads, levels, points, 2]");
  TORCH_CHECK(attention_weights.dim() == 5,
              "attention_weights must have shape [B, Q, heads, levels, points]");
  TORCH_CHECK(value.size(0) == sampling_locations.size(0) &&
                  value.size(0) == attention_weights.size(0),
              "batch dimensions disagree");
  TORCH_CHECK(value.size(2) == sampling_locations.size(2) &&
                  value.size(2) == attention_weights.size(2),
              "head dimensions disagree");
  TORCH_CHECK(spatial_shapes.size(0) == sampling_locations.size(3) &&
                  spatial_shapes.size(0) == attention_weights.size(3),
              "level dimensions disagree");
  TORCH_CHECK(sampling_locations.size(1) == attention_weights.size(1) &&
                  sampling_locations.size(4) == attention_weights.size(4),
              "query/point dimensions disagree");
  validate_layout_metadata(spatial_shapes, level_start_index, value.size(1));
  TORCH_CHECK(im2col_step > 0, "im2col_step must be positive");
  const int64_t batch_step = std::min(value.size(0), im2col_step);
  TORCH_CHECK(value.size(0) % batch_step == 0,
              "batch must be divisible by min(batch, im2col_step)");
  if (value.scalar_type() == at::kBFloat16) {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(properties->major >= 8,
                "BF16 value input requires CUDA compute capability >= 8.0");
  }
}

template <typename value_t>
__device__ __forceinline__ float load_value(const value_t* address) {
  return static_cast<float>(*address);
}

template <typename value_t>
__device__ __forceinline__ float bilinear_value(
    const value_t* bottom_data, int height, int width, int heads, int channels,
    float h, float w, int head, int channel) {
  const int h_low = static_cast<int>(floorf(h));
  const int w_low = static_cast<int>(floorf(w));
  const int h_high = h_low + 1;
  const int w_high = w_low + 1;
  const float lh = h - static_cast<float>(h_low);
  const float lw = w - static_cast<float>(w_low);
  const float hh = 1.0f - lh;
  const float hw = 1.0f - lw;
  const int width_stride = heads * channels;
  const int height_stride = width * width_stride;
  const int base = head * channels + channel;
  float result = 0.0f;
  if (h_low >= 0 && w_low >= 0) {
    result += hh * hw *
              load_value(bottom_data + h_low * height_stride +
                         w_low * width_stride + base);
  }
  if (h_low >= 0 && w_high < width) {
    result += hh * lw *
              load_value(bottom_data + h_low * height_stride +
                         w_high * width_stride + base);
  }
  if (h_high < height && w_low >= 0) {
    result += lh * hw *
              load_value(bottom_data + h_high * height_stride +
                         w_low * width_stride + base);
  }
  if (h_high < height && w_high < width) {
    result += lh * lw *
              load_value(bottom_data + h_high * height_stride +
                         w_high * width_stride + base);
  }
  return result;
}

template <typename value_t>
__global__ void forward_kernel(
    int64_t count, const value_t* value, const int64_t* spatial_shapes,
    const int64_t* level_start_index, const float* sampling_locations,
    const float* attention_weights, int spatial_size, int heads, int channels,
    int levels, int queries, int points, value_t* output) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    int64_t flat_idx = index;
    const int channel = flat_idx % channels;
    flat_idx /= channels;
    const int head = flat_idx % heads;
    flat_idx /= heads;
    const int query = flat_idx % queries;
    const int batch = flat_idx / queries;
    const int64_t sample_base =
        (((static_cast<int64_t>(batch) * queries + query) * heads + head) *
         levels * points);
    const int64_t value_batch_base =
        static_cast<int64_t>(batch) * spatial_size * heads * channels;
    float accumulated = 0.0f;
    for (int level = 0; level < levels; ++level) {
      const int height = static_cast<int>(spatial_shapes[level * 2]);
      const int width = static_cast<int>(spatial_shapes[level * 2 + 1]);
      const value_t* level_value =
          value + value_batch_base +
          level_start_index[level] * heads * channels;
      for (int point = 0; point < points; ++point) {
        const int64_t sample = sample_base + level * points + point;
        const float location_w = sampling_locations[sample * 2];
        const float location_h = sampling_locations[sample * 2 + 1];
        const float h = location_h * height - 0.5f;
        const float w = location_w * width - 0.5f;
        if (h > -1.0f && w > -1.0f && h < height && w < width) {
          accumulated +=
              bilinear_value(level_value, height, width, heads, channels, h,
                             w, head, channel) *
              attention_weights[sample];
        }
      }
    }
    output[index] = static_cast<value_t>(accumulated);
  }
}

template <typename value_t>
__device__ __forceinline__ void bilinear_backward(
    const value_t* bottom_data, int height, int width, int heads, int channels,
    float h, float w, int head, int channel, float top_grad,
    float attention_weight, float* grad_value, float& grad_location_w,
    float& grad_location_h, float& grad_attention) {
  const int h_low = static_cast<int>(floorf(h));
  const int w_low = static_cast<int>(floorf(w));
  const int h_high = h_low + 1;
  const int w_high = w_low + 1;
  const float lh = h - static_cast<float>(h_low);
  const float lw = w - static_cast<float>(w_low);
  const float hh = 1.0f - lh;
  const float hw = 1.0f - lw;
  const float top_grad_value = top_grad * attention_weight;
  const int width_stride = heads * channels;
  const int height_stride = width * width_stride;
  const int base = head * channels + channel;
  float value_1 = 0.0f;
  float value_2 = 0.0f;
  float value_3 = 0.0f;
  float value_4 = 0.0f;
  float grad_h_weight = 0.0f;
  float grad_w_weight = 0.0f;
  if (h_low >= 0 && w_low >= 0) {
    const int offset = h_low * height_stride + w_low * width_stride + base;
    value_1 = load_value(bottom_data + offset);
    grad_h_weight -= hw * value_1;
    grad_w_weight -= hh * value_1;
    atomicAdd(grad_value + offset, hh * hw * top_grad_value);
  }
  if (h_low >= 0 && w_high < width) {
    const int offset = h_low * height_stride + w_high * width_stride + base;
    value_2 = load_value(bottom_data + offset);
    grad_h_weight -= lw * value_2;
    grad_w_weight += hh * value_2;
    atomicAdd(grad_value + offset, hh * lw * top_grad_value);
  }
  if (h_high < height && w_low >= 0) {
    const int offset = h_high * height_stride + w_low * width_stride + base;
    value_3 = load_value(bottom_data + offset);
    grad_h_weight += hw * value_3;
    grad_w_weight -= lh * value_3;
    atomicAdd(grad_value + offset, lh * hw * top_grad_value);
  }
  if (h_high < height && w_high < width) {
    const int offset = h_high * height_stride + w_high * width_stride + base;
    value_4 = load_value(bottom_data + offset);
    grad_h_weight += lw * value_4;
    grad_w_weight += lh * value_4;
    atomicAdd(grad_value + offset, lh * lw * top_grad_value);
  }
  const float interpolated = hh * hw * value_1 + hh * lw * value_2 +
                             lh * hw * value_3 + lh * lw * value_4;
  grad_attention += top_grad * interpolated;
  grad_location_w += width * grad_w_weight * top_grad_value;
  grad_location_h += height * grad_h_weight * top_grad_value;
}

template <typename value_t>
__global__ void backward_kernel(
    int64_t blocks_count, const value_t* grad_output, const value_t* value,
    const int64_t* spatial_shapes, const int64_t* level_start_index,
    const float* sampling_locations, const float* attention_weights,
    int spatial_size, int heads, int channels, int levels, int queries,
    int points, float* grad_value, float* grad_sampling_locations,
    float* grad_attention_weights) {
  extern __shared__ float shared[];
  float* shared_location_w = shared;
  float* shared_location_h = shared + blockDim.x;
  float* shared_attention = shared + blockDim.x * 2;
  for (int64_t block_idx = blockIdx.x; block_idx < blocks_count;
       block_idx += gridDim.x) {
    int64_t flat_idx = block_idx;
    const int head = flat_idx % heads;
    flat_idx /= heads;
    const int query = flat_idx % queries;
    const int batch = flat_idx / queries;
    const int64_t sample_base =
        (((static_cast<int64_t>(batch) * queries + query) * heads + head) *
         levels * points);
    const int64_t output_base =
        ((static_cast<int64_t>(batch) * queries + query) * heads + head) *
        channels;
    const int64_t value_batch_base =
        static_cast<int64_t>(batch) * spatial_size * heads * channels;
    for (int level = 0; level < levels; ++level) {
      const int height = static_cast<int>(spatial_shapes[level * 2]);
      const int width = static_cast<int>(spatial_shapes[level * 2 + 1]);
      const int64_t level_offset =
          level_start_index[level] * heads * channels;
      const value_t* level_value = value + value_batch_base + level_offset;
      float* level_grad_value =
          grad_value + value_batch_base + level_offset;
      for (int point = 0; point < points; ++point) {
        const int64_t sample = sample_base + level * points + point;
        const float location_w = sampling_locations[sample * 2];
        const float location_h = sampling_locations[sample * 2 + 1];
        const float h = location_h * height - 0.5f;
        const float w = location_w * width - 0.5f;
        float local_location_w = 0.0f;
        float local_location_h = 0.0f;
        float local_attention = 0.0f;
        if (h > -1.0f && w > -1.0f && h < height && w < width) {
          for (int channel = threadIdx.x; channel < channels;
               channel += blockDim.x) {
            bilinear_backward(
                level_value, height, width, heads, channels, h, w, head,
                channel, load_value(grad_output + output_base + channel),
                attention_weights[sample], level_grad_value, local_location_w,
                local_location_h, local_attention);
          }
        }
        shared_location_w[threadIdx.x] = local_location_w;
        shared_location_h[threadIdx.x] = local_location_h;
        shared_attention[threadIdx.x] = local_attention;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
          if (threadIdx.x < stride) {
            shared_location_w[threadIdx.x] +=
                shared_location_w[threadIdx.x + stride];
            shared_location_h[threadIdx.x] +=
                shared_location_h[threadIdx.x + stride];
            shared_attention[threadIdx.x] +=
                shared_attention[threadIdx.x + stride];
          }
          __syncthreads();
        }
        if (threadIdx.x == 0) {
          grad_sampling_locations[sample * 2] = shared_location_w[0];
          grad_sampling_locations[sample * 2 + 1] = shared_location_h[0];
          grad_attention_weights[sample] = shared_attention[0];
        }
        __syncthreads();
      }
    }
  }
}

int backward_threads(int channels) {
  int threads = 32;
  while (threads < channels && threads < kMaxBackwardThreads) {
    threads <<= 1;
  }
  return std::min(threads, kMaxBackwardThreads);
}

int launch_blocks(int64_t work_items, int threads) {
  const int64_t required = (work_items + threads - 1) / threads;
  return static_cast<int>(std::min<int64_t>(required, 65535));
}

}  // namespace

at::Tensor ms_deform_attn_forward_cuda(
    const at::Tensor& value, const at::Tensor& spatial_shapes,
    const at::Tensor& level_start_index, const at::Tensor& sampling_locations,
    const at::Tensor& attention_weights, int64_t im2col_step) {
  CHECK_CUDA(value);
  c10::cuda::CUDAGuard device_guard(value.device());
  validate_common(value, spatial_shapes, level_start_index, sampling_locations,
                  attention_weights, im2col_step);
  const int batch = static_cast<int>(value.size(0));
  const int spatial_size = static_cast<int>(value.size(1));
  const int heads = static_cast<int>(value.size(2));
  const int channels = static_cast<int>(value.size(3));
  const int levels = static_cast<int>(spatial_shapes.size(0));
  const int queries = static_cast<int>(sampling_locations.size(1));
  const int points = static_cast<int>(sampling_locations.size(4));
  auto output = at::zeros({batch, queries, heads * channels}, value.options());
  const int64_t count =
      static_cast<int64_t>(batch) * queries * heads * channels;
  const int blocks = launch_blocks(count, kForwardThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_SWITCH(
      value.scalar_type(), "t2g_ms_deform_attn_forward",
      AT_DISPATCH_CASE(at::ScalarType::Float, [&] {
        forward_kernel<scalar_t><<<blocks, kForwardThreads, 0, stream>>>(
            count, value.data_ptr<scalar_t>(),
            spatial_shapes.data_ptr<int64_t>(),
            level_start_index.data_ptr<int64_t>(),
            sampling_locations.data_ptr<float>(),
            attention_weights.data_ptr<float>(), spatial_size, heads, channels,
            levels, queries, points, output.data_ptr<scalar_t>());
      }) AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
        forward_kernel<scalar_t><<<blocks, kForwardThreads, 0, stream>>>(
            count, value.data_ptr<scalar_t>(),
            spatial_shapes.data_ptr<int64_t>(),
            level_start_index.data_ptr<int64_t>(),
            sampling_locations.data_ptr<float>(),
            attention_weights.data_ptr<float>(), spatial_size, heads, channels,
            levels, queries, points, output.data_ptr<scalar_t>());
      }) AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
        forward_kernel<scalar_t><<<blocks, kForwardThreads, 0, stream>>>(
            count, value.data_ptr<scalar_t>(),
            spatial_shapes.data_ptr<int64_t>(),
            level_start_index.data_ptr<int64_t>(),
            sampling_locations.data_ptr<float>(),
            attention_weights.data_ptr<float>(), spatial_size, heads, channels,
            levels, queries, points, output.data_ptr<scalar_t>());
      }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::vector<at::Tensor> ms_deform_attn_backward_cuda(
    const at::Tensor& value, const at::Tensor& spatial_shapes,
    const at::Tensor& level_start_index, const at::Tensor& sampling_locations,
    const at::Tensor& attention_weights, const at::Tensor& grad_output,
    int64_t im2col_step) {
  CHECK_CUDA(value);
  c10::cuda::CUDAGuard device_guard(value.device());
  validate_common(value, spatial_shapes, level_start_index, sampling_locations,
                  attention_weights, im2col_step);
  CHECK_CUDA(grad_output);
  CHECK_CONTIGUOUS(grad_output);
  TORCH_CHECK(grad_output.device() == value.device(),
              "grad_output must share value's CUDA device");
  TORCH_CHECK(grad_output.scalar_type() == value.scalar_type(),
              "grad_output dtype must equal value dtype");
  const int batch = static_cast<int>(value.size(0));
  const int spatial_size = static_cast<int>(value.size(1));
  const int heads = static_cast<int>(value.size(2));
  const int channels = static_cast<int>(value.size(3));
  const int levels = static_cast<int>(spatial_shapes.size(0));
  const int queries = static_cast<int>(sampling_locations.size(1));
  const int points = static_cast<int>(sampling_locations.size(4));
  TORCH_CHECK(grad_output.sizes() ==
                  at::IntArrayRef({batch, queries, heads * channels}),
              "grad_output shape is inconsistent with forward output");
  auto float_options = value.options().dtype(at::kFloat);
  auto grad_value_fp32 = at::zeros(value.sizes(), float_options);
  auto grad_sampling_locations =
      at::zeros(sampling_locations.sizes(), float_options);
  auto grad_attention_weights =
      at::zeros(attention_weights.sizes(), float_options);
  const int64_t block_items =
      static_cast<int64_t>(batch) * queries * heads;
  const int threads = backward_threads(channels);
  const int blocks = launch_blocks(block_items, 1);
  const size_t shared_bytes = static_cast<size_t>(threads) * 3 * sizeof(float);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_SWITCH(
      value.scalar_type(), "t2g_ms_deform_attn_backward",
      AT_DISPATCH_CASE(at::ScalarType::Float, [&] {
        backward_kernel<scalar_t><<<blocks, threads, shared_bytes, stream>>>(
            block_items, grad_output.data_ptr<scalar_t>(),
            value.data_ptr<scalar_t>(), spatial_shapes.data_ptr<int64_t>(),
            level_start_index.data_ptr<int64_t>(),
            sampling_locations.data_ptr<float>(),
            attention_weights.data_ptr<float>(), spatial_size, heads, channels,
            levels, queries, points, grad_value_fp32.data_ptr<float>(),
            grad_sampling_locations.data_ptr<float>(),
            grad_attention_weights.data_ptr<float>());
      }) AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
        backward_kernel<scalar_t><<<blocks, threads, shared_bytes, stream>>>(
            block_items, grad_output.data_ptr<scalar_t>(),
            value.data_ptr<scalar_t>(), spatial_shapes.data_ptr<int64_t>(),
            level_start_index.data_ptr<int64_t>(),
            sampling_locations.data_ptr<float>(),
            attention_weights.data_ptr<float>(), spatial_size, heads, channels,
            levels, queries, points, grad_value_fp32.data_ptr<float>(),
            grad_sampling_locations.data_ptr<float>(),
            grad_attention_weights.data_ptr<float>());
      }) AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
        backward_kernel<scalar_t><<<blocks, threads, shared_bytes, stream>>>(
            block_items, grad_output.data_ptr<scalar_t>(),
            value.data_ptr<scalar_t>(), spatial_shapes.data_ptr<int64_t>(),
            level_start_index.data_ptr<int64_t>(),
            sampling_locations.data_ptr<float>(),
            attention_weights.data_ptr<float>(), spatial_size, heads, channels,
            levels, queries, points, grad_value_fp32.data_ptr<float>(),
            grad_sampling_locations.data_ptr<float>(),
            grad_attention_weights.data_ptr<float>());
      }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto grad_value = value.scalar_type() == at::kFloat
                        ? grad_value_fp32
                        : grad_value_fp32.to(value.scalar_type());
  return {grad_value, grad_sampling_locations, grad_attention_weights};
}
