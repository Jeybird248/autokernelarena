/*
 * Online Softmax CUDA kernel — baseline implementation
 *
 * Computes: softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
 * Uses the online algorithm (Milakov & Gimelshein, 2018) for numerical stability.
 *
 * Used in attention score normalization.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <float.h>

// ─── Kernel ──────────────────────────────────────────────────────────────────

template <typename scalar_t>
__global__ void softmax_kernel(
    const scalar_t* __restrict__ input,   // [rows, cols]
    scalar_t* __restrict__ output,        // [rows, cols]
    int cols
) {
    int row = blockIdx.x;
    const scalar_t* x = input + row * cols;
    scalar_t* o = output + row * cols;

    // Pass 1: find max (for numerical stability)
    float max_val = -FLT_MAX;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = static_cast<float>(x[i]);
        max_val = fmaxf(max_val, val);
    }

    // Warp reduction for max
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
    }

    __shared__ float shared_max[32];
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    if (lane == 0) shared_max[warp_id] = max_val;
    __syncthreads();

    if (warp_id == 0) {
        max_val = (lane < (blockDim.x + warpSize - 1) / warpSize) ? shared_max[lane] : -FLT_MAX;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
        }
    }

    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = max_val;
    __syncthreads();
    max_val = s_max;

    // Pass 2: compute exp and sum with vectorized access
    float sum_exp = 0.0f;
    for (int i = threadIdx.x * 4; i < cols; i += blockDim.x * 4) {
        if (i + 3 < cols) {
            // Vectorized load and processing
            float4 x_vec = *reinterpret_cast<const float4*>(&x[i]);
            sum_exp += expf(x_vec.x - max_val) + expf(x_vec.y - max_val) +
                      expf(x_vec.z - max_val) + expf(x_vec.w - max_val);
        } else {
            // Handle remaining elements
            for (int j = i; j < cols && j < i + 4; j++) {
                float val = static_cast<float>(x[j]);
                sum_exp += expf(val - max_val);
            }
        }
    }

    // Warp reduction for sum
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        sum_exp += __shfl_down_sync(0xffffffff, sum_exp, offset);
    }

    __shared__ float shared_sum[32];
    if (lane == 0) shared_sum[warp_id] = sum_exp;
    __syncthreads();

    if (warp_id == 0) {
        sum_exp = (lane < (blockDim.x + warpSize - 1) / warpSize) ? shared_sum[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            sum_exp += __shfl_down_sync(0xffffffff, sum_exp, offset);
        }
    }

    __shared__ float s_sum_inv;
    if (threadIdx.x == 0) s_sum_inv = 1.0f / sum_exp;
    __syncthreads();

    // Pass 3: normalize with vectorized operations
    for (int i = threadIdx.x * 4; i < cols; i += blockDim.x * 4) {
        if (i + 3 < cols) {
            // Vectorized load and processing
            float4 x_vec = *reinterpret_cast<const float4*>(&x[i]);

            float4 result;
            result.x = expf(x_vec.x - max_val) * s_sum_inv;
            result.y = expf(x_vec.y - max_val) * s_sum_inv;
            result.z = expf(x_vec.z - max_val) * s_sum_inv;
            result.w = expf(x_vec.w - max_val) * s_sum_inv;

            *reinterpret_cast<float4*>(&o[i]) = result;
        } else {
            // Handle remaining elements
            for (int j = i; j < cols && j < i + 4; j++) {
                float val = static_cast<float>(x[j]);
                o[j] = static_cast<scalar_t>(expf(val - max_val) * s_sum_inv);
            }
        }
    }
}

// ─── Host wrapper ────────────────────────────────────────────────────────────

torch::Tensor agent_softmax(torch::Tensor input, int dim) {
    // We only support softmax over the last dimension for now
    TORCH_CHECK(dim == -1 || dim == input.dim() - 1,
                "agent_softmax only supports dim=-1");

    auto flat = input.view({-1, input.size(-1)});
    auto output = torch::empty_like(flat);
    int rows = flat.size(0);
    int cols = flat.size(1);

    dim3 grid(rows);
    // Optimal block size to maximize occupancy and avoid register spilling
    int optimal_threads = min(cols, 512);  // Reduced from 1024 to improve occupancy
    // Use power-of-2 block sizes for better warp efficiency
    if (optimal_threads > 256) optimal_threads = 512;
    else if (optimal_threads > 128) optimal_threads = 256;
    else if (optimal_threads > 64) optimal_threads = 128;
    else optimal_threads = 64;

    dim3 block(optimal_threads);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        input.scalar_type(), "softmax", [&] {
            softmax_kernel<scalar_t><<<grid, block>>>(
                flat.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                cols
            );
        }
    );

    return output.view_as(input);
}
