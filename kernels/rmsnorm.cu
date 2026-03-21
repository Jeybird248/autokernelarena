/*
 * RMSNorm CUDA kernel — baseline implementation
 *
 * Computes: output = (x / rms(x)) * weight
 * where rms(x) = sqrt(mean(x^2) + eps)
 *
 * Used in LLaMA-style models for layer normalization.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

// ─── Kernel ──────────────────────────────────────────────────────────────────

template <typename scalar_t>
__global__ void rmsnorm_kernel(
    const scalar_t* __restrict__ input,   // [batch, hidden]
    const scalar_t* __restrict__ weight,  // [hidden]
    scalar_t* __restrict__ output,        // [batch, hidden]
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    const scalar_t* x = input + row * hidden_size;
    scalar_t* o = output + row * hidden_size;

    // Step 1: compute sum of squares with vectorized loads
    float sum_sq = 0.0f;
    for (int i = threadIdx.x * 4; i < hidden_size; i += blockDim.x * 4) {
        if (i + 3 < hidden_size) {
            // Vectorized load of 4 elements
            float4 x_vec = *reinterpret_cast<const float4*>(&x[i]);
            sum_sq += x_vec.x * x_vec.x + x_vec.y * x_vec.y +
                     x_vec.z * x_vec.z + x_vec.w * x_vec.w;
        } else {
            // Handle remaining elements
            for (int j = i; j < hidden_size && j < i + 4; j++) {
                float val = static_cast<float>(x[j]);
                sum_sq += val * val;
            }
        }
    }

    // Warp-level reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    // Block-level reduction via shared memory
    __shared__ float shared[32];
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    if (lane == 0) shared[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (lane < (blockDim.x + warpSize - 1) / warpSize) ? shared[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
        }
    }

    // Broadcast the rms normalization factor
    __shared__ float s_rms_inv;
    if (threadIdx.x == 0) {
        s_rms_inv = rsqrtf(sum_sq / hidden_size + eps);
    }
    __syncthreads();

    // Step 2: normalize and scale with vectorized operations
    for (int i = threadIdx.x * 4; i < hidden_size; i += blockDim.x * 4) {
        if (i + 3 < hidden_size) {
            // Vectorized load and processing
            float4 x_vec = *reinterpret_cast<const float4*>(&x[i]);
            float4 w_vec = *reinterpret_cast<const float4*>(&weight[i]);

            float4 result;
            result.x = x_vec.x * s_rms_inv * w_vec.x;
            result.y = x_vec.y * s_rms_inv * w_vec.y;
            result.z = x_vec.z * s_rms_inv * w_vec.z;
            result.w = x_vec.w * s_rms_inv * w_vec.w;

            *reinterpret_cast<float4*>(&o[i]) = result;
        } else {
            // Handle remaining elements
            for (int j = i; j < hidden_size && j < i + 4; j++) {
                float val = static_cast<float>(x[j]);
                float w = static_cast<float>(weight[j]);
                o[j] = static_cast<scalar_t>(val * s_rms_inv * w);
            }
        }
    }
}

// ─── Host wrapper ────────────────────────────────────────────────────────────

torch::Tensor agent_rmsnorm(torch::Tensor input, torch::Tensor weight, double eps) {
    auto output = torch::empty_like(input);
    int batch = input.size(0);
    int hidden = input.size(1);

    dim3 grid(batch);
    dim3 block(min(hidden, 1024));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        input.scalar_type(), "rmsnorm", [&] {
            rmsnorm_kernel<scalar_t><<<grid, block>>>(
                input.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                hidden, static_cast<float>(eps)
            );
        }
    );

    return output;
}
