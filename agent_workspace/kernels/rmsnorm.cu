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
    int vec_size = hidden_size / 4;

    // Vectorized processing for aligned portions
    for (int i = threadIdx.x; i < vec_size; i += blockDim.x) {
        const float4* x_vec = reinterpret_cast<const float4*>(x);
        float4 vals = x_vec[i];
        sum_sq += vals.x * vals.x + vals.y * vals.y + vals.z * vals.z + vals.w * vals.w;
    }

    // Handle remaining elements
    for (int i = vec_size * 4 + threadIdx.x; i < hidden_size; i += blockDim.x) {
        float val = static_cast<float>(x[i]);
        sum_sq += val * val;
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
    for (int i = threadIdx.x; i < vec_size; i += blockDim.x) {
        const float4* x_vec = reinterpret_cast<const float4*>(x);
        const float4* w_vec = reinterpret_cast<const float4*>(weight);
        float4* o_vec = reinterpret_cast<float4*>(o);

        float4 vals = x_vec[i];
        float4 weights = w_vec[i];

        float4 result;
        result.x = vals.x * s_rms_inv * weights.x;
        result.y = vals.y * s_rms_inv * weights.y;
        result.z = vals.z * s_rms_inv * weights.z;
        result.w = vals.w * s_rms_inv * weights.w;

        o_vec[i] = result;
    }

    // Handle remaining elements
    for (int i = vec_size * 4 + threadIdx.x; i < hidden_size; i += blockDim.x) {
        float val = static_cast<float>(x[i]);
        float w = static_cast<float>(weight[i]);
        o[i] = static_cast<scalar_t>(val * s_rms_inv * w);
    }
}

// ─── Host wrapper ────────────────────────────────────────────────────────────

torch::Tensor agent_rmsnorm(torch::Tensor input, torch::Tensor weight, double eps) {
    auto output = torch::empty_like(input);
    int batch = input.size(0);
    int hidden = input.size(1);

    dim3 grid(batch);
    // Optimal block size to prevent register spilling and maximize occupancy
    int optimal_threads = min(hidden, 512);  // Reduced from 1024 to avoid register pressure
    // Use power-of-2 block sizes for better performance
    if (optimal_threads > 256) optimal_threads = 512;
    else if (optimal_threads > 128) optimal_threads = 256;
    else if (optimal_threads > 64) optimal_threads = 128;
    else optimal_threads = 64;

    dim3 block(optimal_threads);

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
