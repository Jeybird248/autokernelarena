/*
 * Fused Attention CUDA kernel — baseline implementation
 *
 * Computes: output = softmax(Q @ K^T / sqrt(d)) @ V
 * with causal masking support.
 *
 * This is a simplified single-head, non-flash implementation.
 * The agent should optimize toward flash-attention-style tiling.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <float.h>

// ─── Naive attention kernel ──────────────────────────────────────────────────
// Each block handles one (batch, head, query_pos) row.
// This is intentionally simple to give the agent room to optimize.

template <typename scalar_t>
__global__ void attention_kernel(
    const scalar_t* __restrict__ Q,    // [B, H, N, D]
    const scalar_t* __restrict__ K,    // [B, H, N, D]
    const scalar_t* __restrict__ V,    // [B, H, N, D]
    scalar_t* __restrict__ output,     // [B, H, N, D]
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int q_pos = blockIdx.z;

    int BH_stride = seq_len * head_dim;
    int base_q = (b * gridDim.y + h) * BH_stride + q_pos * head_dim;

    // Step 1: compute attention scores for this query position
    // score[j] = Q[q_pos] . K[j] * scale
    extern __shared__ float smem[];
    float* scores = smem;  // [seq_len]

    float max_score = -FLT_MAX;
    for (int j = threadIdx.x; j < seq_len; j += blockDim.x) {
        if (causal && j > q_pos) {
            scores[j] = -FLT_MAX;
        } else {
            float dot = 0.0f;
            int base_k = (b * gridDim.y + h) * BH_stride + j * head_dim;

            // Vectorized dot product computation
            for (int d = 0; d < head_dim; d += 4) {
                if (d + 3 < head_dim) {
                    // Process 4 elements at once when possible
                    float4 q_vec = *reinterpret_cast<const float4*>(&Q[base_q + d]);
                    float4 k_vec = *reinterpret_cast<const float4*>(&K[base_k + d]);
                    dot += q_vec.x * k_vec.x + q_vec.y * k_vec.y +
                           q_vec.z * k_vec.z + q_vec.w * k_vec.w;
                } else {
                    // Handle remaining elements
                    for (int dd = d; dd < head_dim; dd++) {
                        dot += static_cast<float>(Q[base_q + dd]) *
                               static_cast<float>(K[base_k + dd]);
                    }
                    break;
                }
            }
            scores[j] = dot * scale;
        }
        max_score = fmaxf(max_score, scores[j]);
    }
    __syncthreads();

    // Optimized warp-level max reduction
    __shared__ float warp_maxes[32];
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    // Warp-level reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
    }

    // Store warp results
    if (lane == 0) warp_maxes[warp_id] = max_score;
    __syncthreads();

    // Final reduction across warps
    if (warp_id == 0) {
        max_score = (lane < (blockDim.x + warpSize - 1) / warpSize) ? warp_maxes[lane] : -FLT_MAX;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            max_score = fmaxf(max_score, __shfl_down_sync(0xffffffff, max_score, offset));
        }
    }

    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = max_score;
    __syncthreads();

    // Step 2: softmax
    float sum_exp = 0.0f;
    for (int j = threadIdx.x; j < seq_len; j += blockDim.x) {
        scores[j] = expf(scores[j] - s_max);
        sum_exp += scores[j];
    }
    __syncthreads();

    // Optimized warp-level sum reduction
    __shared__ float warp_sums[32];

    // Warp-level reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        sum_exp += __shfl_down_sync(0xffffffff, sum_exp, offset);
    }

    // Store warp results
    if (lane == 0) warp_sums[warp_id] = sum_exp;
    __syncthreads();

    // Final reduction across warps
    if (warp_id == 0) {
        sum_exp = (lane < (blockDim.x + warpSize - 1) / warpSize) ? warp_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            sum_exp += __shfl_down_sync(0xffffffff, sum_exp, offset);
        }
    }

    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = sum_exp;
    __syncthreads();

    float inv_sum = 1.0f / s_sum;
    for (int j = threadIdx.x; j < seq_len; j += blockDim.x) {
        scores[j] *= inv_sum;
    }
    __syncthreads();

    // Step 3: weighted sum of V
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            int base_v = (b * gridDim.y + h) * BH_stride + j * head_dim;
            acc += scores[j] * static_cast<float>(V[base_v + d]);
        }
        output[base_q + d] = static_cast<scalar_t>(acc);
    }
}

// ─── Host wrapper ────────────────────────────────────────────────────────────

torch::Tensor agent_attention(
    torch::Tensor Q,      // [batch, heads, seq_len, head_dim]
    torch::Tensor K,
    torch::Tensor V,
    bool causal
) {
    int batch = Q.size(0);
    int heads = Q.size(1);
    int seq_len = Q.size(2);
    int head_dim = Q.size(3);

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    auto output = torch::empty_like(Q);

    dim3 grid(batch, heads, seq_len);
    int threads = min(seq_len, 256);
    int smem_size = seq_len * sizeof(float);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        Q.scalar_type(), "attention", [&] {
            attention_kernel<scalar_t><<<grid, threads, smem_size>>>(
                Q.data_ptr<scalar_t>(),
                K.data_ptr<scalar_t>(),
                V.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                seq_len, head_dim, scale, causal
            );
        }
    );

    return output;
}
