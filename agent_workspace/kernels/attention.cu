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

// ─── Optimized flash-attention-style kernel ──────────────────────────────────
// Each block handles one (batch, head, query_pos) row with tiled computation.
// Optimized for memory efficiency and reduced shared memory usage.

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

    // Use smaller tile size for better memory efficiency
    const int TILE_SIZE = 128;
    extern __shared__ float smem[];
    float* tile_scores = smem;  // [TILE_SIZE]
    float* tile_K = smem + TILE_SIZE;  // [TILE_SIZE * head_dim] - cached K tile
    float* tile_V = smem + TILE_SIZE + TILE_SIZE * head_dim;  // [TILE_SIZE * head_dim]

    // Load Q into registers for this query position
    float q_reg[64];  // Assuming head_dim <= 64 for register optimization
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        if (d < head_dim) {
            q_reg[d] = static_cast<float>(Q[base_q + d]);
        }
    }
    __syncthreads();

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;
    float output_acc[64] = {0.0f};  // Accumulator for output

    // Process attention computation in tiles
    for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
        int tile_end = min(tile_start + TILE_SIZE, seq_len);
        int tile_size = tile_end - tile_start;

        // Load K and V tiles cooperatively
        for (int i = threadIdx.x; i < tile_size * head_dim; i += blockDim.x) {
            int local_j = i / head_dim;
            int d = i % head_dim;
            int global_j = tile_start + local_j;

            if (global_j < seq_len && d < head_dim) {
                int base_k = (b * gridDim.y + h) * BH_stride + global_j * head_dim;
                tile_K[local_j * head_dim + d] = static_cast<float>(K[base_k + d]);
                tile_V[local_j * head_dim + d] = static_cast<float>(V[base_k + d]);
            }
        }
        __syncthreads();

        // Compute scores for this tile
        float tile_max = -FLT_MAX;
        for (int j = threadIdx.x; j < tile_size; j += blockDim.x) {
            int global_j = tile_start + j;
            if (causal && global_j > q_pos) {
                tile_scores[j] = -FLT_MAX;
            } else {
                float dot = 0.0f;
                // Vectorized dot product using registers
                for (int d = 0; d < head_dim; d++) {
                    dot = __fmaf_rn(q_reg[d], tile_K[j * head_dim + d], dot);
                }
                tile_scores[j] = dot * scale;
            }
            tile_max = fmaxf(tile_max, tile_scores[j]);
        }
        __syncthreads();

        // Warp-level max reduction for tile
        __shared__ float warp_maxes[32];
        int lane = threadIdx.x % warpSize;
        int warp_id = threadIdx.x / warpSize;

        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffff, tile_max, offset));
        }

        if (lane == 0) warp_maxes[warp_id] = tile_max;
        __syncthreads();

        if (warp_id == 0) {
            tile_max = (lane < (blockDim.x + warpSize - 1) / warpSize) ? warp_maxes[lane] : -FLT_MAX;
            for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffff, tile_max, offset));
            }
        }
        __shared__ float s_tile_max;
        if (threadIdx.x == 0) s_tile_max = tile_max;
        __syncthreads();

        // Online softmax update: adjust previous running values
        float old_max = running_max;
        running_max = fmaxf(running_max, s_tile_max);
        float exp_diff = expf(old_max - running_max);
        running_sum *= exp_diff;

        // Scale previous output accumulator
        for (int d = 0; d < head_dim; d++) {
            output_acc[d] *= exp_diff;
        }

        // Compute tile softmax and accumulate
        float tile_sum = 0.0f;
        for (int j = threadIdx.x; j < tile_size; j += blockDim.x) {
            float exp_score = expf(tile_scores[j] - running_max);
            tile_scores[j] = exp_score;
            tile_sum += exp_score;
        }

        // Warp-level sum reduction
        __shared__ float warp_sums[32];
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            tile_sum += __shfl_down_sync(0xffffffff, tile_sum, offset);
        }

        if (lane == 0) warp_sums[warp_id] = tile_sum;
        __syncthreads();

        if (warp_id == 0) {
            tile_sum = (lane < (blockDim.x + warpSize - 1) / warpSize) ? warp_sums[lane] : 0.0f;
            for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
                tile_sum += __shfl_down_sync(0xffffffff, tile_sum, offset);
            }
        }
        __shared__ float s_tile_sum;
        if (threadIdx.x == 0) s_tile_sum = tile_sum;
        __syncthreads();

        running_sum += s_tile_sum;

        // Accumulate weighted values for this tile
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float acc = 0.0f;
            for (int j = 0; j < tile_size; j++) {
                acc += tile_scores[j] * tile_V[j * head_dim + d];
            }
            output_acc[d] += acc;
        }
        __syncthreads();
    }

    // Final normalization and output
    float inv_sum = 1.0f / running_sum;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        output[base_q + d] = static_cast<scalar_t>(output_acc[d] * inv_sum);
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
    // Reduced shared memory usage with tiling: scores + K_tile + V_tile
    const int TILE_SIZE = 128;
    int smem_size = TILE_SIZE * sizeof(float) + 2 * TILE_SIZE * head_dim * sizeof(float);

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
