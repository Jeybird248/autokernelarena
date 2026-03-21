/*
 * Fused SwiGLU MLP CUDA kernel — baseline implementation
 *
 * Computes: output = silu(x @ gate_weight.T) * (x @ up_weight.T)
 * where silu(x) = x * sigmoid(x)
 *
 * Fuses the gate + up projections and activation into a single kernel
 * to reduce memory traffic.
 *
 * Used in LLaMA and Mistral MLP layers.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

// ─── Kernel ──────────────────────────────────────────────────────────────────

/*
 * Simple fused SwiGLU: each thread computes one output element.
 * gate_proj and up_proj are [intermediate_size, hidden_size], row-major.
 *
 * This is a naive implementation. The agent should optimize it
 * (tiling, shared memory, tensor cores, etc.)
 */
template <typename scalar_t>
__global__ void fused_swiglu_kernel(
    const scalar_t* __restrict__ input,        // [batch, hidden]
    const scalar_t* __restrict__ gate_weight,  // [intermediate, hidden]
    const scalar_t* __restrict__ up_weight,    // [intermediate, hidden]
    scalar_t* __restrict__ output,             // [batch, intermediate]
    int batch_size,
    int hidden_size,
    int intermediate_size
) {
    int row = blockIdx.x;  // batch dim
    int col = blockIdx.y * blockDim.x + threadIdx.x;  // intermediate dim

    if (row >= batch_size || col >= intermediate_size) return;

    const scalar_t* x = input + row * hidden_size;

    // Vectorized dot products for gate and up projections
    float gate_val = 0.0f;
    float up_val = 0.0f;

    // Process 4 elements at a time for better memory throughput
    for (int k = 0; k < hidden_size; k += 4) {
        if (k + 3 < hidden_size) {
            // Vectorized load of input
            float4 x_vec = *reinterpret_cast<const float4*>(&x[k]);

            // Vectorized loads of weights
            float4 gate_w = *reinterpret_cast<const float4*>(&gate_weight[col * hidden_size + k]);
            float4 up_w = *reinterpret_cast<const float4*>(&up_weight[col * hidden_size + k]);

            // Vectorized multiply-accumulate
            gate_val += x_vec.x * gate_w.x + x_vec.y * gate_w.y +
                       x_vec.z * gate_w.z + x_vec.w * gate_w.w;
            up_val += x_vec.x * up_w.x + x_vec.y * up_w.y +
                     x_vec.z * up_w.z + x_vec.w * up_w.w;
        } else {
            // Handle remaining elements
            for (int kk = k; kk < hidden_size; kk++) {
                float xk = static_cast<float>(x[kk]);
                gate_val += xk * static_cast<float>(gate_weight[col * hidden_size + kk]);
                up_val += xk * static_cast<float>(up_weight[col * hidden_size + kk]);
            }
            break;
        }
    }

    // SiLU activation on gate: silu(x) = x * sigmoid(x)
    float silu_gate = gate_val * (1.0f / (1.0f + expf(-gate_val)));

    // Output = silu(gate) * up
    output[row * intermediate_size + col] = static_cast<scalar_t>(silu_gate * up_val);
}

// ─── Host wrapper ────────────────────────────────────────────────────────────

torch::Tensor agent_fused_mlp(
    torch::Tensor input,        // [batch, hidden]
    torch::Tensor gate_weight,  // [intermediate, hidden]
    torch::Tensor up_weight     // [intermediate, hidden]
) {
    int batch = input.size(0);
    int hidden = input.size(1);
    int intermediate = gate_weight.size(0);

    auto output = torch::empty({batch, intermediate}, input.options());

    int threads = 256;
    // Optimize for better memory coalescing and occupancy
    dim3 grid(batch, (intermediate + threads - 1) / threads);
    // Each block handles one batch row, threads handle intermediate dimension

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        input.scalar_type(), "fused_mlp", [&] {
            fused_swiglu_kernel<scalar_t><<<grid, threads>>>(
                input.data_ptr<scalar_t>(),
                gate_weight.data_ptr<scalar_t>(),
                up_weight.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                batch, hidden, intermediate
            );
        }
    );

    return output;
}
