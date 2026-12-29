// SwiGLU activation, token embedding lookup/scatter-add, and Philox-4x32-10
// deterministic dropout kernels for sm_80.

#include "common.cuh"

namespace {

// Standard Philox-4x32-10 counter-based PRNG (Salmon et al., 2011).
__device__ __forceinline__ uint4 philox4x32_10(
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t k0,
    uint32_t k1
) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, c0);
        const uint32_t lo0 = M0 * c0;
        const uint32_t hi1 = __umulhi(M1, c2);
        const uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float philox_u32_to_unit_f32(uint32_t r) {
    // Exact 24-bit mantissa uniform in [0, 1).
    return static_cast<float>(r >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint4 philox_dropout_sample(
    uint64_t group_idx,
    uint64_t seed,
    uint64_t step,
    uint64_t offset
) {
    const uint32_t c0 = static_cast<uint32_t>(group_idx);
    const uint32_t c1 = static_cast<uint32_t>(step);
    const uint32_t c2 = static_cast<uint32_t>(offset);
    const uint32_t c3 = static_cast<uint32_t>(
        (group_idx >> 32) ^ ((step >> 32) << 11) ^ ((offset >> 32) << 21)
    );
    const uint32_t k0 = static_cast<uint32_t>(seed);
    const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    return philox4x32_10(c0, c1, c2, c3, k0, k1);
}

__device__ __forceinline__ float4 swiglu_eval_f32x4(float4 g, float4 u) {
    return make_float4(
        jepa_silu_f32(g.x) * u.x,
        jepa_silu_f32(g.y) * u.y,
        jepa_silu_f32(g.z) * u.z,
        jepa_silu_f32(g.w) * u.w
    );
}

}  // namespace

// out = silu(gate) * up (BF16 in/out, FP32 SiLU).
extern "C" __global__ void swiglu_fwd_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint64_t n,
    __nv_bfloat16* __restrict__ out
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    const bool vec4_ok = ((n & 3u) == 0u) &&
                         jepa_is_aligned_8(gate) &&
                         jepa_is_aligned_8(up) &&
                         jepa_is_aligned_8(out);
    if (vec4_ok) {
        const uint64_t n4 = n >> 2;
        for (uint64_t i = tid; i < n4; i += stride) {
            const uint64_t off = i << 2;
            const float4 g = jepa_ld_bf16_vec4(gate + off);
            const float4 u = jepa_ld_bf16_vec4(up + off);
            jepa_st_bf16_vec4(out + off, swiglu_eval_f32x4(g, u));
        }
        return;
    }

    for (uint64_t i = tid; i < n; i += stride) {
        const float g = jepa_bf16_to_f32(gate[i]);
        const float u = jepa_bf16_to_f32(up[i]);
        out[i] = jepa_f32_to_bf16(jepa_silu_f32(g) * u);
    }
}

// Overwrites d_gate (=) and d_up (=) (BF16 in/out, FP32 SiLU derivative).
extern "C" __global__ void swiglu_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint64_t n,
    __nv_bfloat16* __restrict__ d_gate,
    __nv_bfloat16* __restrict__ d_up
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    for (uint64_t i = tid; i < n; i += stride) {
        const float g = jepa_bf16_to_f32(gate[i]);
        const float u = jepa_bf16_to_f32(up[i]);
        const float dy = jepa_bf16_to_f32(d_out[i]);
        const float s = jepa_sigmoid_f32(g);
        const float silu = g * s;
        const float silu_prime = s + silu * (1.0f - s);
        d_gate[i] = jepa_f32_to_bf16(dy * u * silu_prime);
        d_up[i] = jepa_f32_to_bf16(dy * silu);
    }
}

// Gather rows w[ids[t], :] -> out[t, :] (BF16 shadow weights -> BF16 activations).
// Out-of-range ids emit zeros rather than reading OOB memory.
extern "C" __global__ void embedding_fwd_kernel(
    const __nv_bfloat16* __restrict__ w,
    const uint32_t* __restrict__ ids,
    int vocab_size,
    int n_tokens,
    int dim,
    __nv_bfloat16* __restrict__ out
) {
    if (vocab_size <= 0 || n_tokens <= 0 || dim <= 0) {
        return;
    }
    const size_t u_dim = static_cast<size_t>(dim);
    const __nv_bfloat16 zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (int t = static_cast<int>(blockIdx.x); t < n_tokens; t += static_cast<int>(gridDim.x)) {
        const uint32_t id = ids[t];
        const size_t dst_off = static_cast<size_t>(t) * u_dim;
        if (id >= static_cast<uint32_t>(vocab_size)) {
            for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
                out[dst_off + static_cast<size_t>(d)] = zero_bf16;
            }
            continue;
        }
        const size_t src_off = static_cast<size_t>(id) * u_dim;
        for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
            out[dst_off + static_cast<size_t>(d)] = w[src_off + static_cast<size_t>(d)];
        }
    }
}

// Scatter-add BF16 d_out[t, :] into FP32 d_w[ids[t], :] via atomicAdd (+=).
extern "C" __global__ void embedding_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const uint32_t* __restrict__ ids,
    int vocab_size,
    int n_tokens,
    int dim,
    float* __restrict__ d_w
) {
    if (vocab_size <= 0 || n_tokens <= 0 || dim <= 0) {
        return;
    }
    const size_t u_dim = static_cast<size_t>(dim);

    for (int t = static_cast<int>(blockIdx.x); t < n_tokens; t += static_cast<int>(gridDim.x)) {
        const uint32_t id = ids[t];
        if (id >= static_cast<uint32_t>(vocab_size)) {
            continue;
        }
        const size_t src_off = static_cast<size_t>(t) * u_dim;
        const size_t dst_off = static_cast<size_t>(id) * u_dim;
        for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
            const float dy = jepa_bf16_to_f32(d_out[src_off + static_cast<size_t>(d)]);
            atomicAdd(&d_w[dst_off + static_cast<size_t>(d)], dy);
        }
    }
}

// Deterministic counter-based Philox-4x32-10 inverted dropout.
// `mask_out` is optional (may be nullptr when backward regenerates from seed/step/offset).
extern "C" __global__ void dropout_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint64_t n,
    float p,
    uint64_t seed,
    uint64_t step,
    uint64_t offset,
    uint8_t* __restrict__ mask_out,
    __nv_bfloat16* __restrict__ out
) {
    if (n == 0u) {
        return;
    }
    const uint64_t n_groups = (n + 3u) >> 2;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    const bool all_keep = (p <= 0.0f);
    const bool all_drop = (p >= 1.0f);
    const float scale = all_drop ? 0.0f : (all_keep ? 1.0f : (1.0f / (1.0f - p)));
    const __nv_bfloat16 zero_bf16 = jepa_f32_to_bf16(0.0f);

    for (uint64_t g = tid; g < n_groups; g += stride) {
        const uint64_t base = g << 2;
        if (all_keep) {
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const uint64_t idx = base + static_cast<uint64_t>(lane);
                if (idx < n) {
                    if (mask_out != nullptr) {
                        mask_out[idx] = 1u;
                    }
                    out[idx] = x[idx];
                }
            }
            continue;
        }
        if (all_drop) {
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const uint64_t idx = base + static_cast<uint64_t>(lane);
                if (idx < n) {
                    if (mask_out != nullptr) {
                        mask_out[idx] = 0u;
                    }
                    out[idx] = zero_bf16;
                }
            }
            continue;
        }

        const uint4 r = philox_dropout_sample(g, seed, step, offset);
        const uint32_t rv[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const uint64_t idx = base + static_cast<uint64_t>(lane);
            if (idx < n) {
                const bool keep = (philox_u32_to_unit_f32(rv[lane]) >= p);
                if (mask_out != nullptr) {
                    mask_out[idx] = keep ? 1u : 0u;
                }
                out[idx] = keep ? jepa_f32_to_bf16(jepa_bf16_to_f32(x[idx]) * scale) : zero_bf16;
            }
        }
    }
}

// Overwrites d_x (=). Uses explicit `mask` when non-null, otherwise deterministically
// regenerates the Philox-4x32-10 mask from (seed, step, offset).
extern "C" __global__ void dropout_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const uint8_t* __restrict__ mask,
    uint64_t n,
    float p,
    uint64_t seed,
    uint64_t step,
    uint64_t offset,
    __nv_bfloat16* __restrict__ d_x
) {
    if (n == 0u) {
        return;
    }
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);

    const bool all_keep = (p <= 0.0f);
    const bool all_drop = (p >= 1.0f);
    const float scale = all_drop ? 0.0f : (all_keep ? 1.0f : (1.0f / (1.0f - p)));
    const __nv_bfloat16 zero_bf16 = jepa_f32_to_bf16(0.0f);

    if (mask != nullptr) {
        for (uint64_t idx = tid; idx < n; idx += stride) {
            const bool keep = (!all_drop) && (all_keep || (mask[idx] != 0u));
            d_x[idx] = keep ? jepa_f32_to_bf16(jepa_bf16_to_f32(d_out[idx]) * scale) : zero_bf16;
        }
        return;
    }

    const uint64_t n_groups = (n + 3u) >> 2;
    for (uint64_t g = tid; g < n_groups; g += stride) {
        const uint64_t base = g << 2;
        if (all_keep) {
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const uint64_t idx = base + static_cast<uint64_t>(lane);
                if (idx < n) {
                    d_x[idx] = d_out[idx];
                }
            }
            continue;
        }
        if (all_drop) {
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                const uint64_t idx = base + static_cast<uint64_t>(lane);
                if (idx < n) {
                    d_x[idx] = zero_bf16;
                }
            }
            continue;
        }

        const uint4 r = philox_dropout_sample(g, seed, step, offset);
        const uint32_t rv[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const uint64_t idx = base + static_cast<uint64_t>(lane);
            if (idx < n) {
                const bool keep = (philox_u32_to_unit_f32(rv[lane]) >= p);
                d_x[idx] = keep ? jepa_f32_to_bf16(jepa_bf16_to_f32(d_out[idx]) * scale) : zero_bf16;
            }
        }
    }
}
