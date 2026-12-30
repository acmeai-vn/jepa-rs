#ifndef JEPA_CUDA_COMMON_CUH
#define JEPA_CUDA_COMMON_CUH

#ifdef JEPA_USE_FP16
#include <cuda_fp16.h>
typedef __half jepa_f16_t;
typedef __half2 jepa_f16x2_t;
#else
#include <cuda_bf16.h>
typedef __nv_bfloat16 jepa_f16_t;
typedef __nv_bfloat162 jepa_f16x2_t;
#endif
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "weave_prof.cuh"

#define JEPA_WARP_SIZE 32
#define JEPA_MAX_WARPS_PER_BLOCK 32
#define JEPA_FULL_WARP_MASK 0xffffffffu
#define JEPA_NEG_INF (-INFINITY)

// ---------------------------------------------------------------------------
// Indexing & bounds-check macros
// ---------------------------------------------------------------------------

#define JEPA_IDX_2D(row, col, cols) (static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col))

// Canonical BHSD layout: [B, H, S, D]
#define JEPA_IDX_BHSD(b, h, s, d, H, S, D)                                     \
    ((((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) * \
       static_cast<size_t>(S)) + static_cast<size_t>(s)) *                     \
         static_cast<size_t>(D) +                                              \
     static_cast<size_t>(d))

// Static KV-cache arena layout: [L, B_max, H, ctx_len + M, D]
#define JEPA_IDX_KV_ARENA(l, b, h, s, d, B, H, S, D)                           \
    (((((static_cast<size_t>(l) * static_cast<size_t>(B) + static_cast<size_t>(b)) * \
        static_cast<size_t>(H)) + static_cast<size_t>(h)) *                    \
          static_cast<size_t>(S) +                                             \
      static_cast<size_t>(s)) *                                                \
         static_cast<size_t>(D) +                                              \
     static_cast<size_t>(d))

#define JEPA_CHECK_IDX(idx, limit)                                             \
    do {                                                                       \
        if ((idx) >= (limit)) {                                                \
            return;                                                            \
        }                                                                      \
    } while (0)

#define JEPA_CHECK_BOUNDS_2D(row, rows, col, cols)                             \
    do {                                                                       \
        if ((row) >= (rows) || (col) >= (cols)) {                              \
            return;                                                            \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// FP16 / BF16 <-> FP32 conversion helpers
// (When `JEPA_USE_FP16` is defined for Turing sm_75, `jepa_f16_t` is `__half`
//  with un-clamped IEEE conversions so overflow propagates to Inf for GradScaler.)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float jepa_bf16_to_f32(jepa_f16_t x) {
#ifdef JEPA_USE_FP16
    return __half2float(x);
#else
    return __bfloat162float(x);
#endif
}

__device__ __forceinline__ jepa_f16_t jepa_f32_to_bf16(float x) {
#ifdef JEPA_USE_FP16
    return __float2half_rn(x);
#else
    return __float2bfloat16_rn(x);
#endif
}

__device__ __forceinline__ float jepa_bf16_bits_to_f32(uint16_t bits) {
    jepa_f16_t v;
    memcpy(&v, &bits, sizeof(v));
    return jepa_bf16_to_f32(v);
}

__device__ __forceinline__ uint16_t jepa_f32_to_bf16_bits(float x) {
    jepa_f16_t v = jepa_f32_to_bf16(x);
    uint16_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float2 jepa_bf162_to_f32x2(jepa_f16x2_t v) {
#ifdef JEPA_USE_FP16
    return __half22float2(v);
#else
    return __bfloat1622float2(v);
#endif
}

__device__ __forceinline__ jepa_f16x2_t jepa_f32x2_to_bf162(float2 v) {
#ifdef JEPA_USE_FP16
    return __float22half2_rn(v);
#else
    return __float22bfloat162_rn(v);
#endif
}

// ---------------------------------------------------------------------------
// Numerical helpers (strict FP32 accumulation)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float jepa_silu_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return x / (1.0f + e);
    }
    const float e = expf(x);
    return (x * e) / (1.0f + e);
}

__device__ __forceinline__ float jepa_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float jepa_rsqrt_safe(float x, float eps) {
    return rsqrtf(fmaxf(x, eps));
}

// ---------------------------------------------------------------------------
// Aligned vectorized load/store helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool jepa_is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__device__ __forceinline__ bool jepa_is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float4 jepa_ld_f32_vec4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void jepa_st_f32_vec4(float* ptr, float4 v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

__device__ __forceinline__ float4 jepa_ld_bf16_vec4(const jepa_f16_t* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    jepa_f16x2_t lo, hi;
    memcpy(&lo, &raw.x, sizeof(lo));
    memcpy(&hi, &raw.y, sizeof(hi));
    const float2 f0 = jepa_bf162_to_f32x2(lo);
    const float2 f1 = jepa_bf162_to_f32x2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void jepa_st_bf16_vec4(jepa_f16_t* ptr, float4 v) {
    const jepa_f16x2_t lo = jepa_f32x2_to_bf162(make_float2(v.x, v.y));
    const jepa_f16x2_t hi = jepa_f32x2_to_bf162(make_float2(v.z, v.w));
    uint2 raw;
    memcpy(&raw.x, &lo, sizeof(lo));
    memcpy(&raw.y, &hi, sizeof(hi));
    *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ uint4 jepa_ld_bf16_vec8(const jepa_f16_t* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ void jepa_st_bf16_vec8(jepa_f16_t* ptr, uint4 raw) {
    *reinterpret_cast<uint4*>(ptr) = raw;
}

// ---------------------------------------------------------------------------
// Warp & block butterfly reductions (FP32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_max(float val) {
    #pragma unroll
    for (int offset = JEPA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(JEPA_FULL_WARP_MASK, val, offset));
    }
    return val;
}

// `blockDim.x` must be a multiple of 32 (<= 1024); `smem` must hold at least
// `JEPA_MAX_WARPS_PER_BLOCK` (32) floats. Trailing `__syncthreads()` ensures safe
// reuse of `smem` across loop iterations.
__device__ __forceinline__ float block_sum(float val, float* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int num_warps = (static_cast<int>(blockDim.x) + JEPA_WARP_SIZE - 1) >> 5;

    val = warp_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    float out = 0.0f;
    if (warp == 0) {
        out = (lane < num_warps) ? smem[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    out = smem[0];
    __syncthreads();
    return out;
}

// `blockDim.x` must be a multiple of 32 (<= 1024); `smem` must hold at least
// `JEPA_MAX_WARPS_PER_BLOCK` (32) floats. Trailing `__syncthreads()` ensures safe
// reuse of `smem` across loop iterations.
__device__ __forceinline__ float block_max(float val, float* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (JEPA_WARP_SIZE - 1);
    const int warp = tid >> 5;
    const int num_warps = (static_cast<int>(blockDim.x) + JEPA_WARP_SIZE - 1) >> 5;

    val = warp_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    float out = JEPA_NEG_INF;
    if (warp == 0) {
        out = (lane < num_warps) ? smem[lane] : JEPA_NEG_INF;
        out = warp_max(out);
        if (lane == 0) {
            smem[0] = out;
        }
    }
    __syncthreads();
    out = smem[0];
    __syncthreads();
    return out;
}

#endif  // JEPA_CUDA_COMMON_CUH
