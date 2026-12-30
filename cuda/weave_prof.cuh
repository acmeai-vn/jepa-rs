#ifndef JEPA_CUDA_WEAVE_PROF_CUH
#define JEPA_CUDA_WEAVE_PROF_CUH

#include <stdint.h>

// ---------------------------------------------------------------------------
// WeaveProfiler (arXiv:2612.06990) — compile-time gated intra-kernel profiler
// ---------------------------------------------------------------------------
// Single 32-bit register per warp (`wp_state`):
//   bits [31:16] = slice_id   (0..max_slices-1)
//   bits [15:1]  = cursor     (0..min(slice_cap, 32767))
//   bit  [0]     = overflow   (sticky drop flag)
// 16-byte cache-streaming (`st.global.cs.v4.u32`) per-warp isolated records.
// Zero shared memory, zero cross-warp atomics, strictly 0% overhead when off.

struct __align__(16) WeaveEvent {
    uint64_t t_start;
    uint32_t duration;
    uint16_t stage_id;
    uint16_t meta;
};

// Kernel IDs (must match `src/train/weave_profile.rs`).
#define WEAVE_KID_FA_PREFILL_FWD 1u
#define WEAVE_KID_FA_PREFILL_BWD 2u
#define WEAVE_KID_FA_STEP_SPLITK 3u
#define WEAVE_KID_CA_FWD 4u
#define WEAVE_KID_CA_BWD 5u
#define WEAVE_KID_CE_INPLACE 6u
#define WEAVE_KID_WEAK_SIGREG 7u
#define WEAVE_KID_VICREG_TILED 8u

// Phase IDs (must match `src/train/weave_profile.rs`).
#define WEAVE_PID_Q_LOAD 1u
#define WEAVE_PID_KV_TILE_LOAD_SYNC 2u
#define WEAVE_PID_QK_DOT 3u
#define WEAVE_PID_SOFTMAX_ONLINE 4u
#define WEAVE_PID_PV_ACCUM 5u
#define WEAVE_PID_OUT_STORE 6u
#define WEAVE_PID_KV_LOAD_SYNC 7u
#define WEAVE_PID_DS_COMPUTE 8u
#define WEAVE_PID_DQ_ACCUM 9u
#define WEAVE_PID_DKV_ACCUM 10u
#define WEAVE_PID_DKV_ATOMIC 11u
#define WEAVE_PID_SPLITK_SCAN 12u
#define WEAVE_PID_SPLITK_REDUCE 13u
#define WEAVE_PID_LOGSUMEXP 14u
#define WEAVE_PID_GRAD_STORE 15u
#define WEAVE_PID_PROJ_LOAD 16u
#define WEAVE_PID_COV_REDUCE 17u
#define WEAVE_PID_GRAD_WRITE 18u
#define WEAVE_PID_STATS_REDUCE 19u
#define WEAVE_PID_COV_UNIF 20u
#define WEAVE_PID_UNIF_DOTS 21u
#define WEAVE_PID_UNIF_BWD 22u

#ifdef JEPA_WEAVE_PROFILE

__device__ __forceinline__ uint64_t weave_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t weave_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ void weave_store_cs_16b(
    WeaveEvent* dst,
    uint64_t t_start,
    uint32_t duration,
    uint16_t stage_id,
    uint16_t meta
) {
    const uint32_t w0 = static_cast<uint32_t>(t_start & 0xFFFFFFFFull);
    const uint32_t w1 = static_cast<uint32_t>(t_start >> 32);
    const uint32_t w2 = duration;
    const uint32_t w3 = static_cast<uint32_t>(stage_id) | (static_cast<uint32_t>(meta) << 16);
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
        : "memory"
    );
}

__device__ __forceinline__ uint32_t weave_init(
    const WeaveEvent* events,
    uint32_t max_slices,
    uint32_t slice_cap
) {
    if (events == nullptr || max_slices == 0u || slice_cap == 0u) {
        return 1u;  // sticky overflow bit disables recording cleanly
    }
    const uint32_t cta_linear =
        (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const uint32_t warps_per_cta = (blockDim.x + 31u) >> 5;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t slice_id = (cta_linear * warps_per_cta + warp_id) % max_slices;
    return (slice_id & 0xFFFFu) << 16;
}

__device__ __forceinline__ void weave_record(
    WeaveEvent* events,
    uint32_t slice_cap,
    uint32_t& wp_state,
    uint8_t kid,
    uint8_t pid,
    uint64_t t_start
) {
    if ((threadIdx.x & 31u) != 0u || (wp_state & 1u) != 0u) {
        return;
    }
    const uint32_t slice_id = wp_state >> 16;
    const uint32_t cursor = (wp_state >> 1) & 0x7FFFu;
    if (cursor >= slice_cap || cursor >= 32767u) {
        wp_state |= 1u;
        return;
    }
    const uint64_t t_end = weave_globaltimer_ns();
    const uint64_t elapsed = (t_end >= t_start) ? (t_end - t_start) : 0ull;
    const uint32_t dur = (elapsed > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(elapsed);
    const uint16_t stage_id = static_cast<uint16_t>((static_cast<uint16_t>(kid) << 8) | pid);
    const uint32_t sm = weave_smid();
    const uint32_t wid = (threadIdx.x >> 5) & 0x3Fu;
    const uint16_t meta = static_cast<uint16_t>(((sm & 0x03FFu) << 6) | wid);
    WeaveEvent* dst = events + (static_cast<size_t>(slice_id) * static_cast<size_t>(slice_cap) + cursor);
    weave_store_cs_16b(dst, t_start, dur, stage_id, meta);
    wp_state = (slice_id << 16) | ((cursor + 1u) << 1);
}

#define JEPA_WEAVE_PARAMS , WeaveEvent* weave_events, uint32_t weave_max_slices, uint32_t weave_slice_cap
#define JEPA_WEAVE_ARGS , weave_events, weave_max_slices, weave_slice_cap
#define JEPA_WEAVE_STATE_PARAM , WeaveEvent* weave_events, uint32_t weave_slice_cap, uint32_t& _wp_state
#define JEPA_WEAVE_STATE_ARG , weave_events, weave_slice_cap, _wp_state
#define JEPA_WEAVE_INIT() uint32_t _wp_state = weave_init(weave_events, weave_max_slices, weave_slice_cap)
#define JEPA_WEAVE_BEGIN(var) uint64_t var = (((threadIdx.x & 31u) == 0u) && ((_wp_state & 1u) == 0u)) ? weave_globaltimer_ns() : 0ull
#define JEPA_WEAVE_END(kid, pid, var) weave_record(weave_events, weave_slice_cap, _wp_state, static_cast<uint8_t>(kid), static_cast<uint8_t>(pid), var)

#else

#define JEPA_WEAVE_PARAMS
#define JEPA_WEAVE_ARGS
#define JEPA_WEAVE_STATE_PARAM
#define JEPA_WEAVE_STATE_ARG
#define JEPA_WEAVE_INIT() ((void)0)
#define JEPA_WEAVE_BEGIN(var) ((void)0)
#define JEPA_WEAVE_END(kid, pid, var) ((void)0)

#endif  // JEPA_WEAVE_PROFILE

#endif  // JEPA_CUDA_WEAVE_PROF_CUH
