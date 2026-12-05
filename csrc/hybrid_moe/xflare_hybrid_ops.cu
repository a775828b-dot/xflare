// SPDX-License-Identifier: Apache-2.0
// XFlare SM120 Hybrid MoE CUDA Custom Ops (T1.2 Dispatch + T1.4 Timeout-Guarded Combine + Chunked Prefill).
//
// Zero-allocation, 100% static CUDA Graph capture-safe kernels operating on a 2 MiB Node-0 Mapped-Host
// XFlareMailbox whose exact binary layout matches `crates/xflare-cpu/src/mailbox.rs` (ABI v2).
//
// Invariants:
// - Decode / Speculative Verification (`T <= 64`):
//     1. `hybrid_moe_dispatch`: remaps `ids[T, K]` -> GPU-hot `local_ids/local_weights`, packs CPU misses
//        + BF16 `x[T, H]` into Node-0 Mapped-Host mailbox, executes `__threadfence_system()`, and rings
//        `doorbell_seq` (or sets `active_seq = 0` when 0 misses -> 0 CPU wait!).
//     2. GPU executes `b12x` in-place on hot slots while CPU executes misses concurrently across 8 NUMA nodes.
//     3. `hybrid_moe_combine`: spins on `done_seq >= active_seq` with hardware `%globaltimer` timeout guard
//        (default 50 ms) and fuses `out[T, H] += mailbox->out_bf16[T, H]` in vectorized `bfloat162`.
// - Large Prefill (`T > 64`):
//     1. `hybrid_moe_remap_only`: remaps all `T*K` routes for GPU-hot `b12x`.
//     2. `hybrid_moe_chunked_cpu`: ONE single static CUDA Graph kernel looping `t0 = 0..T step 64`,
//        dispatching each chunk's misses to CPU, waiting with hardware timeout, and accumulating into `out`.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <stdint.h>

namespace xflare {

constexpr uint32_t MAILBOX_MAGIC = 0x58464C52u;
constexpr uint32_t MAILBOX_ABI_VERSION = 4u;
constexpr uint32_t MAX_MAILBOX_TOKENS = 256u;
constexpr uint32_t MAX_MAILBOX_HIDDEN = 5120u;
constexpr uint32_t MAX_MAILBOX_ROUTES = 1536u;
constexpr uint32_t MAX_HOT_LAYERS = 64u;
constexpr uint32_t MAX_HOT_SLOTS_TRACKED = 128u;
constexpr uint32_t MAILBOX_CMD_MOE_FORWARD = 1u;
constexpr uint32_t MAILBOX_CMD_STAGE_B12X_TILE = 4u;
constexpr uint32_t MAILBOX_CMD_STAGE_DMA_TILE = 5u;
constexpr uint64_t DEFAULT_TIMEOUT_NS = 50000000ULL;    // 50 ms decode timeout
constexpr uint64_t PREFILL_TIMEOUT_NS = 4000000000ULL;  // 4 s per 256-tok prefill chunk guard

struct alignas(8) CpuRoute {
    uint16_t expert_id;
    uint8_t token_id;
    uint8_t flags;
    float weight;
};

struct alignas(64) DoorbellLine {
    uint64_t doorbell_seq;
    uint32_t cmd;
    uint32_t layer_id;
    uint32_t num_tokens;
    uint32_t num_routes;
    uint32_t hidden_size;
    uint32_t flags;
    uint64_t _pad[4];
};

struct alignas(64) DoneLine {
    uint64_t done_seq;
    uint32_t status;
    uint32_t _pad[13];
};

struct alignas(64) AbortLine {
    uint32_t abort_flag;
    uint32_t magic;
    uint32_t abi_version;
    uint32_t timeout_count;
    uint32_t _pad[12];
};

struct alignas(64) LayerHotDesc {
    uint64_t hot_slot_map_ptr;
    uint64_t w1_fp4_ptr;
    uint64_t w1_bs_ptr;
    uint64_t w2_fp4_ptr;
    uint64_t w2_bs_ptr;
    uint32_t hot_slots;
    uint32_t num_experts;
    uint32_t initialized;
    uint32_t _pad[3];
};

struct alignas(32) LayerTileDesc {
    uint64_t tile_eids_ptr;
    uint64_t tile_maps_ptr;
    uint32_t num_tiles;
    uint32_t tile_size;
    uint32_t initialized;
    uint32_t _pad;
};

struct alignas(64) StageBufDesc {
    uint64_t w1_fp4_ptr[2];
    uint64_t w1_bs_ptr[2];
    uint64_t w2_fp4_ptr[2];
    uint64_t w2_bs_ptr[2];
};

struct alignas(64) XFlareMailbox {
    DoorbellLine door;
    DoneLine done;
    AbortLine abort;
    uint16_t x_bf16[MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN];
    CpuRoute routes[MAX_MAILBOX_ROUTES];
    uint16_t out_bf16[MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN];
    uint32_t hot_hits[MAX_HOT_SLOTS_TRACKED];
    LayerHotDesc layer_hot[MAX_HOT_LAYERS];
    LayerTileDesc layer_tiles[MAX_HOT_LAYERS];
    StageBufDesc stage_bufs;
};

static_assert(sizeof(DoorbellLine) == 64, "DoorbellLine must be 64B");
static_assert(sizeof(DoneLine) == 64, "DoneLine must be 64B");
static_assert(sizeof(AbortLine) == 64, "AbortLine must be 64B");
static_assert(sizeof(LayerHotDesc) == 64, "LayerHotDesc must be 64B");
static_assert(sizeof(LayerTileDesc) == 32, "LayerTileDesc must be 32B");
static_assert(sizeof(StageBufDesc) == 64, "StageBufDesc must be 64B");
static_assert(sizeof(XFlareMailbox) <= 8 * 1024 * 1024, "XFlareMailbox must fit 8 MiB");

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint64_t ld_acq_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ void st_rel_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val));
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val));
}

// Fast decode / speculative verification dispatch (T <= 64):
//   - Remaps routes into GPU-hot (`local_ids`, `local_weights`) and CPU-miss (`mb->routes`)
//   - Copies raw BF16 activations `x_bf16[T, H]` in vectorized 16B chunks to Node-0 mapped host
//   - Rings `doorbell_seq` with `__threadfence_system()` if `num_cpu_routes > 0`
__global__ void hybrid_moe_dispatch_kernel(
    XFlareMailbox* __restrict__ mb,
    uint64_t* __restrict__ dev_seq_state,        // [2]: [0]=monotonic seq, [1]=active seq (0 if 0 misses)
    const uint16_t* __restrict__ x_bf16,         // [T, H] BF16
    const int32_t* __restrict__ route_ids,       // [T, K]
    const float* __restrict__ route_weights,     // [T, K]
    const int32_t* __restrict__ hot_slot_map,    // [E] -> slot in [0..S-1] or -1
    int32_t* __restrict__ local_ids,             // [T, K]
    float* __restrict__ local_weights,           // [T, K]
    int32_t layer_id,
    int32_t T,
    int32_t K,
    int32_t H,
    int32_t E
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_cpu_count;
    if (tid == 0) s_cpu_count = 0;
    __syncthreads();

    const int total_routes = T * K;
    for (int idx = tid; idx < total_routes; idx += blockDim.x) {
        const int32_t eid = route_ids[idx];
        const float wt = route_weights[idx];
        int32_t slot = -1;
        if (eid >= 0 && eid < E) {
            slot = hot_slot_map[eid];
        }
        if (slot >= 0) {
            local_ids[idx] = slot;
            local_weights[idx] = wt;
        } else {
            local_ids[idx] = -1;
            local_weights[idx] = 0.0f;
            if (eid >= 0 && eid < E && wt != 0.0f) {
                uint32_t pos = atomicAdd(&s_cpu_count, 1u);
                if (pos < MAX_MAILBOX_ROUTES) {
                    CpuRoute r;
                    r.expert_id = static_cast<uint16_t>(eid);
                    r.token_id = static_cast<uint8_t>(idx / K);
                    r.flags = 0u;
                    r.weight = wt;
                    mb->routes[pos] = r;
                }
            }
        }
    }
    __syncthreads();

    const uint32_t n_cpu = min(s_cpu_count, MAX_MAILBOX_ROUTES);
    if (n_cpu == 0 || ld_acq_sys_u32(&mb->abort.magic) != MAILBOX_MAGIC) {
        if (tid == 0) dev_seq_state[1] = 0ULL;
        return;
    }

    // Vectorized 16B copy of BF16 activations (T * H * 2 bytes) into Node-0 Mapped-Host mailbox
    const int vec16 = (T * H) / 8; // 8 BF16 words = 16 bytes
    const uint4* src_v = reinterpret_cast<const uint4*>(x_bf16);
    uint4* dst_v = reinterpret_cast<uint4*>(mb->x_bf16);
    for (int i = tid; i < vec16; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t next_seq = dev_seq_state[0] + 1ULL;
        dev_seq_state[0] = next_seq;
        dev_seq_state[1] = next_seq;

        mb->door.cmd = MAILBOX_CMD_MOE_FORWARD;
        mb->door.layer_id = static_cast<uint32_t>(layer_id);
        mb->door.num_tokens = static_cast<uint32_t>(T);
        mb->door.num_routes = n_cpu;
        mb->door.hidden_size = static_cast<uint32_t>(H);
        mb->door.flags = 0u;

        __threadfence_system();
        st_rel_sys_u64(&mb->door.doorbell_seq, next_seq);
    }
}

// Fast decode / speculative verification combine (T <= 64):
//   - If `active_seq == 0` (100% GPU hot hit), exits immediately.
//   - Spins on `mb->done.done_seq >= active_seq` with hardware `%globaltimer` timeout guard.
//   - Vectorized `bfloat162` add: `out[T, H] += mb->out_bf16[T, H]`.
__global__ void hybrid_moe_combine_kernel(
    XFlareMailbox* __restrict__ mb,
    const uint64_t* __restrict__ dev_seq_state,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t T,
    int32_t H,
    uint64_t timeout_ns
) {
    const int tid = threadIdx.x;
    __shared__ int s_ok;

    if (tid == 0) {
        const uint64_t expected = dev_seq_state[1];
        if (expected == 0ULL) {
            s_ok = 0;
        } else {
            const uint64_t t_start = read_globaltimer_ns();
            int ok = 1;
            while (ld_acq_sys_u64(&mb->done.done_seq) < expected) {
                if ((read_globaltimer_ns() - t_start) > timeout_ns) {
                    st_rel_sys_u32(&mb->abort.abort_flag, 1u);
                    st_rel_sys_u32(&mb->done.status, 1u);
                    ok = -1;
                    break;
                }
            }
            if (ok == 1) __threadfence_system();
            s_ok = ok;
        }
    }
    __syncthreads();

    if (s_ok != 1) return;

    const int n_pairs = (T * H) / 2;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_bf16);
    const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(mb->out_bf16);
    for (int i = tid; i < n_pairs; i += blockDim.x) {
        float2 a = __bfloat1622float2(dst2[i]);
        float2 b = __bfloat1622float2(src2[i]);
        dst2[i] = __float22bfloat162_rn(make_float2(a.x + b.x, a.y + b.y));
    }
}

// Single static CUDA Graph kernel for large prefill (T > 64):
// Loops over 64-token chunks, runs CPU misses through the exact same mailbox, and fuses into `out_bf16`.
__global__ void hybrid_moe_chunked_cpu_kernel(
    XFlareMailbox* __restrict__ mb,
    uint64_t* __restrict__ dev_seq_state,
    const uint16_t* __restrict__ x_bf16,         // [T, H]
    const int32_t* __restrict__ route_ids,       // [T, K]
    const float* __restrict__ route_weights,     // [T, K]
    const int32_t* __restrict__ hot_slot_map,    // [E]
    __nv_bfloat16* __restrict__ out_bf16,        // [T, H]
    int32_t layer_id,
    int32_t T,
    int32_t K,
    int32_t H,
    int32_t E,
    uint64_t timeout_ns
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_cpu_count;
    __shared__ int s_ok;

    if (ld_acq_sys_u32(&mb->abort.magic) != MAILBOX_MAGIC) return;

    for (int32_t t0 = 0; t0 < T; t0 += static_cast<int32_t>(MAX_MAILBOX_TOKENS)) {
        const int32_t chunk_t = min(static_cast<int32_t>(MAX_MAILBOX_TOKENS), T - t0);
        if (tid == 0) s_cpu_count = 0;
        __syncthreads();

        const int total_r = chunk_t * K;
        for (int idx = tid; idx < total_r; idx += blockDim.x) {
            const int g_idx = t0 * K + idx;
            const int32_t eid = route_ids[g_idx];
            const float wt = route_weights[g_idx];
            if (eid >= 0 && eid < E && wt != 0.0f && __ldcg(&hot_slot_map[eid]) < 0) {
                uint32_t pos = atomicAdd(&s_cpu_count, 1u);
                if (pos < MAX_MAILBOX_ROUTES) {
                    CpuRoute r;
                    r.expert_id = static_cast<uint16_t>(eid);
                    r.token_id = static_cast<uint8_t>(idx / K);
                    r.flags = 0u;
                    r.weight = wt;
                    mb->routes[pos] = r;
                }
            }
        }
        __syncthreads();

        const uint32_t n_cpu = min(s_cpu_count, MAX_MAILBOX_ROUTES);
        if (n_cpu == 0) continue;

        const int vec16 = (chunk_t * H) / 8;
        const uint4* src_v = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(t0) * H);
        uint4* dst_v = reinterpret_cast<uint4*>(mb->x_bf16);
        for (int i = tid; i < vec16; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
        __syncthreads();

        if (tid == 0) {
            uint64_t next_seq = dev_seq_state[0] + 1ULL;
            dev_seq_state[0] = next_seq;
            dev_seq_state[1] = next_seq;

            mb->door.cmd = MAILBOX_CMD_MOE_FORWARD;
            mb->door.layer_id = static_cast<uint32_t>(layer_id);
            mb->door.num_tokens = static_cast<uint32_t>(chunk_t);
            mb->door.num_routes = n_cpu;
            mb->door.hidden_size = static_cast<uint32_t>(H);
            mb->door.flags = 0u;

            __threadfence_system();
            st_rel_sys_u64(&mb->door.doorbell_seq, next_seq);

            const uint64_t t_start = read_globaltimer_ns();
            int ok = 1;
            while (ld_acq_sys_u64(&mb->done.done_seq) < next_seq) {
                if ((read_globaltimer_ns() - t_start) > timeout_ns) {
                    st_rel_sys_u32(&mb->abort.abort_flag, 1u);
                    st_rel_sys_u32(&mb->done.status, 1u);
                    ok = -1;
                    break;
                }
            }
            if (ok == 1) __threadfence_system();
            s_ok = ok;
        }
        __syncthreads();

        if (s_ok != 1) return;

        const int n_pairs = (chunk_t * H) / 2;
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(t0) * H);
        const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(mb->out_bf16);
        for (int i = tid; i < n_pairs; i += blockDim.x) {
            float2 a = __bfloat1622float2(dst2[i]);
            float2 b = __bfloat1622float2(src2[i]);
            dst2[i] = __float22bfloat162_rn(make_float2(a.x + b.x, a.y + b.y));
        }
        __syncthreads();
    }
}

// Phase 3.5 ABI v4 dispatch: publishes per-layer GPU hot-slot pointers on first step,
// uses L2-coherent `__ldcg` reads of `hot_slot_map`, and reports per-slot `hot_hits[0..S]`
// so pure-Rust CPU can perform zero-cost inter-step async DMA dynamic hot-slot swaps!
__global__ void hybrid_moe_dispatch_v4_kernel(
    XFlareMailbox* __restrict__ mb,
    uint64_t* __restrict__ dev_seq_state,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_weights,
    const int32_t* __restrict__ hot_slot_map,
    const void* __restrict__ w1_fp4_ptr,
    const void* __restrict__ w1_bs_ptr,
    const void* __restrict__ w2_fp4_ptr,
    const void* __restrict__ w2_bs_ptr,
    int32_t* __restrict__ local_ids,
    float* __restrict__ local_weights,
    int32_t layer_id,
    int32_t hot_slots,
    int32_t T,
    int32_t K,
    int32_t H,
    int32_t E
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_cpu_count;
    __shared__ uint32_t s_hot_hits[MAX_HOT_SLOTS_TRACKED];
    if (tid == 0) {
        s_cpu_count = 0;
        if (layer_id >= 0 && layer_id < static_cast<int32_t>(MAX_HOT_LAYERS)
            && mb->layer_hot[layer_id].initialized == 0u
            && ld_acq_sys_u32(&mb->abort.magic) == MAILBOX_MAGIC) {
            mb->layer_hot[layer_id].hot_slot_map_ptr = reinterpret_cast<uint64_t>(hot_slot_map);
            mb->layer_hot[layer_id].w1_fp4_ptr = reinterpret_cast<uint64_t>(w1_fp4_ptr);
            mb->layer_hot[layer_id].w1_bs_ptr = reinterpret_cast<uint64_t>(w1_bs_ptr);
            mb->layer_hot[layer_id].w2_fp4_ptr = reinterpret_cast<uint64_t>(w2_fp4_ptr);
            mb->layer_hot[layer_id].w2_bs_ptr = reinterpret_cast<uint64_t>(w2_bs_ptr);
            mb->layer_hot[layer_id].hot_slots = static_cast<uint32_t>(hot_slots);
            mb->layer_hot[layer_id].num_experts = static_cast<uint32_t>(E);
            __threadfence_system();
            st_rel_sys_u32(&mb->layer_hot[layer_id].initialized, 1u);
        }
    }
    const int tracked = min(hot_slots, static_cast<int32_t>(MAX_HOT_SLOTS_TRACKED));
    for (int s = tid; s < tracked; s += blockDim.x) {
        s_hot_hits[s] = 0u;
    }
    __syncthreads();

    const int total_routes = T * K;
    for (int idx = tid; idx < total_routes; idx += blockDim.x) {
        const int32_t eid = route_ids[idx];
        const float wt = route_weights[idx];
        int32_t slot = -1;
        if (eid >= 0 && eid < E) {
            slot = __ldcg(&hot_slot_map[eid]);
        }
        if (slot >= 0) {
            local_ids[idx] = slot;
            local_weights[idx] = wt;
            if (slot < tracked && wt != 0.0f) {
                atomicAdd(&s_hot_hits[slot], 1u);
            }
        } else {
            local_ids[idx] = -1;
            local_weights[idx] = 0.0f;
            if (eid >= 0 && eid < E && wt != 0.0f) {
                uint32_t pos = atomicAdd(&s_cpu_count, 1u);
                if (pos < MAX_MAILBOX_ROUTES) {
                    CpuRoute r;
                    r.expert_id = static_cast<uint16_t>(eid);
                    r.token_id = static_cast<uint8_t>(idx / K);
                    r.flags = 0u;
                    r.weight = wt;
                    mb->routes[pos] = r;
                }
            }
        }
    }
    __syncthreads();

    const uint32_t n_cpu = min(s_cpu_count, MAX_MAILBOX_ROUTES);
    if (n_cpu == 0 || ld_acq_sys_u32(&mb->abort.magic) != MAILBOX_MAGIC) {
        if (tid == 0) dev_seq_state[1] = 0ULL;
        return;
    }

    for (int s = tid; s < tracked; s += blockDim.x) {
        mb->hot_hits[s] = s_hot_hits[s];
    }

    const int vec16 = (T * H) / 8;
    const uint4* src_v = reinterpret_cast<const uint4*>(x_bf16);
    uint4* dst_v = reinterpret_cast<uint4*>(mb->x_bf16);
    for (int i = tid; i < vec16; i += blockDim.x) {
        dst_v[i] = src_v[i];
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t next_seq = dev_seq_state[0] + 1ULL;
        dev_seq_state[0] = next_seq;
        dev_seq_state[1] = next_seq;

        mb->door.cmd = MAILBOX_CMD_MOE_FORWARD;
        mb->door.layer_id = static_cast<uint32_t>(layer_id);
        mb->door.num_tokens = static_cast<uint32_t>(T);
        mb->door.num_routes = n_cpu;
        mb->door.hidden_size = static_cast<uint32_t>(H);
        mb->door.flags = 1u; // bit 0 = ABI v4 hot_hits populated

        __threadfence_system();
        st_rel_sys_u64(&mb->door.doorbell_seq, next_seq);
    }
}

void hybrid_moe_dispatch(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor x_bf16,
    torch::Tensor route_ids,
    torch::Tensor route_weights,
    torch::Tensor hot_slot_map,
    torch::Tensor local_ids,
    torch::Tensor local_weights,
    int64_t layer_id
) {
    const int32_t T = static_cast<int32_t>(route_ids.size(0));
    const int32_t K = static_cast<int32_t>(route_ids.size(1));
    const int32_t H = static_cast<int32_t>(x_bf16.size(1));
    const int32_t E = static_cast<int32_t>(hot_slot_map.size(0));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_moe_dispatch_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr<at::BFloat16>()),
        route_ids.data_ptr<int32_t>(),
        route_weights.data_ptr<float>(),
        hot_slot_map.data_ptr<int32_t>(),
        local_ids.data_ptr<int32_t>(),
        local_weights.data_ptr<float>(),
        static_cast<int32_t>(layer_id),
        T, K, H, E
    );
}

void hybrid_moe_combine(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor out_bf16,
    int64_t timeout_ns
) {
    const int32_t T = static_cast<int32_t>(out_bf16.size(0));
    const int32_t H = static_cast<int32_t>(out_bf16.size(1));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_moe_combine_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<const uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        T, H,
        timeout_ns > 0 ? static_cast<uint64_t>(timeout_ns) : DEFAULT_TIMEOUT_NS
    );
}

void hybrid_moe_chunked_cpu(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor x_bf16,
    torch::Tensor route_ids,
    torch::Tensor route_weights,
    torch::Tensor hot_slot_map,
    torch::Tensor out_bf16,
    int64_t layer_id,
    int64_t timeout_ns
) {
    const int32_t T = static_cast<int32_t>(route_ids.size(0));
    const int32_t K = static_cast<int32_t>(route_ids.size(1));
    const int32_t H = static_cast<int32_t>(x_bf16.size(1));
    const int32_t E = static_cast<int32_t>(hot_slot_map.size(0));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_moe_chunked_cpu_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr<at::BFloat16>()),
        route_ids.data_ptr<int32_t>(),
        route_weights.data_ptr<float>(),
        hot_slot_map.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr<at::BFloat16>()),
        static_cast<int32_t>(layer_id),
        T, K, H, E,
        timeout_ns > 0 ? static_cast<uint64_t>(timeout_ns) : PREFILL_TIMEOUT_NS
    );
}

// --- Phase 3 Double-Buffered GPU H2D Tiled Prefill Kernels ---

// Non-blocking async request asking 8-NUMA CPU engine to repack <=16 cold experts into `slab_id` (0 or 1).
__global__ void hybrid_stage_request_kernel(
    XFlareMailbox* __restrict__ mb,
    uint64_t* __restrict__ dev_seq_state,
    const int32_t* __restrict__ tile_expert_ids,
    int32_t n_experts,
    int32_t layer_id,
    int32_t slab_id
) {
    if (threadIdx.x != 0) return;
    if (ld_acq_sys_u32(&mb->abort.magic) != MAILBOX_MAGIC || n_experts <= 0) {
        dev_seq_state[1] = 0ULL;
        return;
    }
    const int32_t cnt = min(n_experts, 16);
    int32_t valid = 0;
    for (int i = 0; i < cnt; ++i) {
        int32_t eid = __ldcg(&tile_expert_ids[i]);
        if (eid >= 0) {
            CpuRoute r;
            r.expert_id = static_cast<uint16_t>(eid);
            r.token_id = static_cast<uint8_t>(i); // exact slot position [0..15] in slab
            r.flags = 0u;
            r.weight = 1.0f;
            mb->routes[valid++] = r;
        }
    }
    uint64_t next_seq = dev_seq_state[0] + 1ULL;
    dev_seq_state[0] = next_seq;
    dev_seq_state[1] = next_seq;

    mb->door.cmd = MAILBOX_CMD_STAGE_B12X_TILE;
    mb->door.layer_id = static_cast<uint32_t>(layer_id);
    mb->door.num_tokens = 0u;
    mb->door.num_routes = static_cast<uint32_t>(valid);
    mb->door.hidden_size = 0u;
    mb->door.flags = static_cast<uint32_t>(slab_id & 1);

    __threadfence_system();
    st_rel_sys_u64(&mb->door.doorbell_seq, next_seq);
}

// Wait for the in-flight `hybrid_stage_request` to finish writing into Node-0 Mapped-Host staging slab.
__global__ void hybrid_stage_wait_kernel(
    XFlareMailbox* __restrict__ mb,
    const uint64_t* __restrict__ dev_seq_state,
    uint64_t timeout_ns
) {
    if (threadIdx.x != 0) return;
    const uint64_t expected = dev_seq_state[1];
    if (expected == 0ULL) return;
    const uint64_t t_start = read_globaltimer_ns();
    while (ld_acq_sys_u64(&mb->done.done_seq) < expected) {
        if ((read_globaltimer_ns() - t_start) > timeout_ns) {
            st_rel_sys_u32(&mb->abort.abort_flag, 1u);
            st_rel_sys_u32(&mb->done.status, 1u);
            return;
        }
    }
    __threadfence_system();
}

// High-bandwidth vectorized PCIe 5.0 Mapped-Host -> GPU VRAM copy of all 4 b12x W4A8 tensors in 1 kernel launch.
__global__ void hybrid_stage_copy_kernel(
    const uint8_t* __restrict__ slab_base,
    uint8_t* __restrict__ dst_w1, size_t off_w1, size_t bytes_w1,
    uint8_t* __restrict__ dst_s1, size_t off_s1, size_t bytes_s1,
    uint8_t* __restrict__ dst_w2, size_t off_w2, size_t bytes_w2,
    uint8_t* __restrict__ dst_s2, size_t off_s2, size_t bytes_s2
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    auto copy_u4 = [&](uint8_t* dst, const uint8_t* src, size_t nbytes) {
        const size_t n_u4 = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_u4; i += stride) {
            d4[i] = s4[i];
        }
    };
    copy_u4(dst_w1, slab_base + off_w1, bytes_w1);
    copy_u4(dst_s1, slab_base + off_s1, bytes_s1);
    copy_u4(dst_w2, slab_base + off_w2, bytes_w2);
    copy_u4(dst_s2, slab_base + off_s2, bytes_s2);
}

// Vectorized multi-block remap of global `route_ids[T, K]` -> tile-local `[0..15]` (others -1, weight 0.0).
__global__ void hybrid_stage_remap_kernel(
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_weights,
    const int32_t* __restrict__ tile_slot_map,
    int32_t* __restrict__ local_ids,
    float* __restrict__ local_weights,
    int32_t total_routes,
    int32_t E
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_routes) return;
    const int32_t eid = route_ids[idx];
    int32_t slot = -1;
    if (eid >= 0 && eid < E) {
        slot = __ldcg(&tile_slot_map[eid]);
    }
    if (slot >= 0) {
        local_ids[idx] = slot;
        local_weights[idx] = route_weights[idx];
    } else {
        local_ids[idx] = -1;
        local_weights[idx] = 0.0f;
    }
}

void hybrid_stage_request(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor tile_expert_ids,
    int64_t layer_id,
    int64_t slab_id
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_stage_request_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        tile_expert_ids.data_ptr<int32_t>(),
        static_cast<int32_t>(tile_expert_ids.numel()),
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(slab_id)
    );
}

void hybrid_stage_wait(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    int64_t timeout_ns
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_stage_wait_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<const uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        timeout_ns > 0 ? static_cast<uint64_t>(timeout_ns) : PREFILL_TIMEOUT_NS
    );
}

void hybrid_stage_copy_to_gpu(
    torch::Tensor stage_slab_u8,
    int64_t slab_id,
    torch::Tensor dst_w1,
    torch::Tensor dst_s1,
    torch::Tensor dst_w2,
    torch::Tensor dst_s2
) {
    const size_t b_w1 = static_cast<size_t>(dst_w1.nbytes());
    const size_t b_s1 = static_cast<size_t>(dst_s1.nbytes());
    const size_t b_w2 = static_cast<size_t>(dst_w2.nbytes());
    const size_t b_s2 = static_cast<size_t>(dst_s2.nbytes());
    const size_t off_w1 = 0;
    const size_t off_s1 = (off_w1 + b_w1 + 63) & ~static_cast<size_t>(63);
    const size_t off_w2 = (off_s1 + b_s1 + 63) & ~static_cast<size_t>(63);
    const size_t off_s2 = (off_w2 + b_w2 + 63) & ~static_cast<size_t>(63);
    const size_t slab_bytes = (off_s2 + b_s2 + 4095) & ~static_cast<size_t>(4095);
    const uint8_t* slab_base = stage_slab_u8.data_ptr<uint8_t>() + static_cast<size_t>(slab_id & 1) * slab_bytes;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_stage_copy_kernel<<<256, 256, 0, stream>>>(
        slab_base,
        reinterpret_cast<uint8_t*>(dst_w1.data_ptr()), off_w1, b_w1,
        reinterpret_cast<uint8_t*>(dst_s1.data_ptr()), off_s1, b_s1,
        reinterpret_cast<uint8_t*>(dst_w2.data_ptr()), off_w2, b_w2,
        reinterpret_cast<uint8_t*>(dst_s2.data_ptr()), off_s2, b_s2
    );
}

void hybrid_stage_remap(
    torch::Tensor route_ids,
    torch::Tensor route_weights,
    torch::Tensor tile_slot_map,
    torch::Tensor local_ids,
    torch::Tensor local_weights
) {
    const int32_t total = static_cast<int32_t>(route_ids.numel());
    const int32_t E = static_cast<int32_t>(tile_slot_map.size(0));
    const int32_t blocks = (total + 255) / 256;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_stage_remap_kernel<<<blocks, 256, 0, stream>>>(
        route_ids.data_ptr<int32_t>(),
        route_weights.data_ptr<float>(),
        tile_slot_map.data_ptr<int32_t>(),
        local_ids.data_ptr<int32_t>(),
        local_weights.data_ptr<float>(),
        total,
        E
    );
}

void hybrid_moe_dispatch_v4(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor x_bf16,
    torch::Tensor route_ids,
    torch::Tensor route_weights,
    torch::Tensor hot_slot_map,
    torch::Tensor w1_fp4,
    torch::Tensor w1_bs,
    torch::Tensor w2_fp4,
    torch::Tensor w2_bs,
    torch::Tensor local_ids,
    torch::Tensor local_weights,
    int64_t layer_id,
    int64_t hot_slots
) {
    const int32_t T = static_cast<int32_t>(route_ids.size(0));
    const int32_t K = static_cast<int32_t>(route_ids.size(1));
    const int32_t H = static_cast<int32_t>(x_bf16.size(1));
    const int32_t E = static_cast<int32_t>(hot_slot_map.size(0));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_moe_dispatch_v4_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr<at::BFloat16>()),
        route_ids.data_ptr<int32_t>(),
        route_weights.data_ptr<float>(),
        hot_slot_map.data_ptr<int32_t>(),
        w1_fp4.data_ptr(),
        w1_bs.data_ptr(),
        w2_fp4.data_ptr(),
        w2_bs.data_ptr(),
        local_ids.data_ptr<int32_t>(),
        local_weights.data_ptr<float>(),
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(hot_slots),
        T, K, H, E
    );
}

// Tiny one-shot helper published alongside `hybrid_moe_dispatch_v4` when Phase 3 `stage_prefill` +
// Phase 3.5 `dynamic_hot_swap` are BOTH enabled: publishes contiguous 2D tile pointers so Rust
// maintains a 100% bijection between `hot_slot_map` and `tile_maps[0..num_tiles-1]`.
__global__ void hybrid_publish_tiles_kernel(
    XFlareMailbox* __restrict__ mb,
    const int32_t* __restrict__ tile_eids_2d,
    const int32_t* __restrict__ tile_maps_2d,
    int32_t layer_id,
    int32_t num_tiles,
    int32_t tile_size
) {
    if (threadIdx.x != 0) return;
    if (layer_id < 0 || layer_id >= static_cast<int32_t>(MAX_HOT_LAYERS)) return;
    if (mb->layer_tiles[layer_id].initialized != 0u) return;
    if (ld_acq_sys_u32(&mb->abort.magic) != MAILBOX_MAGIC) return;
    mb->layer_tiles[layer_id].tile_eids_ptr = reinterpret_cast<uint64_t>(tile_eids_2d);
    mb->layer_tiles[layer_id].tile_maps_ptr = reinterpret_cast<uint64_t>(tile_maps_2d);
    mb->layer_tiles[layer_id].num_tiles = static_cast<uint32_t>(num_tiles);
    mb->layer_tiles[layer_id].tile_size = static_cast<uint32_t>(tile_size);
    __threadfence_system();
    st_rel_sys_u32(&mb->layer_tiles[layer_id].initialized, 1u);
}

void hybrid_moe_dispatch_v5(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor x_bf16,
    torch::Tensor route_ids,
    torch::Tensor route_weights,
    torch::Tensor hot_slot_map,
    torch::Tensor w1_fp4,
    torch::Tensor w1_bs,
    torch::Tensor w2_fp4,
    torch::Tensor w2_bs,
    torch::Tensor tile_eids_2d,
    torch::Tensor tile_maps_2d,
    torch::Tensor local_ids,
    torch::Tensor local_weights,
    int64_t layer_id,
    int64_t hot_slots
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_publish_tiles_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        tile_eids_2d.data_ptr<int32_t>(),
        tile_maps_2d.data_ptr<int32_t>(),
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(tile_eids_2d.size(0)),
        static_cast<int32_t>(tile_eids_2d.size(1))
    );
    hybrid_moe_dispatch_v4(
        mailbox_u8, dev_seq_state, x_bf16, route_ids, route_weights,
        hot_slot_map, w1_fp4, w1_bs, w2_fp4, w2_bs, local_ids, local_weights,
        layer_id, hot_slots
    );
}

// Phase 3.6 ABI v6: Direct Hardware-Copy-Engine DMA request into double-buffered GPU VRAM stage_buf[buf_id].
// Publishes the 8 GPU VRAM staging pointers once and asks Rust StageDmaEngine to repack into Socket-0
// MPOL_INTERLEAVE(Node 0..3) pinned RAM (232 GB/s) and `cuMemcpyHtoDAsync` directly to GPU VRAM!
__global__ void hybrid_stage_dma_request_kernel(
    XFlareMailbox* __restrict__ mb,
    uint64_t* __restrict__ dev_seq_state,
    const int32_t* __restrict__ tile_expert_ids,
    const int32_t* __restrict__ next_tile_expert_ids,
    const void* __restrict__ s0_w1, const void* __restrict__ s0_s1,
    const void* __restrict__ s0_w2, const void* __restrict__ s0_s2,
    const void* __restrict__ s1_w1, const void* __restrict__ s1_s1,
    const void* __restrict__ s1_w2, const void* __restrict__ s1_s2,
    int32_t n_experts,
    int32_t has_next,
    int32_t layer_id,
    int32_t buf_id
) {
    if (threadIdx.x != 0) return;
    if (ld_acq_sys_u32(&mb->abort.magic) != MAILBOX_MAGIC || n_experts <= 0) {
        dev_seq_state[1] = 0ULL;
        return;
    }
    if (mb->stage_bufs.w1_fp4_ptr[0] == 0ULL) {
        mb->stage_bufs.w1_fp4_ptr[0] = reinterpret_cast<uint64_t>(s0_w1);
        mb->stage_bufs.w1_bs_ptr[0]  = reinterpret_cast<uint64_t>(s0_s1);
        mb->stage_bufs.w2_fp4_ptr[0] = reinterpret_cast<uint64_t>(s0_w2);
        mb->stage_bufs.w2_bs_ptr[0]  = reinterpret_cast<uint64_t>(s0_s2);
        mb->stage_bufs.w1_fp4_ptr[1] = reinterpret_cast<uint64_t>(s1_w1);
        mb->stage_bufs.w1_bs_ptr[1]  = reinterpret_cast<uint64_t>(s1_s1);
        mb->stage_bufs.w2_fp4_ptr[1] = reinterpret_cast<uint64_t>(s1_w2);
        mb->stage_bufs.w2_bs_ptr[1]  = reinterpret_cast<uint64_t>(s1_s2);
    }
    const int32_t cnt = min(n_experts, 16);
    int32_t valid = 0;
    for (int i = 0; i < cnt; ++i) {
        int32_t eid = __ldcg(&tile_expert_ids[i]);
        if (eid >= 0) {
            CpuRoute r;
            r.expert_id = static_cast<uint16_t>(eid);
            r.token_id = static_cast<uint8_t>(i); // slot in current tile [0..15]
            r.flags = 0u;
            r.weight = 1.0f;
            mb->routes[valid++] = r;
        }
    }
    // Optional lookahead tile packed in routes[valid..] with flags=1 so Rust repacks tile (t+1)
    // in parallel WHILE Hardware Copy Engine DMAs tile t -> 100% PCIe 5.0 54.9 GB/s line rate!
    if (has_next) {
        const uint8_t next_flag = (has_next == 2) ? 3u : ((has_next == 3) ? 5u : 1u);
        for (int i = 0; i < cnt; ++i) {
            int32_t eid = __ldcg(&next_tile_expert_ids[i]);
            if (eid >= 0) {
                CpuRoute r;
                r.expert_id = static_cast<uint16_t>(eid);
                r.token_id = static_cast<uint8_t>(i);
                r.flags = next_flag; // 1=same layer, 3=layer+1 tile0, 5=layer0 tile0 (next chunk)
                r.weight = 1.0f;
                mb->routes[valid++] = r;
            }
        }
    }
    uint64_t next_seq = dev_seq_state[0] + 1ULL;
    dev_seq_state[0] = next_seq;
    dev_seq_state[1] = next_seq;

    mb->door.cmd = MAILBOX_CMD_STAGE_DMA_TILE;
    mb->door.layer_id = static_cast<uint32_t>(layer_id);
    mb->door.num_tokens = has_next ? 1u : 0u;
    mb->door.num_routes = static_cast<uint32_t>(valid);
    mb->door.hidden_size = 0u;
    mb->door.flags = static_cast<uint32_t>(buf_id & 1);

    __threadfence_system();
    st_rel_sys_u64(&mb->door.doorbell_seq, next_seq);
}

void hybrid_stage_dma_request(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor tile_expert_ids,
    torch::Tensor next_tile_expert_ids,
    torch::Tensor s0_w1, torch::Tensor s0_s1, torch::Tensor s0_w2, torch::Tensor s0_s2,
    torch::Tensor s1_w1, torch::Tensor s1_s1, torch::Tensor s1_w2, torch::Tensor s1_s2,
    int64_t has_next,
    int64_t layer_id,
    int64_t buf_id
) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_stage_dma_request_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>()),
        reinterpret_cast<uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        tile_expert_ids.data_ptr<int32_t>(),
        next_tile_expert_ids.data_ptr<int32_t>(),
        s0_w1.data_ptr(), s0_s1.data_ptr(), s0_w2.data_ptr(), s0_s2.data_ptr(),
        s1_w1.data_ptr(), s1_s1.data_ptr(), s1_w2.data_ptr(), s1_s2.data_ptr(),
        static_cast<int32_t>(tile_expert_ids.numel()),
        static_cast<int32_t>(has_next),
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(buf_id)
    );
}

// P6.3 Single-Pass Bit-Exact SM120 BF16 -> MXFP8 (E4M3FN + UE8M0 block-32) Quantizer.
// Matches `b12x._lib.intrinsics.quantization.quantize_block_fp8_mx` (`pow2_ceil_ue8m0(max_abs / 448.0)`
// + `cvt.rn.satfinite.e4m3x2.f32`). Eliminates 21/22 redundant BF16->MXFP8 passes in Layer-Major prefill!
__global__ void hybrid_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scales,
    int64_t total_blocks
) {
    // 4 threads per 32-element block (each thread loads 8 BF16 = 16 B uint4 -> 100% coalesced 128B warp reads!)
    const int64_t tid_blocks = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 2) + (threadIdx.x >> 2);
    const int64_t stride_blocks = static_cast<int64_t>(gridDim.x) * (blockDim.x >> 2);
    const int lane4 = threadIdx.x & 3;
    for (int64_t blk = tid_blocks; blk < total_blocks; blk += stride_blocks) {
        const uint4 raw = reinterpret_cast<const uint4*>(src + blk * 32)[lane4];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
            fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
        );
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        const float scale_f = amax * (1.0f / 448.0f);
        uint8_t scale_byte = 127u;
        float inv_scale = 0.0f;
        if (scale_f > 0.0f) {
            uint32_t bits = __float_as_uint(scale_f);
            uint32_t exp = (bits >> 23) & 0xFFu;
            if ((bits & 0x007FFFFFu) != 0u) {
                exp += 1u;
            }
            if (exp == 0u) {
                exp = 1u;
            }
            if (exp > 254u) {
                exp = 254u;
            }
            scale_byte = static_cast<uint8_t>(exp);
            inv_scale = (exp == 254u)
                ? __uint_as_float(0x00400000u)
                : __uint_as_float((254u - exp) << 23);
        }

        const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(
            make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(
            make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
            make_float2(f2.x * inv_scale, f2.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t q3 = __nv_cvt_float2_to_fp8x2(
            make_float2(f3.x * inv_scale, f3.y * inv_scale), __NV_SATFINITE, __NV_E4M3);

        uint2 packed;
        packed.x = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        packed.y = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
        reinterpret_cast<uint2*>(out_fp8 + blk * 32)[lane4] = packed;
        if (lane4 == 0) {
            out_scales[blk] = scale_byte;
        }
    }
}

void hybrid_quantize_bf16_to_mxfp8(
    torch::Tensor x_bf16,
    torch::Tensor out_fp8,
    torch::Tensor out_scales
) {
    const int64_t total_elems = x_bf16.numel();
    const int64_t total_blocks = total_elems / 32;
    if (total_blocks <= 0) return;
    constexpr int threads = 256;
    constexpr int blocks_per_cta = threads / 4;
    const int64_t grid_n = (total_blocks + blocks_per_cta - 1) / blocks_per_cta;
    const int grid = static_cast<int>(grid_n < 65535 ? grid_n : 65535);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hybrid_quantize_bf16_to_mxfp8_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
        reinterpret_cast<uint8_t*>(out_scales.data_ptr()),
        total_blocks
    );
}

} // namespace xflare

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hybrid_moe_dispatch", &xflare::hybrid_moe_dispatch, "XFlare SM120 Hybrid MoE Dispatch (T<=256)");
    m.def("hybrid_moe_dispatch_v4", &xflare::hybrid_moe_dispatch_v4, "XFlare SM120 Hybrid MoE Dispatch v4 (Dynamic Hot-Slot Pointers + Hit Telemetry)");
    m.def("hybrid_moe_dispatch_v5", &xflare::hybrid_moe_dispatch_v5, "XFlare SM120 Hybrid MoE Dispatch v5 (Unified 16K Stage Prefill + Dynamic Hot-Slot Swap)");
    m.def("hybrid_moe_combine", &xflare::hybrid_moe_combine, "XFlare SM120 Hybrid MoE Timeout-Guarded Combine (T<=256)");
    m.def("hybrid_moe_chunked_cpu", &xflare::hybrid_moe_chunked_cpu, "XFlare SM120 Hybrid MoE Chunked Prefill CPU Misses (T>256)");
    m.def("hybrid_stage_request", &xflare::hybrid_stage_request, "XFlare Phase 3 Async CPU Stage Tile Request");
    m.def("hybrid_stage_dma_request", &xflare::hybrid_stage_dma_request, "XFlare Phase 3.6 Direct Hardware Copy Engine Stage DMA Request");
    m.def("hybrid_stage_wait", &xflare::hybrid_stage_wait, "XFlare Phase 3 Wait for Staged Tile Ready");
    m.def("hybrid_stage_copy_to_gpu", &xflare::hybrid_stage_copy_to_gpu, "XFlare Phase 3 PCIe 5.0 Mapped-Host -> GPU b12x Copy");
    m.def("hybrid_stage_remap", &xflare::hybrid_stage_remap, "XFlare Phase 3 Multi-Block Cold Tile Route Remap");
    m.def("hybrid_quantize_bf16_to_mxfp8", &xflare::hybrid_quantize_bf16_to_mxfp8, "XFlare P6.3 Single-Pass Bit-Exact BF16 -> MXFP8 Quantizer");
}
