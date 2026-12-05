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
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <stdint.h>

namespace xflare {

constexpr uint32_t MAILBOX_MAGIC = 0x58464C52u;
constexpr uint32_t MAILBOX_ABI_VERSION = 3u;
constexpr uint32_t MAX_MAILBOX_TOKENS = 256u;
constexpr uint32_t MAX_MAILBOX_HIDDEN = 5120u;
constexpr uint32_t MAX_MAILBOX_ROUTES = 1536u;
constexpr uint32_t MAILBOX_CMD_MOE_FORWARD = 1u;
constexpr uint32_t MAILBOX_CMD_STAGE_B12X_TILE = 4u;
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

struct alignas(64) XFlareMailbox {
    DoorbellLine door;
    DoneLine done;
    AbortLine abort;
    uint16_t x_bf16[MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN];
    CpuRoute routes[MAX_MAILBOX_ROUTES];
    uint16_t out_bf16[MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN];
};

static_assert(sizeof(DoorbellLine) == 64, "DoorbellLine must be 64B");
static_assert(sizeof(DoneLine) == 64, "DoneLine must be 64B");
static_assert(sizeof(AbortLine) == 64, "AbortLine must be 64B");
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
            if (eid >= 0 && eid < E && wt != 0.0f && hot_slot_map[eid] < 0) {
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
    for (int i = 0; i < cnt; ++i) {
        CpuRoute r;
        r.expert_id = static_cast<uint16_t>(tile_expert_ids[i]);
        r.token_id = static_cast<uint8_t>(i);
        r.flags = 0u;
        r.weight = 1.0f;
        mb->routes[i] = r;
    }
    uint64_t next_seq = dev_seq_state[0] + 1ULL;
    dev_seq_state[0] = next_seq;
    dev_seq_state[1] = next_seq;

    mb->door.cmd = MAILBOX_CMD_STAGE_B12X_TILE;
    mb->door.layer_id = static_cast<uint32_t>(layer_id);
    mb->door.num_tokens = 0u;
    mb->door.num_routes = static_cast<uint32_t>(cnt);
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
        slot = tile_slot_map[eid];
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

} // namespace xflare

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hybrid_moe_dispatch", &xflare::hybrid_moe_dispatch, "XFlare SM120 Hybrid MoE Dispatch (T<=256)");
    m.def("hybrid_moe_combine", &xflare::hybrid_moe_combine, "XFlare SM120 Hybrid MoE Timeout-Guarded Combine (T<=256)");
    m.def("hybrid_moe_chunked_cpu", &xflare::hybrid_moe_chunked_cpu, "XFlare SM120 Hybrid MoE Chunked Prefill CPU Misses (T>256)");
    m.def("hybrid_stage_request", &xflare::hybrid_stage_request, "XFlare Phase 3 Async CPU Stage Tile Request");
    m.def("hybrid_stage_wait", &xflare::hybrid_stage_wait, "XFlare Phase 3 Wait for Staged Tile Ready");
    m.def("hybrid_stage_copy_to_gpu", &xflare::hybrid_stage_copy_to_gpu, "XFlare Phase 3 PCIe 5.0 Mapped-Host -> GPU b12x Copy");
    m.def("hybrid_stage_remap", &xflare::hybrid_stage_remap, "XFlare Phase 3 Multi-Block Cold Tile Route Remap");
}
