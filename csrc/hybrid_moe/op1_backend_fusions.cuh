// SPDX-License-Identifier: Apache-2.0
// XFlare v0.10.0 Model-Agnostic SM120 Backend Fusions (`[P2-1]` & `[P2-2]`):
//   - `[P2-1]` Single-wave `E`-CTA side-stream Pre-Gate cold-expert predictor -> `AbortLine._pad`
//     (100% parameterized by `(T, H, E)`, L2::evict_first on router weights, self-healing
//     `((prev + 1u) % gridDim.x) == 0u` arrival barrier, `st.release.sys.global.u32` publish,
//     0 B local stack / 0 B spill).
//   - `[P2-2]` Cooperative `hybrid_moe_combine_l2_prefetch`: unifies standard + elastic/miss_gpu
//     combine (`extra_out_bf16` optional, strict 0-ULP addition order) with `32 B` full-sector
//     `createpolicy.fractional.L2::evict_last.b64` prefetch of next-layer contiguous MLA weights
//     into SM120 Persisting L2 while Block 0 waits on CPU completion.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace xflare {

__device__ __forceinline__ uint64_t op1_ld_acq_gpu_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ void op1_st_rel_gpu_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val));
}

__device__ __forceinline__ float op1_ld_acq_gpu_f32(const float* ptr) {
    float val;
    asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ void op1_st_rel_gpu_f32(float* ptr, float val) {
    asm volatile("st.release.gpu.global.f32 [%0], %1;" :: "l"(ptr), "f"(val));
}

__device__ __forceinline__ uint32_t op1_atom_add_acq_rel_gpu_u32(uint32_t* ptr) {
    uint32_t prev;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(prev) : "l"(ptr));
    return prev;
}

__device__ __forceinline__ uint64_t op1_policy_evict_first() {
    uint64_t pol = 0ULL;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint64_t op1_policy_evict_last() {
    uint64_t pol = 0ULL;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 op1_ld_global_hint_v4(const uint4* ptr, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
    return v;
}

__device__ __forceinline__ uint32_t op1_bf162_add_rn(uint32_t x, uint32_t y) {
    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
    const float2 fy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y));
    const __nv_bfloat162 r = __float22bfloat162_rn(make_float2(fx.x + fy.x, fx.y + fy.y));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// ============================================================================
// [P2-1] Model-Agnostic Single-Wave `E`-CTA Side-Stream Pre-Gate Predictor
//   - Grid: `gridDim.x = E`, Block: `blockDim.x = 128` (`__launch_bounds__(128, 4)`)
//   - Supports arbitrary `(T, H, E)` (`H % 8 == 0`, `E >= 1`).
//   - Hot-slot skip (`__ldcg(&hot_slot_map[e]) >= 0`) still writes `-1e30f` with
//     GPU release semantics and participates in the monotonic self-healing barrier
//     `((prev + 1u) % gridDim.x) == 0u` (zero reset race, CUDA Graph replay safe).
//   - Router weights are read with `L2::evict_first` so Pre-Gate never evicts
//     MLA weights locked in SM120 Persisting L2.
//   - Last arriving CTA warp 0 extracts Top-8 cold experts and publishes them to
//     `mb->abort._pad[0..7]` with `__threadfence_system()` + `st.release.sys.global.u32`.
// ============================================================================
template <int MAX_T>
__launch_bounds__(128, 4)
__global__ void op1_pregate_fused_top8_kernel(
    XFlareMailbox* __restrict__ mb,
    const __nv_bfloat16* __restrict__ x_bf16,      // [T, H] BF16
    const __nv_bfloat16* __restrict__ w_gate_bf16, // [E, H] BF16
    const int32_t* __restrict__ hot_slot_map,      // [E] >=0 GPU-hot, <0 CPU-cold
    float* __restrict__ d_scores_f32,              // [>= E]
    uint32_t* __restrict__ d_arrive_ctr,           // [1]
    uint32_t* __restrict__ d_pregate_seq,          // [1]
    int32_t layer_id,
    int32_t T,
    int32_t H,
    int32_t E
) {
    // NOTE: Do NOT call `decode_cpu_enabled(mb)` across all `E * 128` threads!
    // `mb` lives in PCIe Mapped-Host RAM; `E * 4` warps issuing `ld.acquire.sys.global.u32`
    // serialize over PCIe (~1.0-1.5 ms/layer!). Instead, check `decode_cpu_enabled(mb)` ONCE
    // on the single last-arriving thread (`lane == 0`) right before publishing to `mb->abort._pad`.
    if (T <= 0 || H <= 0 || E <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x);

    __shared__ float s_warp_dot[4][MAX_T];

    // Hot-slot experts MUST still release-store -1e30f and participate in the barrier.
    if (__ldcg(&hot_slot_map[e]) >= 0) {
        if (tid == 0) {
            op1_st_rel_gpu_f32(&d_scores_f32[e], -1.0e30f);
        }
    } else {
        const uint64_t ef_pol = op1_policy_evict_first();
        const int vec16 = H >> 3;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w_gate_bf16 + static_cast<size_t>(e) * static_cast<size_t>(H)
        );
        float best_t = -1.0e30f;

        for (int t0 = 0; t0 < T; t0 += MAX_T) {
            const int cur_t = (T - t0 < MAX_T) ? (T - t0) : MAX_T;
            float acc[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                acc[t] = 0.0f;
            }
            for (int i = tid; i < vec16; i += 128) {
                const uint4 wv = op1_ld_global_hint_v4(w_row + i, ef_pol);
                const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < cur_t) {
                        const uint4* x_row = reinterpret_cast<const uint4*>(
                            x_bf16 + static_cast<size_t>(t0 + t) * static_cast<size_t>(H)
                        );
                        const uint4 xv = __ldg(x_row + i);
                        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[t] = fmaf(fx0.x, fw0.x, acc[t]);
                        acc[t] = fmaf(fx0.y, fw0.y, acc[t]);
                        acc[t] = fmaf(fx1.x, fw1.x, acc[t]);
                        acc[t] = fmaf(fx1.y, fw1.y, acc[t]);
                        acc[t] = fmaf(fx2.x, fw2.x, acc[t]);
                        acc[t] = fmaf(fx2.y, fw2.y, acc[t]);
                        acc[t] = fmaf(fx3.x, fw3.x, acc[t]);
                        acc[t] = fmaf(fx3.y, fw3.y, acc[t]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < cur_t) {
                    float v = acc[t];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    }
                    if (lane == 0) {
                        s_warp_dot[warp][t] = v;
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < cur_t) {
                        const float s = s_warp_dot[0][t] + s_warp_dot[1][t] + s_warp_dot[2][t] + s_warp_dot[3][t];
                        if (s > best_t) {
                            best_t = s;
                        }
                    }
                }
            }
            if (t0 + MAX_T < T) {
                __syncthreads();
            }
        }
        if (tid == 0) {
            op1_st_rel_gpu_f32(&d_scores_f32[e], best_t);
        }
    }
    __syncthreads();

    __shared__ uint32_t s_is_last;
    if (tid == 0) {
        const uint32_t prev = op1_atom_add_acq_rel_gpu_u32(d_arrive_ctr);
        s_is_last = (((prev + 1u) % gridDim.x) == 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last || warp != 0) {
        return;
    }

    uint16_t top8[8];
    uint32_t found = 0u;
    if (E <= 512) {
        float sc[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = lane + (j << 5);
            sc[j] = (idx < E) ? op1_ld_acq_gpu_f32(&d_scores_f32[idx]) : -1.0e30f;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float gmax = -1.0e30f;
            int gid = -1;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (sc[j] > gmax) {
                    gmax = sc[j];
                    gid = lane + (j << 5);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gmax, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, gid, off);
                if (ov > gmax || (ov == gmax && oi < gid)) {
                    gmax = ov;
                    gid = oi;
                }
            }
            const bool valid = (gid >= 0 && gmax > -1.0e29f);
            top8[k] = valid ? static_cast<uint16_t>(gid) : 0u;
            if (valid) {
                found += 1u;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((lane + (j << 5)) == gid) {
                        sc[j] = -1.0e30f;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float gmax = -1.0e30f;
            int gid = -1;
            for (int idx = lane; idx < E; idx += 32) {
                const float v = op1_ld_acq_gpu_f32(&d_scores_f32[idx]);
                if (v > gmax) {
                    gmax = v;
                    gid = idx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gmax, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, gid, off);
                if (ov > gmax || (ov == gmax && oi < gid)) {
                    gmax = ov;
                    gid = oi;
                }
            }
            const bool valid = (gid >= 0 && gmax > -1.0e29f);
            top8[k] = valid ? static_cast<uint16_t>(gid) : 0u;
            if (valid) {
                found += 1u;
                if (lane == 0) {
                    op1_st_rel_gpu_f32(&d_scores_f32[gid], -1.0e30f);
                }
                __syncwarp();
            }
        }
    }

    if (lane == 0 && found > 0u && decode_cpu_enabled(mb)) {
        uint32_t* pad = mb->abort._pad;
        const uint4 p0 = make_uint4(
            static_cast<uint32_t>(top8[0]) | (static_cast<uint32_t>(top8[1]) << 16),
            static_cast<uint32_t>(top8[2]) | (static_cast<uint32_t>(top8[3]) << 16),
            static_cast<uint32_t>(top8[4]) | (static_cast<uint32_t>(top8[5]) << 16),
            static_cast<uint32_t>(top8[6]) | (static_cast<uint32_t>(top8[7]) << 16)
        );
        const uint2 p1 = make_uint2(static_cast<uint32_t>(layer_id), found);
        const uint32_t next_seq = (*d_pregate_seq) + 1u;
        *d_pregate_seq = next_seq;
        asm volatile(
            "st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
            :: "l"(&pad[0]), "r"(p0.x), "r"(p0.y), "r"(p0.z), "r"(p0.w)
            : "memory"
        );
        asm volatile(
            "st.volatile.global.v2.u32 [%0], {%1, %2};"
            :: "l"(&pad[4]), "r"(p1.x), "r"(p1.y)
            : "memory"
        );
        __threadfence_system();
        st_rel_sys_u32(&pad[7], next_seq);
    }
}

// ============================================================================
// [P2-2] Cooperative `hybrid_moe_combine_l2_prefetch`
//   - Blocks `0 .. n_comb-1`: wait on CPU `mb->done.done_seq` (Block 0 only,
//     signaling GPU L2 `dev_seq_state[2]`) and fuse `out += [extra] + cpu` in
//     strict 0-ULP order matching `hybrid_moe_combine` / `hybrid_moe_combine_elastic`.
//   - Blocks `n_comb .. gridDim.x-1`: stream `next_w{0,1,2}` at 32 B full-sector
//     stride using `createpolicy.fractional.L2::evict_last.b64` into SM120
//     Persisting L2, aborting within <0.4 us once Block 0 signals `dev_seq_state[2]`.
// ============================================================================
__launch_bounds__(256, 2)
__global__ void op1_combine_l2_prefetch_kernel(
    XFlareMailbox* __restrict__ mb,
    uint64_t* __restrict__ dev_seq_state,        // [>= 16]: [0]=mono, [1]=active, [2]=done_sig, [3]=ok, [4]=mv, [5..8]=mask
    __nv_bfloat16* __restrict__ out_bf16,        // [T, H]
    const __nv_bfloat16* __restrict__ extra_bf16,// [T, H] optional (elastic / miss_gpu)
    const uint4* __restrict__ w0_ptr,
    uint64_t w0_sec32,
    const uint4* __restrict__ w1_ptr,
    uint64_t w1_sec32,
    const uint4* __restrict__ w2_ptr,
    uint64_t w2_sec32,
    uint32_t* __restrict__ l2_sink_u32,
    int32_t T,
    int32_t H,
    int32_t n_comb,
    uint64_t timeout_ns
) {
    const int tid = static_cast<int>(threadIdx.x);

    if (static_cast<int>(blockIdx.x) < n_comb) {
        __shared__ int s_ok;
        __shared__ int s_mask_valid;
        __shared__ uint64_t s_tok_mask[4];

        if (tid == 0) {
            const uint64_t expected = dev_seq_state[1];
            if (static_cast<int>(blockIdx.x) == 0) {
                if (expected == 0ULL) {
                    s_ok = 0;
                    s_mask_valid = 0;
                } else {
                    const uint64_t t_start = read_globaltimer_ns();
                    const bool cpu_early = (ld_acq_sys_u64(&mb->done.done_seq) >= expected);
                    int ok = 1;
                    if (!cpu_early) {
                        while (ld_acq_sys_u64(&mb->done.done_seq) < expected) {
                            if ((read_globaltimer_ns() - t_start) > timeout_ns) {
                                st_rel_sys_u32(&mb->abort.abort_flag, 1u);
                                st_rel_sys_u32(&mb->done.status, 1u);
                                ok = -1;
                                break;
                            }
                        }
                    }
                    if (ok == 1) {
                        const uint64_t wait_ns = cpu_early ? 0ULL : (read_globaltimer_ns() - t_start);
                        mb->abort.gpu_wait_ns += wait_ns;
                        mb->abort.combine_calls += 1u;
                        if (cpu_early) mb->abort.cpu_early_calls += 1u;
                        __threadfence_system();
                        const int mv = ((mb->door.flags & MAILBOX_FLAG_ACTIVE_TOK_MASK) != 0u) ? 1 : 0;
                        s_mask_valid = mv;
                        dev_seq_state[4] = static_cast<uint64_t>(mv);
                        if (mv) {
                            #pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                const uint64_t mw = mb->door.active_tok_mask[w];
                                s_tok_mask[w] = mw;
                                dev_seq_state[5 + w] = mw;
                            }
                        }
                        dev_seq_state[3] = 1ULL;
                    } else {
                        s_mask_valid = 0;
                        dev_seq_state[3] = 0ULL;
                        dev_seq_state[4] = 0ULL;
                    }
                    op1_st_rel_gpu_u64(&dev_seq_state[2], expected);
                    s_ok = ok;
                }
            } else {
                if (expected == 0ULL) {
                    s_ok = 0;
                    s_mask_valid = 0;
                } else {
                    while (op1_ld_acq_gpu_u64(&dev_seq_state[2]) < expected) {}
                    const int ok = (dev_seq_state[3] == 1ULL) ? 1 : 0;
                    s_ok = ok;
                    if (ok == 1) {
                        const int mv = static_cast<int>(dev_seq_state[4]);
                        s_mask_valid = mv;
                        if (mv) {
                            #pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                s_tok_mask[w] = dev_seq_state[5 + w];
                            }
                        }
                    } else {
                        s_mask_valid = 0;
                    }
                }
            }
        }
        __syncthreads();

        const int row_vec16 = H >> 3;
        const bool has_cpu = (s_ok == 1);
        const int mask_valid = s_mask_valid;
        if (extra_bf16 != nullptr) {
            for (int t = static_cast<int>(blockIdx.x); t < T; t += n_comb) {
                const bool tok_cpu = has_cpu && (!mask_valid || ((s_tok_mask[t >> 6] & (1ULL << (t & 63))) != 0ULL));
                uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(H));
                const uint4* el4 = reinterpret_cast<const uint4*>(extra_bf16 + static_cast<size_t>(t) * static_cast<size_t>(H));
                if (tok_cpu) {
                    const uint4* cp4 = reinterpret_cast<const uint4*>(mb->out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(H));
                    for (int i = tid; i < row_vec16; i += blockDim.x) {
                        const uint4 a = dst4[i];
                        const uint4 e = el4[i];
                        const uint4 c = cp4[i];
                        uint4 res;
                        res.x = op1_bf162_add_rn(op1_bf162_add_rn(a.x, e.x), c.x);
                        res.y = op1_bf162_add_rn(op1_bf162_add_rn(a.y, e.y), c.y);
                        res.z = op1_bf162_add_rn(op1_bf162_add_rn(a.z, e.z), c.z);
                        res.w = op1_bf162_add_rn(op1_bf162_add_rn(a.w, e.w), c.w);
                        dst4[i] = res;
                    }
                } else {
                    for (int i = tid; i < row_vec16; i += blockDim.x) {
                        const uint4 a = dst4[i];
                        const uint4 e = el4[i];
                        uint4 res;
                        res.x = op1_bf162_add_rn(a.x, e.x);
                        res.y = op1_bf162_add_rn(a.y, e.y);
                        res.z = op1_bf162_add_rn(a.z, e.z);
                        res.w = op1_bf162_add_rn(a.w, e.w);
                        dst4[i] = res;
                    }
                }
            }
        } else if (has_cpu) {
            for (int t = static_cast<int>(blockIdx.x); t < T; t += n_comb) {
                if (mask_valid && ((s_tok_mask[t >> 6] & (1ULL << (t & 63))) == 0ULL)) {
                    continue;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(H));
                const uint4* cp4 = reinterpret_cast<const uint4*>(mb->out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(H));
                for (int i = tid; i < row_vec16; i += blockDim.x) {
                    const uint4 a = dst4[i];
                    const uint4 c = cp4[i];
                    uint4 res;
                    res.x = op1_bf162_add_rn(a.x, c.x);
                    res.y = op1_bf162_add_rn(a.y, c.y);
                    res.z = op1_bf162_add_rn(a.z, c.z);
                    res.w = op1_bf162_add_rn(a.w, c.w);
                    dst4[i] = res;
                }
            }
        }
        return;
    }

    // Prefetch CTAs (`n_comb .. gridDim.x - 1`): 32 B full-sector Persisting L2::evict_last sweep.
    const uint64_t total_sec = w0_sec32 + w1_sec32 + w2_sec32;
    if (total_sec == 0ULL) {
        return;
    }

    __shared__ uint64_t s_expected;
    __shared__ int s_stop;
    if (tid == 0) {
        const uint64_t exp = dev_seq_state[1];
        s_expected = exp;
        s_stop = (exp == 0ULL) ? 1 : 0;
    }
    __syncthreads();
    if (s_stop) {
        return;
    }

    const uint64_t expected = s_expected;
    const uint64_t el_pol = op1_policy_evict_last();
    const uint64_t p_bid = static_cast<uint64_t>(static_cast<int>(blockIdx.x) - n_comb);
    const uint64_t p_grid = static_cast<uint64_t>(static_cast<int>(gridDim.x) - n_comb);
    const uint64_t w01_sec = w0_sec32 + w1_sec32;
    uint32_t acc = 0u;

    auto fetch_sec = [&](uint64_t s) -> uint32_t {
        uint4 v;
        if (s < w0_sec32) {
            v = op1_ld_global_hint_v4(w0_ptr + (s << 1), el_pol);
        } else if (s < w01_sec) {
            v = op1_ld_global_hint_v4(w1_ptr + ((s - w0_sec32) << 1), el_pol);
        } else {
            v = op1_ld_global_hint_v4(w2_ptr + ((s - w01_sec) << 1), el_pol);
        }
        return v.x;
    };

    // Wave 0 (~1.8-2.0 MiB) runs concurrently with Block 0..n_comb-1 BF16 combine.
    constexpr uint64_t WAVE0_SECS = 1024ULL;
    const uint64_t wave0_total = p_grid * WAVE0_SECS;
    {
        const uint64_t base0 = p_bid * WAVE0_SECS;
        const uint64_t end0 = (base0 + WAVE0_SECS < total_sec) ? (base0 + WAVE0_SECS) : total_sec;
        for (uint64_t s = base0 + static_cast<uint64_t>(tid); s < end0; s += blockDim.x) {
            acc ^= fetch_sec(s);
        }
    }

    // Subsequent sub-waves check GPU-L2 `dev_seq_state[2]` every 8 KiB/CTA (~0.4 us stop latency).
    constexpr uint64_t SUB_SECS = 256ULL;
    const uint64_t sub_per_wave = p_grid * SUB_SECS;
    for (uint64_t wave = wave0_total; wave < total_sec; wave += sub_per_wave) {
        if (tid == 0) {
            s_stop = (op1_ld_acq_gpu_u64(&dev_seq_state[2]) >= expected) ? 1 : 0;
        }
        __syncthreads();
        if (s_stop) {
            break;
        }
        const uint64_t s = wave + p_bid * SUB_SECS + static_cast<uint64_t>(tid);
        if (s < total_sec) {
            acc ^= fetch_sec(s);
        }
    }

    if (l2_sink_u32 != nullptr && acc == 0xDEADBEEFu && tid == 0) {
        atomicXor(l2_sink_u32, acc);
    }
}

inline int op1_cached_sm_count(int dev) {
    static int cache[64] = {0};
    if (dev >= 0 && dev < 64 && cache[dev] > 0) {
        return cache[dev];
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        sms = 64;
    }
    if (dev >= 0 && dev < 64) {
        cache[dev] = sms;
    }
    return sms;
}

inline void op1_extract_aligned_sec32(
    const std::optional<torch::Tensor>& maybe_t,
    const uint4*& out_ptr,
    uint64_t& out_sec32
) {
    out_ptr = nullptr;
    out_sec32 = 0ULL;
    if (!maybe_t.has_value() || !maybe_t->defined() || !maybe_t->is_cuda()) {
        return;
    }
    const size_t nbytes = static_cast<size_t>(maybe_t->nbytes());
    if (nbytes < 32u) {
        return;
    }
    uintptr_t addr = reinterpret_cast<uintptr_t>(maybe_t->data_ptr());
    const size_t mis = static_cast<size_t>((16u - (addr & 15u)) & 15u);
    if (nbytes <= mis + 31u) {
        return;
    }
    out_ptr = reinterpret_cast<const uint4*>(addr + mis);
    out_sec32 = static_cast<uint64_t>((nbytes - mis) >> 5);
}

inline void op1_pregate_start(
    torch::Tensor mailbox_u8,
    torch::Tensor x_bf16,
    torch::Tensor w_gate_bf16,
    torch::Tensor hot_slot_map,
    torch::Tensor scores_f32,
    torch::Tensor arrive_ctr,
    torch::Tensor pregate_seq_state,
    int64_t layer_id
) {
    TORCH_CHECK(
        mailbox_u8.is_cuda() && mailbox_u8.nbytes() >= sizeof(XFlareMailbox),
        "xflare op1_pregate_start: invalid mailbox_u8"
    );
    TORCH_CHECK(
        x_bf16.is_cuda() && x_bf16.dim() == 2 && x_bf16.scalar_type() == at::kBFloat16 && x_bf16.is_contiguous(),
        "xflare op1_pregate_start: x_bf16 must be contiguous 2D BF16 CUDA tensor"
    );
    TORCH_CHECK(
        w_gate_bf16.is_cuda() && w_gate_bf16.dim() == 2 && w_gate_bf16.scalar_type() == at::kBFloat16 && w_gate_bf16.is_contiguous(),
        "xflare op1_pregate_start: w_gate_bf16 must be contiguous 2D BF16 CUDA tensor"
    );
    const int32_t T = static_cast<int32_t>(x_bf16.size(0));
    const int32_t H = static_cast<int32_t>(x_bf16.size(1));
    const int32_t E = static_cast<int32_t>(w_gate_bf16.size(0));
    TORCH_CHECK(
        w_gate_bf16.size(1) == H && (H % 8) == 0,
        "xflare op1_pregate_start: H mismatch or not 8-aligned (x H=", H, ", w H=", w_gate_bf16.size(1), ")"
    );
    TORCH_CHECK(
        hot_slot_map.is_cuda() && hot_slot_map.numel() >= E,
        "xflare op1_pregate_start: hot_slot_map too small"
    );
    TORCH_CHECK(
        scores_f32.is_cuda() && scores_f32.numel() >= E,
        "xflare op1_pregate_start: scores_f32 too small"
    );
    TORCH_CHECK(
        arrive_ctr.is_cuda() && arrive_ctr.numel() >= 1,
        "xflare op1_pregate_start: arrive_ctr too small"
    );
    TORCH_CHECK(
        pregate_seq_state.is_cuda() && pregate_seq_state.numel() >= 1,
        "xflare op1_pregate_start: pregate_seq_state too small"
    );
    if (T <= 0 || E <= 0) {
        return;
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* mb = reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>());
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_gate_bf16.data_ptr());
    const auto* hmap_ptr = hot_slot_map.data_ptr<int32_t>();
    auto* sc_ptr = scores_f32.data_ptr<float>();
    auto* ctr_ptr = reinterpret_cast<uint32_t*>(arrive_ctr.data_ptr<int32_t>());
    auto* seq_ptr = reinterpret_cast<uint32_t*>(pregate_seq_state.data_ptr<int32_t>());

    if (T <= 1) {
        op1_pregate_fused_top8_kernel<1><<<E, 128, 0, stream>>>(
            mb, x_ptr, w_ptr, hmap_ptr, sc_ptr, ctr_ptr, seq_ptr, static_cast<int32_t>(layer_id), T, H, E
        );
    } else if (T <= 2) {
        op1_pregate_fused_top8_kernel<2><<<E, 128, 0, stream>>>(
            mb, x_ptr, w_ptr, hmap_ptr, sc_ptr, ctr_ptr, seq_ptr, static_cast<int32_t>(layer_id), T, H, E
        );
    } else if (T <= 4) {
        op1_pregate_fused_top8_kernel<4><<<E, 128, 0, stream>>>(
            mb, x_ptr, w_ptr, hmap_ptr, sc_ptr, ctr_ptr, seq_ptr, static_cast<int32_t>(layer_id), T, H, E
        );
    } else {
        op1_pregate_fused_top8_kernel<8><<<E, 128, 0, stream>>>(
            mb, x_ptr, w_ptr, hmap_ptr, sc_ptr, ctr_ptr, seq_ptr, static_cast<int32_t>(layer_id), T, H, E
        );
    }
}

inline void hybrid_moe_combine_l2_prefetch(
    torch::Tensor mailbox_u8,
    torch::Tensor dev_seq_state,
    torch::Tensor out_bf16,
    std::optional<torch::Tensor> extra_out_bf16,
    std::optional<torch::Tensor> next_w0,
    std::optional<torch::Tensor> next_w1,
    std::optional<torch::Tensor> next_w2,
    torch::Tensor l2_sink_i32,
    int64_t timeout_ns
) {
    TORCH_CHECK(
        mailbox_u8.is_cuda() && mailbox_u8.nbytes() >= sizeof(XFlareMailbox),
        "xflare hybrid_moe_combine_l2_prefetch: invalid mailbox_u8"
    );
    TORCH_CHECK(
        dev_seq_state.is_cuda() && dev_seq_state.numel() >= 16,
        "xflare hybrid_moe_combine_l2_prefetch: dev_seq_state requires >= 16 int64 elements"
    );
    TORCH_CHECK(
        out_bf16.is_cuda() && out_bf16.dim() == 2 && out_bf16.scalar_type() == at::kBFloat16 && out_bf16.is_contiguous(),
        "xflare hybrid_moe_combine_l2_prefetch: out_bf16 must be contiguous 2D BF16 CUDA tensor"
    );
    const int32_t T = static_cast<int32_t>(out_bf16.size(0));
    const int32_t H = static_cast<int32_t>(out_bf16.size(1));
    check_decode_mailbox_dims(T, H);
    if (T == 0) {
        return;
    }

    const __nv_bfloat16* extra_ptr = nullptr;
    if (extra_out_bf16.has_value() && extra_out_bf16->defined()) {
        TORCH_CHECK(
            extra_out_bf16->is_cuda() && extra_out_bf16->is_contiguous()
                && extra_out_bf16->size(0) == T && extra_out_bf16->size(1) == H
                && extra_out_bf16->scalar_type() == at::kBFloat16,
            "xflare hybrid_moe_combine_l2_prefetch: extra_out_bf16 shape/dtype mismatch"
        );
        extra_ptr = reinterpret_cast<const __nv_bfloat16*>(extra_out_bf16->data_ptr());
    }

    const uint4* w0_ptr = nullptr;
    uint64_t w0_sec32 = 0ULL;
    const uint4* w1_ptr = nullptr;
    uint64_t w1_sec32 = 0ULL;
    const uint4* w2_ptr = nullptr;
    uint64_t w2_sec32 = 0ULL;
    op1_extract_aligned_sec32(next_w0, w0_ptr, w0_sec32);
    op1_extract_aligned_sec32(next_w1, w1_ptr, w1_sec32);
    op1_extract_aligned_sec32(next_w2, w2_ptr, w2_sec32);

    const int32_t n_comb = std::max<int32_t>(1, std::min<int32_t>(T, 16));
    int32_t n_pref = 0;
    if (w0_sec32 + w1_sec32 + w2_sec32 > 0ULL) {
        const int dev = out_bf16.device().index();
        const int sm_count = op1_cached_sm_count(dev >= 0 ? dev : 0);
        n_pref = std::min<int32_t>(std::max<int32_t>(1, sm_count / 2), 64);
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* mb = reinterpret_cast<XFlareMailbox*>(mailbox_u8.data_ptr<uint8_t>());
    uint32_t* sink_ptr = (l2_sink_i32.is_cuda() && l2_sink_i32.numel() >= 1)
        ? reinterpret_cast<uint32_t*>(l2_sink_i32.data_ptr<int32_t>())
        : nullptr;
    op1_combine_l2_prefetch_kernel<<<n_comb + n_pref, 256, 0, stream>>>(
        mb,
        reinterpret_cast<uint64_t*>(dev_seq_state.data_ptr<int64_t>()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        extra_ptr,
        w0_ptr, w0_sec32,
        w1_ptr, w1_sec32,
        w2_ptr, w2_sec32,
        sink_ptr,
        T,
        H,
        n_comb,
        timeout_ns > 0 ? static_cast<uint64_t>(timeout_ns) : DEFAULT_TIMEOUT_NS
    );
}

} // namespace xflare
