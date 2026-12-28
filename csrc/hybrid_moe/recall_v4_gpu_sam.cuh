// SPDX-License-Identifier: Apache-2.0
// XFlare v0.8.0 Self-Contained SM120a Context Recall v4 Engine (Phase 3 / P4):
//   - 81.01 MiB persistent GPU Full-1M Suffix Automaton + 32 MiB 4-way 6-gram Jump Table (`online_ht6`)
//     + Online Session Bigram/Trigram Soft Log-Prior + 1..3-token Edit-Bridge Leaf Grafting
//   - Zero external `.so` dependencies (`libds41_asm.so` eliminated), zero upstream Helios patches
//   - `>1M` wraparound `v.edges` + `v.edge_next` + `online_ht6` zero-clear guard (zero stale state cycles)
//   - Packed multi-row prefill ingestion (`launch_ingest_prefill_packed`) so v3.6 kernels are 0% reachable
//   - Strict bitmask separation: low bits `0..7` (`mf_low = mf & 0xFFu`) control ablation flags while
//     `bit 8` (`SAM_MODE_FLAG_V4_GPU_SAM = 1u << 8`) marks the active tier without disabling GPU SAM
//   - Zero PCIe mirror traffic when `--rest-repo` is unmounted (`ctrl->enabled == 0`): per-slot last-hit
//     state resides inside GPU VRAM (`GpuSamWorkspaceHeader`), guaranteeing 0 prose latency regression.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace xflare_recall_v4 {

static constexpr uint64_t kGpuSamMagic          = 0x5846523453414D31ULL; // "XFR4SAM1"
static constexpr uint32_t kGpuSamMaxTokens      = 1048576u;
static constexpr uint32_t kGpuSamMaxNodes       = 2097156u;
static constexpr uint64_t kGpuSamMaxVramBytes   = 82ULL * 1024ULL * 1024ULL;
static constexpr uint32_t kGpuSamEdgePow2       = 21u;
static constexpr uint32_t kGpuSamEdgeSlots      = (1u << kGpuSamEdgePow2); // 16 MiB edges, 8 MiB edge_next
static constexpr uint32_t kGpuSamEdgeMask       = kGpuSamEdgeSlots - 1u;
static constexpr uint32_t kGpuNgramBuckets      = 131072u;
static constexpr uint32_t kGpuNgramMask         = kGpuNgramBuckets - 1u;
static constexpr uint32_t kGpuHt6Buckets        = 65536u;
static constexpr uint32_t kGpuHt6Mask           = kGpuHt6Buckets - 1u;
static constexpr uint32_t kGpuHt6Entries        = kGpuHt6Buckets * 4u;
static constexpr uint32_t kMaxTrackSlots        = 64u;
static constexpr uint32_t kMaxPackedRows        = 64u;
static constexpr int32_t  kMinRetrievalNgram    = 6;
static constexpr int32_t  kMaxRecallChain       = 16;
static constexpr int32_t  kNarrowMMin           = 4;
static constexpr int32_t  kNarrowMMax           = 6;
static constexpr int32_t  kWideMMin             = 8;
static constexpr int32_t  kWideMMax             = 10;

// Mapped-host lock-free Seqlock recall descriptor layout (matches XFlareMailbox::sam_ctrl @ 6,521,472).
static constexpr uint64_t kMappedRecallCtrlOffset  = 6521472ULL;
static constexpr uint32_t kMappedRecallPrefillToks = 65536u;
static constexpr uint32_t kMappedRecallIngestRing  = 256u;
static constexpr uint32_t kModeFlagMaskLow         = 0xFFu;
static constexpr uint32_t kModeFlagV4GpuSam        = (1u << 8);

struct T8Calibration {
    float   top1_lut[10];
    float   non_top1_lut[10];
    float   marginal_cost_ms;
    float   base_m4_step_ms;
    float   narrow_surv_m5;
    float   narrow_surv_m6;
    float   wide_surv_m10;
    int32_t min_retrieval_ngram;
    float   min_uniqueness;
};

struct GpuSamHit {
    int32_t matched;
    int32_t lcs_len;
    int32_t valid_k;
    int32_t bridge_offset;
    int32_t matched_pos;
    float   uniqueness_score;
    int32_t tokens[kMaxRecallChain];
};

struct alignas(64) HostSeqlockIngestEntry {
    uint64_t entry_seq;
    int64_t  generation;
    int32_t  slot;
    uint32_t kind;
    uint32_t count;
    int32_t  next_pending;
    int32_t  tokens[22];
    uint32_t _pad[2];
};

struct alignas(64) HostSeqlockSlotHint {
    uint64_t seq1;
    int64_t  generation;
    int32_t  expected_pending;
    int32_t  lcs_len;
    int32_t  valid_k;
    uint32_t source_tier;
    int32_t  recalled[16];
    uint32_t extra_meta[6];
    uint64_t seq2;
};

struct alignas(64) HostSeqlockRecallCtrl {
    uint32_t enabled;
    uint32_t trunc_enabled;
    float    tau_b1;
    float    tau_b2;
    float    tau_b4;
    uint32_t mode_flags;
    uint64_t ingest_write_seq;
    uint64_t ingest_read_seq;
    uint64_t sam_hits;
    uint64_t trunc_saved_tokens;
    uint32_t _pad1[2];
    uint64_t prefill_write_seq;
    uint64_t prefill_read_seq;
    int64_t  prefill_generation;
    int32_t  prefill_slot;
    uint32_t prefill_len;
    uint32_t _pad2[8];
    int32_t  prefill_tokens[kMappedRecallPrefillToks];
    HostSeqlockIngestEntry ingest_ring[kMappedRecallIngestRing];
    HostSeqlockSlotHint    hints[kMaxTrackSlots];
};
static_assert(sizeof(HostSeqlockIngestEntry) == 128u, "HostSeqlockIngestEntry size");
static_assert(sizeof(HostSeqlockSlotHint) == 128u, "HostSeqlockSlotHint size");
static_assert(sizeof(HostSeqlockRecallCtrl) == 303232u, "HostSeqlockRecallCtrl size");

struct GpuSamNode {
    uint32_t len_deg;
    int32_t  link;
    uint32_t latest_pos;
    uint32_t prev_pos;
    uint64_t e0_pack;
};
static_assert(sizeof(GpuSamNode) == 24u, "GpuSamNode must be 24 bytes");

struct GpuNgramBucket {
    uint32_t tag;
    uint32_t entries[3];
};
static_assert(sizeof(GpuNgramBucket) == 16u, "GpuNgramBucket must be 16 bytes");

struct alignas(256) GpuSamWorkspaceHeader {
    uint64_t      magic;
    T8Calibration cal;
    int32_t       active_slot;
    int32_t       last_state;
    int64_t       active_generation;
    uint32_t      num_tokens;
    uint32_t      num_nodes;
    uint64_t      total_ingested;
    uint64_t      total_queries;
    uint64_t      total_hits;
    uint32_t      prefill_rsv_base;
    uint32_t      prefill_rsv_len;
    uint32_t      online_ht6_mode;
    uint32_t      pending_clear_ht6;
    uint32_t      packed_num_rows;
    uint32_t      _pad_packed[3];
    uint32_t      packed_row_base[kMaxPackedRows];
    uint32_t      packed_row_qstart[kMaxPackedRows];
    uint32_t      packed_row_len[kMaxPackedRows];
    int32_t       packed_row_slot[kMaxPackedRows];
    int32_t       slot_last_tok[kMaxTrackSlots];
    int32_t       slot_prev_tok[kMaxTrackSlots];
    int64_t       slot_gen[kMaxTrackSlots];
    int32_t       slot_tail_len[kMaxTrackSlots];
    int32_t       slot_tail16[kMaxTrackSlots][16];
    // VRAM-resident last-hit metadata (0 PCIe traffic when host REST is unmounted!)
    int64_t       slot_last_hit_gen[kMaxTrackSlots];
    int32_t       slot_last_hit_pend[kMaxTrackSlots];
    int32_t       slot_last_hit_lcs[kMaxTrackSlots];
    int32_t       slot_last_hit_k[kMaxTrackSlots];
};

static constexpr uint64_t align256_u64(uint64_t x) {
    return (x + 255ULL) & ~255ULL;
}

static constexpr uint64_t kOffHeader   = 0ULL;
static constexpr uint64_t kOffHistory  = align256_u64(sizeof(GpuSamWorkspaceHeader));
static constexpr uint64_t kOffNodes    = align256_u64(kOffHistory + static_cast<uint64_t>(kGpuSamMaxTokens) * sizeof(int32_t));
static constexpr uint64_t kOffEdges    = align256_u64(kOffNodes + static_cast<uint64_t>(kGpuSamMaxNodes) * sizeof(GpuSamNode));
static constexpr uint64_t kOffEdgeNext = align256_u64(kOffEdges + static_cast<uint64_t>(kGpuSamEdgeSlots) * sizeof(uint64_t));
static constexpr uint64_t kOffBigram   = align256_u64(kOffEdgeNext + static_cast<uint64_t>(kGpuSamEdgeSlots) * sizeof(uint32_t));
static constexpr uint64_t kOffTrigram  = align256_u64(kOffBigram + static_cast<uint64_t>(kGpuNgramBuckets) * sizeof(GpuNgramBucket));
static constexpr uint64_t kOffHt6      = align256_u64(kOffTrigram + static_cast<uint64_t>(kGpuNgramBuckets) * sizeof(GpuNgramBucket));
static constexpr uint64_t kTotalGpuSamWsBytes = align256_u64(
    kOffHt6 + static_cast<uint64_t>(kGpuHt6Entries) * sizeof(uint32_t)
);

static constexpr uint32_t kOnlineSamMaxNodes = 655360u;
static constexpr uint64_t kOffOnlineHt6      = align256_u64(kOffNodes + 16ULL * 1024ULL * 1024ULL);
static constexpr uint32_t kOnlineHt6Buckets  = 2097152u; // 32 MiB inside upper v.nodes
static constexpr uint32_t kOnlineHt6Mask     = kOnlineHt6Buckets - 1u;

static_assert(
    kOffNodes + static_cast<uint64_t>(kOnlineSamMaxNodes) * sizeof(GpuSamNode) <= kOffOnlineHt6,
    "Online decode SAM nodes must stay disjoint from 32 MiB online_ht6"
);
static_assert(
    kOffOnlineHt6 + static_cast<uint64_t>(kOnlineHt6Buckets) * 4ULL * sizeof(uint32_t) <= kOffEdges,
    "32 MiB online_ht6 must fit strictly inside upper v.nodes"
);
static_assert(
    kTotalGpuSamWsBytes <= kGpuSamMaxVramBytes,
    "Context Recall v4 GPU SAM workspace MUST be <= 82.0 MiB"
);

struct GpuSamViews {
    GpuSamWorkspaceHeader* hdr;
    int32_t*               history;
    GpuSamNode*            nodes;
    uint64_t*              edges;
    uint32_t*              edge_next;
    GpuNgramBucket*        bigram;
    GpuNgramBucket*        trigram;
    uint32_t*              ht6;
    uint32_t*              online_ht6;
};

struct ConstGpuSamViews {
    const GpuSamWorkspaceHeader* hdr;
    const int32_t*               history;
    const GpuSamNode*            nodes;
    const uint64_t*              edges;
    const uint32_t*              edge_next;
    const GpuNgramBucket*        bigram;
    const GpuNgramBucket*        trigram;
    const uint32_t*              ht6;
    const uint32_t*              online_ht6;
};

__host__ __device__ __forceinline__ GpuSamViews make_views(void* ws) {
    uint8_t* base = reinterpret_cast<uint8_t*>(ws);
    GpuSamViews v;
    v.hdr        = reinterpret_cast<GpuSamWorkspaceHeader*>(base + kOffHeader);
    v.history    = reinterpret_cast<int32_t*>(base + kOffHistory);
    v.nodes      = reinterpret_cast<GpuSamNode*>(base + kOffNodes);
    v.edges      = reinterpret_cast<uint64_t*>(base + kOffEdges);
    v.edge_next  = reinterpret_cast<uint32_t*>(base + kOffEdgeNext);
    v.bigram     = reinterpret_cast<GpuNgramBucket*>(base + kOffBigram);
    v.trigram    = reinterpret_cast<GpuNgramBucket*>(base + kOffTrigram);
    v.ht6        = reinterpret_cast<uint32_t*>(base + kOffHt6);
    v.online_ht6 = reinterpret_cast<uint32_t*>(base + kOffOnlineHt6);
    return v;
}

__host__ __device__ __forceinline__ ConstGpuSamViews make_const_views(const void* ws) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ws);
    ConstGpuSamViews v;
    v.hdr        = reinterpret_cast<const GpuSamWorkspaceHeader*>(base + kOffHeader);
    v.history    = reinterpret_cast<const int32_t*>(base + kOffHistory);
    v.nodes      = reinterpret_cast<const GpuSamNode*>(base + kOffNodes);
    v.edges      = reinterpret_cast<const uint64_t*>(base + kOffEdges);
    v.edge_next  = reinterpret_cast<const uint32_t*>(base + kOffEdgeNext);
    v.bigram     = reinterpret_cast<const GpuNgramBucket*>(base + kOffBigram);
    v.trigram    = reinterpret_cast<const GpuNgramBucket*>(base + kOffTrigram);
    v.ht6        = reinterpret_cast<const uint32_t*>(base + kOffHt6);
    v.online_ht6 = reinterpret_cast<const uint32_t*>(base + kOffOnlineHt6);
    return v;
}

__device__ __forceinline__ uint32_t hash_6gram_u32(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5
) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = (h ^ static_cast<uint32_t>(t0)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t1)) * 0x94d049bb133111ebULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t2)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t3)) * 0x94d049bb133111ebULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t4)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 29;
    h = (h ^ static_cast<uint32_t>(t5)) * 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return static_cast<uint32_t>(h);
}

__device__ __forceinline__ uint32_t ht6_way2(int32_t p1, int32_t p2) {
    uint32_t x = (static_cast<uint32_t>(p1 + 2) * 0x85ebca6bu) ^
                 (static_cast<uint32_t>(p2 + 3) * 0xc2b2ae35u);
    return ((x >> 16) ^ x) & 1u;
}

__device__ __forceinline__ uint32_t node_len(uint32_t len_deg) { return len_deg & 0x00FFFFFFu; }
__device__ __forceinline__ uint32_t node_out_degree(uint32_t len_deg) { return len_deg >> 24; }
__device__ __forceinline__ uint32_t make_len_deg(uint32_t len, uint32_t deg) {
    if (deg > 255u) deg = 255u;
    return (deg << 24) | (len & 0x00FFFFFFu);
}
__device__ __forceinline__ int32_t node_e0_tok(uint64_t e0_pack) {
    const uint32_t t1 = static_cast<uint32_t>(e0_pack & 0x3FFFFULL);
    return (t1 == 0u) ? -1 : static_cast<int32_t>(t1 - 1u);
}
__device__ __forceinline__ uint32_t node_e0_target(uint64_t e0_pack) {
    return static_cast<uint32_t>((e0_pack >> 18) & 0x3FFFFFULL);
}
__device__ __forceinline__ uint32_t node_ovf_head(uint64_t e0_pack) {
    return static_cast<uint32_t>((e0_pack >> 40) & 0x3FFFFFULL);
}
__device__ __forceinline__ uint64_t make_e0_pack(int32_t tok, uint32_t target, uint32_t ovf_head) {
    const uint64_t t1 = (tok < 0) ? 0ULL : static_cast<uint64_t>((tok + 1) & 0x3FFFF);
    return t1 |
           ((static_cast<uint64_t>(target) & 0x3FFFFFULL) << 18) |
           ((static_cast<uint64_t>(ovf_head) & 0x3FFFFFULL) << 40);
}
__device__ __forceinline__ uint64_t pack_gpu_edge(uint32_t state, uint32_t tok, uint32_t target) {
    return (static_cast<uint64_t>(state + 1u) << 40) |
           ((static_cast<uint64_t>(tok) & 0x3FFFFULL) << 22) |
           (static_cast<uint64_t>(target) & 0x3FFFFFULL);
}
__device__ __forceinline__ uint32_t hash_gpu_edge(uint32_t state, uint32_t tok) {
    uint64_t x = (static_cast<uint64_t>(state) << 20) ^ static_cast<uint64_t>(tok * 0x9E3779B1u);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return static_cast<uint32_t>(x) & kGpuSamEdgeMask;
}

__device__ __forceinline__ uint32_t load_acq_sys_u32(const uint32_t* p) {
    uint32_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ uint64_t load_acq_sys_u64(const uint64_t* p) {
    uint64_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
#else
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ uint64_t load_vol_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void store_rel_sys_u64(uint64_t* p, uint64_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ HostSeqlockRecallCtrl* resolve_ctrl(void* d_mailbox_u8, uint64_t mailbox_bytes) {
    if (d_mailbox_u8 == nullptr) return nullptr;
    if (mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
        return reinterpret_cast<HostSeqlockRecallCtrl*>(
            reinterpret_cast<uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
        );
    }
    if (mailbox_bytes >= sizeof(HostSeqlockRecallCtrl)) {
        return reinterpret_cast<HostSeqlockRecallCtrl*>(d_mailbox_u8);
    }
    return nullptr;
}

__device__ __forceinline__ const HostSeqlockRecallCtrl* resolve_const_ctrl(const void* d_mailbox_u8, uint64_t mailbox_bytes) {
    if (d_mailbox_u8 == nullptr) return nullptr;
    if (mailbox_bytes >= kMappedRecallCtrlOffset + sizeof(HostSeqlockRecallCtrl)) {
        return reinterpret_cast<const HostSeqlockRecallCtrl*>(
            reinterpret_cast<const uint8_t*>(d_mailbox_u8) + kMappedRecallCtrlOffset
        );
    }
    if (mailbox_bytes >= sizeof(HostSeqlockRecallCtrl)) {
        return reinterpret_cast<const HostSeqlockRecallCtrl*>(d_mailbox_u8);
    }
    return nullptr;
}

__device__ __forceinline__ int32_t sam_find_edge(
    const GpuSamNode* __restrict__ nodes,
    const uint64_t* __restrict__ edges,
    int32_t state,
    int32_t tok,
    uint32_t num_nodes
) {
    if (state < 0 || static_cast<uint32_t>(state) >= num_nodes || tok < 0 || tok >= 262143) return -1;
    const GpuSamNode nd = nodes[state];
    const int32_t e0t = node_e0_tok(nd.e0_pack);
    if (e0t == tok) {
        const uint32_t tgt = node_e0_target(nd.e0_pack);
        return (tgt > 0u && tgt < num_nodes) ? static_cast<int32_t>(tgt) : -1;
    }
    if (e0t == -1 || node_out_degree(nd.len_deg) <= 1u) return -1;
    const uint32_t ustate = static_cast<uint32_t>(state);
    const uint32_t utok   = static_cast<uint32_t>(tok) & 0x3FFFFu;
    const uint64_t want_hi = (static_cast<uint64_t>(ustate + 1u) << 40) |
                             (static_cast<uint64_t>(utok) << 22);
    uint32_t slot = hash_gpu_edge(ustate, utok);
    for (uint32_t probe = 0; probe < 128u; ++probe) {
        const uint64_t entry = edges[(slot + probe) & kGpuSamEdgeMask];
        if (entry == 0ULL) return -1;
        if ((entry & 0xFFFFFFFFFFC00000ULL) == want_hi) {
            const uint32_t tgt = static_cast<uint32_t>(entry & 0x3FFFFFULL);
            return (tgt > 0u && tgt < num_nodes) ? static_cast<int32_t>(tgt) : -1;
        }
    }
    return -1;
}

__device__ __forceinline__ void sam_set_edge(
    GpuSamNode* __restrict__ nodes,
    uint64_t* __restrict__ edges,
    uint32_t* __restrict__ edge_next,
    int32_t state,
    int32_t tok,
    int32_t target
) {
    GpuSamNode& nd = nodes[state];
    const uint32_t cur_len = node_len(nd.len_deg);
    const uint32_t cur_deg = node_out_degree(nd.len_deg);
    const int32_t  e0t     = node_e0_tok(nd.e0_pack);
    const uint32_t ovf_hd  = node_ovf_head(nd.e0_pack);
    if (e0t == -1) {
        nd.e0_pack = make_e0_pack(tok, static_cast<uint32_t>(target), 0u);
        nd.len_deg = make_len_deg(cur_len, 1u);
        return;
    }
    if (e0t == tok) {
        nd.e0_pack = make_e0_pack(tok, static_cast<uint32_t>(target), ovf_hd);
        return;
    }
    const uint32_t ustate = static_cast<uint32_t>(state);
    const uint32_t utok   = static_cast<uint32_t>(tok) & 0x3FFFFu;
    const uint64_t want_hi = (static_cast<uint64_t>(ustate + 1u) << 40) |
                             (static_cast<uint64_t>(utok) << 22);
    const uint64_t packed = pack_gpu_edge(ustate, utok, static_cast<uint32_t>(target));
    uint32_t slot = hash_gpu_edge(ustate, utok);
    for (uint32_t probe = 0; probe < 128u; ++probe) {
        const uint32_t idx = (slot + probe) & kGpuSamEdgeMask;
        const uint64_t entry = edges[idx];
        if (entry == 0ULL) {
            edges[idx] = packed;
            if (state > 0) {
                edge_next[idx] = ovf_hd;
                nd.e0_pack = make_e0_pack(e0t, node_e0_target(nd.e0_pack), idx + 1u);
            }
            nd.len_deg = make_len_deg(cur_len, cur_deg + 1u);
            return;
        }
        if ((entry & 0xFFFFFFFFFFC00000ULL) == want_hi) {
            edges[idx] = packed;
            return;
        }
    }
}

__device__ __forceinline__ void sam_clone_edges(
    GpuSamNode* __restrict__ nodes,
    uint64_t* __restrict__ edges,
    uint32_t* __restrict__ edge_next,
    int32_t src_state,
    int32_t clone_state
) {
    const GpuSamNode src = nodes[src_state];
    const int32_t e0t = node_e0_tok(src.e0_pack);
    if (e0t < 0) return;
    const uint32_t clone_len = node_len(nodes[clone_state].len_deg);
    nodes[clone_state].e0_pack = make_e0_pack(e0t, node_e0_target(src.e0_pack), 0u);
    nodes[clone_state].len_deg = make_len_deg(clone_len, 1u);

    uint32_t cur_ovf = node_ovf_head(src.e0_pack);
    uint32_t guard = 0u;
    while (cur_ovf != 0u && guard < 256u) {
        const uint32_t idx = cur_ovf - 1u;
        const uint64_t entry = edges[idx];
        const int32_t  otok  = static_cast<int32_t>((entry >> 22) & 0x3FFFFULL);
        const int32_t  otgt  = static_cast<int32_t>(entry & 0x3FFFFFULL);
        sam_set_edge(nodes, edges, edge_next, clone_state, otok, otgt);
        cur_ovf = edge_next[idx];
        ++guard;
    }
}

__device__ __forceinline__ void sam_extend_token(GpuSamViews& v, int32_t tok) {
    const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
    uint32_t pos = v.hdr->num_tokens;
    if (pos >= kGpuSamMaxTokens || v.hdr->num_nodes + 3u >= max_nodes_lim) {
        v.hdr->last_state = 0;
        return;
    }
    v.history[pos] = tok;
    v.hdr->num_tokens = pos + 1u;
    v.hdr->total_ingested += 1ULL;
    if (tok < 0 || tok >= 262143) {
        v.hdr->last_state = 0;
        return;
    }
    if (v.hdr->last_state < 0 || static_cast<uint32_t>(v.hdr->last_state) >= v.hdr->num_nodes) {
        v.hdr->last_state = 0;
    }

    const int32_t cur = static_cast<int32_t>(v.hdr->num_nodes++);
    const uint32_t ucur = static_cast<uint32_t>(cur);
    GpuSamNode cur_nd;
    cur_nd.len_deg    = make_len_deg(node_len(v.nodes[v.hdr->last_state].len_deg) + 1u, 0u);
    cur_nd.link       = 0;
    cur_nd.latest_pos = pos;
    cur_nd.prev_pos   = 0xFFFFFFFFu;
    cur_nd.e0_pack    = 0ULL;
    v.nodes[cur]      = cur_nd;

    int32_t p = v.hdr->last_state;
    uint32_t guard1 = 0u;
    while (p >= 0 && p < cur && guard1 < max_nodes_lim &&
           sam_find_edge(v.nodes, v.edges, p, tok, ucur) < 0) {
        const uint32_t plen = node_len(v.nodes[p].len_deg);
        sam_set_edge(v.nodes, v.edges, v.edge_next, p, tok, cur);
        const int32_t nxt = v.nodes[p].link;
        if (nxt >= 0 && (nxt >= cur || (p > 0 && node_len(v.nodes[nxt].len_deg) >= plen))) {
            p = -1;
            break;
        }
        p = nxt;
        ++guard1;
    }

    const int32_t q = (p >= 0) ? sam_find_edge(v.nodes, v.edges, p, tok, ucur) : -1;
    if (p < 0 || q <= 0 || q >= cur) {
        v.nodes[cur].link = 0;
    } else {
        const uint32_t p_len = node_len(v.nodes[p].len_deg);
        const uint32_t q_len = node_len(v.nodes[q].len_deg);
        if (p_len + 1u == q_len) {
            v.nodes[cur].link = q;
            if (v.nodes[q].latest_pos != pos) {
                v.nodes[q].prev_pos = v.nodes[q].latest_pos;
                v.nodes[q].latest_pos = pos;
            }
        } else {
            const int32_t clone = static_cast<int32_t>(v.hdr->num_nodes++);
            const uint32_t uclone = static_cast<uint32_t>(clone);
            const int32_t q_link = v.nodes[q].link;
            const int32_t safe_q_link =
                (q_link >= 0 && q_link < cur && node_len(v.nodes[q_link].len_deg) < p_len + 1u)
                    ? q_link
                    : 0;
            v.nodes[clone].len_deg    = make_len_deg(p_len + 1u, 0u);
            v.nodes[clone].link       = safe_q_link;
            v.nodes[clone].latest_pos = pos;
            v.nodes[clone].prev_pos   = v.nodes[q].latest_pos;
            v.nodes[clone].e0_pack    = 0ULL;
            sam_clone_edges(v.nodes, v.edges, v.edge_next, q, clone);

            uint32_t guard2 = 0u;
            while (p >= 0 && p < clone && guard2 < max_nodes_lim &&
                   sam_find_edge(v.nodes, v.edges, p, tok, uclone) == q) {
                const uint32_t plen = node_len(v.nodes[p].len_deg);
                sam_set_edge(v.nodes, v.edges, v.edge_next, p, tok, clone);
                const int32_t nxt = v.nodes[p].link;
                if (nxt >= 0 && (nxt >= clone || (p > 0 && node_len(v.nodes[nxt].len_deg) >= plen))) {
                    break;
                }
                p = nxt;
                ++guard2;
            }
            v.nodes[q].link   = clone;
            v.nodes[cur].link = clone;
        }
    }
    v.hdr->last_state = cur;
}

__device__ __forceinline__ uint32_t hash_bigram(int32_t slot_id, int32_t t1) {
    uint64_t h = (static_cast<uint64_t>(slot_id & 63) << 32) ^ static_cast<uint32_t>(t1);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<uint32_t>(h);
}

__device__ __forceinline__ uint32_t hash_trigram(int32_t slot_id, int32_t t2, int32_t t1) {
    uint64_t h = (static_cast<uint64_t>(slot_id & 63) << 40) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(t2)) << 19) ^
                 static_cast<uint32_t>(t1);
    h ^= h >> 30;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 27;
    return static_cast<uint32_t>(h);
}

__device__ __forceinline__ void ngram_bucket_record(
    GpuNgramBucket* __restrict__ table,
    uint32_t raw_hash,
    int32_t next_tok
) {
    if (next_tok < 0 || next_tok >= 0xFFFFF) return;
    const uint32_t tag = (raw_hash | 1u);
    GpuNgramBucket& b = table[raw_hash & kGpuNgramMask];
    if (b.tag != tag) {
        b.tag = tag;
        b.entries[0] = (1u << 20) | static_cast<uint32_t>(next_tok);
        b.entries[1] = 0u;
        b.entries[2] = 0u;
        return;
    }
    const uint32_t utok = static_cast<uint32_t>(next_tok);
    uint32_t e0 = b.entries[0];
    uint32_t e1 = b.entries[1];
    uint32_t e2 = b.entries[2];

    if (e0 != 0u && (e0 & 0xFFFFFu) == utok) {
        uint32_t c = (e0 >> 20);
        if (c < 4095u) ++c;
        b.entries[0] = (c << 20) | utok;
        return;
    }
    if (e1 != 0u && (e1 & 0xFFFFFu) == utok) {
        uint32_t c = (e1 >> 20);
        if (c < 4095u) ++c;
        e1 = (c << 20) | utok;
        if (c > (e0 >> 20)) {
            b.entries[0] = e1;
            b.entries[1] = e0;
        } else {
            b.entries[1] = e1;
        }
        return;
    }
    if (e2 != 0u && (e2 & 0xFFFFFu) == utok) {
        uint32_t c = (e2 >> 20);
        if (c < 4095u) ++c;
        e2 = (c << 20) | utok;
        if (c > (e1 >> 20)) {
            b.entries[1] = e2;
            b.entries[2] = e1;
        } else {
            b.entries[2] = e2;
        }
        return;
    }
    if (e1 == 0u) {
        b.entries[1] = (1u << 20) | utok;
    } else if (e2 == 0u || (e2 >> 20) <= 1u) {
        b.entries[2] = (1u << 20) | utok;
    }
}

__device__ __forceinline__ void sam_step_automaton(
    const GpuSamNode* __restrict__ nodes,
    const uint64_t* __restrict__ edges,
    uint32_t num_nodes,
    int32_t tok,
    int32_t& state,
    int32_t& cur_len
) {
    if (tok < 0 || state < 0 || static_cast<uint32_t>(state) >= num_nodes) {
        state = 0;
        cur_len = 0;
        return;
    }
    uint32_t guard = 0u;
    while (state > 0 && guard < num_nodes &&
           sam_find_edge(nodes, edges, state, tok, num_nodes) < 0) {
        const uint32_t prev_len = node_len(nodes[state].len_deg);
        const int32_t nxt = nodes[state].link;
        if (nxt < 0 || static_cast<uint32_t>(nxt) >= num_nodes ||
            (nxt > 0 && node_len(nodes[nxt].len_deg) >= prev_len)) {
            state = 0;
            cur_len = 0;
            return;
        }
        state = nxt;
        cur_len = static_cast<int32_t>(node_len(nodes[state].len_deg));
        ++guard;
    }
    const int32_t nxt = sam_find_edge(nodes, edges, state, tok, num_nodes);
    if (nxt > 0) {
        state = nxt;
        cur_len += 1;
    } else {
        state = 0;
        cur_len = 0;
    }
}

__device__ __forceinline__ bool sam_resolve_historical_anchor(
    ConstGpuSamViews v,
    int32_t state,
    int32_t matched_len,
    int32_t min_ngram,
    float min_uniqueness,
    uint32_t max_valid_endpos,
    uint32_t& out_anchor_pos,
    int32_t& out_lcs_len,
    float& out_uniqueness
) {
    const uint32_t num_nodes = v.hdr->num_nodes;
    int32_t u = state;
    int32_t l = matched_len;
    uint32_t guard = 0u;
    while (u > 0 && static_cast<uint32_t>(u) < num_nodes && l >= min_ngram && guard < num_nodes) {
        const GpuSamNode nd = v.nodes[u];
        const uint32_t cur_nd_len = node_len(nd.len_deg);
        uint32_t cand_pos = 0xFFFFFFFFu;
        if (nd.latest_pos < max_valid_endpos && nd.latest_pos + 1u < v.hdr->num_tokens &&
            v.history[nd.latest_pos + 1u] >= 0) {
            cand_pos = nd.latest_pos;
        } else if (nd.prev_pos != 0xFFFFFFFFu && nd.prev_pos < max_valid_endpos &&
                   nd.prev_pos + 1u < v.hdr->num_tokens && v.history[nd.prev_pos + 1u] >= 0) {
            cand_pos = nd.prev_pos;
        }
        if (cand_pos != 0xFFFFFFFFu) {
            const uint32_t deg = node_out_degree(nd.len_deg);
            float uniq = (deg <= 1u) ? 1.0f : (1.0f / static_cast<float>(deg));
            if (l >= 12 && deg == 2u) {
                uniq = 0.90f;
            } else if (l >= 16 && deg <= 3u) {
                uniq = 0.88f;
            }
            if (uniq >= min_uniqueness) {
                out_anchor_pos = cand_pos;
                out_lcs_len    = l;
                out_uniqueness = uniq;
                return true;
            }
            return false;
        }
        const int32_t nxt = nd.link;
        if (nxt <= 0 || static_cast<uint32_t>(nxt) >= num_nodes) break;
        const uint32_t nxt_len = node_len(v.nodes[nxt].len_deg);
        if (nxt_len >= cur_nd_len) break;
        u = nxt;
        l = static_cast<int32_t>(nxt_len);
        ++guard;
    }
    return false;
}

__device__ __forceinline__ void sam_query_core_smem(
    const void* __restrict__ raw_ws,
    int32_t next_pending,
    const int32_t* __restrict__ s_bridge_toks,
    int32_t num_bridge,
    GpuSamHit* __restrict__ out_hit
) {
    ConstGpuSamViews v = make_const_views(raw_ws);
    out_hit->matched          = 0;
    out_hit->lcs_len          = 0;
    out_hit->valid_k          = 0;
    out_hit->bridge_offset    = 0;
    out_hit->matched_pos      = -1;
    out_hit->uniqueness_score = 0.0f;
    #pragma unroll
    for (int i = 0; i < kMaxRecallChain; ++i) out_hit->tokens[i] = -1;

    const uint32_t total_toks = v.hdr->num_tokens;
    const int32_t min_ngram = (v.hdr->cal.min_retrieval_ngram >= 6) ? v.hdr->cal.min_retrieval_ngram : kMinRetrievalNgram;
    const float min_uniq = (v.hdr->cal.min_uniqueness > 0.0f) ? v.hdr->cal.min_uniqueness : 0.75f;
    if (total_toks < static_cast<uint32_t>(min_ngram)) return;

    const uint32_t num_nodes = v.hdr->num_nodes;
    int32_t pre_state = (v.hdr->last_state >= 0 && static_cast<uint32_t>(v.hdr->last_state) < num_nodes)
        ? v.hdr->last_state
        : 0;
    int32_t pre_len = static_cast<int32_t>(node_len(v.nodes[pre_state].len_deg));

    uint32_t pre_anchor_pos = 0xFFFFFFFFu;
    int32_t  pre_anchor_lcs = 0;
    float    pre_anchor_uniq = 0.0f;
    const bool has_pre_anchor = sam_resolve_historical_anchor(
        v, pre_state, pre_len, min_ngram, min_uniq, total_toks - 1u,
        pre_anchor_pos, pre_anchor_lcs, pre_anchor_uniq
    );

    int32_t st0 = pre_state;
    int32_t ln0 = pre_len;
    sam_step_automaton(v.nodes, v.edges, num_nodes, next_pending, st0, ln0);

    uint32_t anchor0 = 0xFFFFFFFFu;
    int32_t  lcs0    = 0;
    float    uniq0   = 0.0f;
    if (sam_resolve_historical_anchor(v, st0, ln0, min_ngram, min_uniq, total_toks, anchor0, lcs0, uniq0)) {
        int32_t k = 0;
        int32_t walk_st = st0;
        int32_t walk_ln = lcs0;
        for (int32_t step = 0; step < kMaxRecallChain - 1; ++step) {
            const uint32_t src_idx = anchor0 + 1u + static_cast<uint32_t>(step);
            if (src_idx >= total_toks) break;
            const int32_t ctok = v.history[src_idx];
            if (ctok < 0) break;
            if (step > 0 && walk_st > 0 && walk_ln < 12) {
                if (node_out_degree(v.nodes[walk_st].len_deg) >= 3u) break;
            }
            out_hit->tokens[k++] = ctok;
            sam_step_automaton(v.nodes, v.edges, num_nodes, ctok, walk_st, walk_ln);
        }
        if (k > 0) {
            out_hit->matched          = 1;
            out_hit->lcs_len          = lcs0;
            out_hit->valid_k          = k;
            out_hit->bridge_offset    = 0;
            out_hit->matched_pos      = static_cast<int32_t>(anchor0);
            out_hit->uniqueness_score = uniq0;
            return;
        }
    }

    const int32_t nb = (num_bridge > 3) ? 3 : ((num_bridge < 0) ? 0 : num_bridge);
    if (nb <= 0) return;

    uint32_t post_pend_anchor = 0xFFFFFFFFu;
    int32_t  post_pend_lcs    = 0;
    float    post_pend_uniq   = 0.0f;
    const bool has_post_pend_anchor = sam_resolve_historical_anchor(
        v, st0, ln0, min_ngram, min_uniq, total_toks,
        post_pend_anchor, post_pend_lcs, post_pend_uniq
    );

    int32_t stb = st0;
    int32_t lnb = ln0;
    for (int32_t b = 0; b < nb; ++b) {
        sam_step_automaton(v.nodes, v.edges, num_nodes, s_bridge_toks[b], stb, lnb);
        uint32_t anchor_b = 0xFFFFFFFFu;
        int32_t  lcs_b    = 0;
        float    uniq_b   = 0.0f;
        if (sam_resolve_historical_anchor(v, stb, lnb, min_ngram, min_uniq, total_toks, anchor_b, lcs_b, uniq_b)) {
            int32_t k = 0;
            for (int32_t step = 0; step < kMaxRecallChain - 1; ++step) {
                const uint32_t src_idx = anchor_b + 1u + static_cast<uint32_t>(step);
                if (src_idx >= total_toks) break;
                const int32_t ctok = v.history[src_idx];
                if (ctok < 0) break;
                out_hit->tokens[k++] = ctok;
            }
            if (k > 0) {
                out_hit->matched          = 1;
                out_hit->lcs_len          = lcs_b;
                out_hit->valid_k          = k;
                out_hit->bridge_offset    = b + 1;
                out_hit->matched_pos      = static_cast<int32_t>(anchor_b);
                out_hit->uniqueness_score = uniq_b;
                return;
            }
        }
    }

    if ((has_post_pend_anchor || has_pre_anchor) && nb >= 2) {
        const uint32_t base_pos = has_post_pend_anchor ? post_pend_anchor : pre_anchor_pos;
        const int32_t  base_lcs = has_post_pend_anchor ? post_pend_lcs : pre_anchor_lcs;
        const float    base_unq = has_post_pend_anchor ? post_pend_uniq : pre_anchor_uniq;
        for (int32_t b_end = 1; b_end < nb; ++b_end) {
            const int32_t tok_prev = s_bridge_toks[b_end - 1];
            const int32_t tok_curr = s_bridge_toks[b_end];
            if (tok_prev < 0 || tok_curr < 0) continue;
            for (uint32_t delta = 2u; delta <= 6u; ++delta) {
                const uint32_t p_end = base_pos + delta;
                if (p_end + 1u >= total_toks) break;
                if (v.history[p_end - 1u] == tok_prev && v.history[p_end] == tok_curr) {
                    int32_t k = 0;
                    for (int32_t step = 0; step < kMaxRecallChain - 1; ++step) {
                        const uint32_t src_idx = p_end + 1u + static_cast<uint32_t>(step);
                        if (src_idx >= total_toks) break;
                        const int32_t ctok = v.history[src_idx];
                        if (ctok < 0) break;
                        out_hit->tokens[k++] = ctok;
                    }
                    if (k > 0) {
                        out_hit->matched          = 1;
                        out_hit->lcs_len          = base_lcs + 2;
                        out_hit->valid_k          = k;
                        out_hit->bridge_offset    = b_end + 1;
                        out_hit->matched_pos      = static_cast<int32_t>(p_end);
                        out_hit->uniqueness_score = base_unq;
                        return;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void ht6_1m_query_smem(
    ConstGpuSamViews v,
    uint32_t uslot,
    int32_t next_pending,
    const int32_t* __restrict__ s_bridge_toks,
    int32_t num_bridge,
    GpuSamHit* __restrict__ io_hit
) {
    const uint32_t total_toks = v.hdr->num_tokens;
    const int32_t min_ngram = (v.hdr->cal.min_retrieval_ngram >= 6) ? v.hdr->cal.min_retrieval_ngram : kMinRetrievalNgram;
    const float min_uniq = (v.hdr->cal.min_uniqueness > 0.0f) ? v.hdr->cal.min_uniqueness : 0.75f;
    const int32_t tlen = v.hdr->slot_tail_len[uslot];
    if (total_toks < 8u || tlen < 5 || tlen > 16 || next_pending < 0) return;

    auto read_ctx = [&](int32_t idx) -> int32_t {
        if (idx < tlen) return v.hdr->slot_tail16[uslot][idx];
        if (idx == tlen) return next_pending;
        const int32_t bi = idx - tlen - 1;
        return (bi >= 0 && bi < num_bridge) ? s_bridge_toks[bi] : -1;
    };

    const bool use_big = (v.hdr->online_ht6_mode != 0u);
    const uint32_t* ht6_ptr  = use_big ? v.online_ht6 : v.ht6;
    const uint32_t  ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;

    const int32_t nb = (num_bridge > 3) ? 3 : ((num_bridge < 0) ? 0 : num_bridge);
    for (int32_t br = 0; br <= nb; ++br) {
        const int32_t end_i = tlen + br;
        if (end_i < 5) continue;
        const int32_t c0 = read_ctx(end_i - 5);
        const int32_t c1 = read_ctx(end_i - 4);
        const int32_t c2 = read_ctx(end_i - 3);
        const int32_t c3 = read_ctx(end_i - 2);
        const int32_t c4 = read_ctx(end_i - 1);
        const int32_t c5 = read_ctx(end_i);
        if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0 || c5 < 0) break;

        const uint32_t b6 = hash_6gram_u32(c0, c1, c2, c3, c4, c5) & ht6_mask;
        uint32_t best_pos = 0xFFFFFFFFu;
        int32_t  best_lcs = 0;
        int32_t  distinct_next = 0;
        int32_t  seen_n0 = -2, seen_n1 = -2;

        for (uint32_t w = 0u; w < 4u; ++w) {
            const uint32_t pos1 = ht6_ptr[(b6 << 2) | w];
            if (pos1 == 0u) continue;
            const uint32_t pos = pos1 - 1u;
            if (pos < 5u || pos + 1u >= total_toks) continue;
            if (v.history[pos - 5u] != c0 || v.history[pos - 4u] != c1 ||
                v.history[pos - 3u] != c2 || v.history[pos - 2u] != c3 ||
                v.history[pos - 1u] != c4 || v.history[pos] != c5) {
                continue;
            }
            const int32_t nxt = v.history[pos + 1u];
            if (nxt < 0) continue;
            if (seen_n0 == -2) { seen_n0 = nxt; distinct_next = 1; }
            else if (nxt != seen_n0 && seen_n1 == -2) { seen_n1 = nxt; distinct_next = 2; }
            else if (nxt != seen_n0 && nxt != seen_n1) { distinct_next = 3; }

            int32_t lcs = 6;
            const int32_t max_back = min(end_i, static_cast<int32_t>(min(pos, 127u)));
            while (lcs <= max_back) {
                const int32_t ha = v.history[pos - static_cast<uint32_t>(lcs)];
                const int32_t ca = read_ctx(end_i - lcs);
                if (ha < 0 || ca < 0 || ha != ca) break;
                ++lcs;
            }
            const bool cur_full  = (pos + 9u < total_toks);
            const bool best_full = (best_pos != 0xFFFFFFFFu && best_pos + 9u < total_toks);
            if (lcs > best_lcs ||
                (lcs == best_lcs && (best_pos == 0xFFFFFFFFu ||
                                     (cur_full && !best_full) ||
                                     (cur_full == best_full && pos > best_pos)))) {
                best_lcs = lcs;
                best_pos = pos;
            }
        }

        if (best_pos != 0xFFFFFFFFu && best_lcs >= min_ngram) {
            const float uniq = (distinct_next <= 1 || best_lcs >= 10)
                ? 1.0f
                : (1.0f / static_cast<float>(distinct_next));
            if (uniq >= min_uniq) {
                const float new_sc = static_cast<float>(best_lcs) * uniq - 2.0f * static_cast<float>(br);
                const float old_sc = (io_hit->matched != 0)
                    ? (static_cast<float>(io_hit->lcs_len) * io_hit->uniqueness_score - 2.0f * static_cast<float>(io_hit->bridge_offset))
                    : -1.0e9f;
                if (new_sc > old_sc) {
                    int32_t k = 0;
                    for (int32_t step = 0; step < kMaxRecallChain - 1; ++step) {
                        const uint32_t si = best_pos + 1u + static_cast<uint32_t>(step);
                        if (si >= total_toks) break;
                        const int32_t ct = v.history[si];
                        if (ct < 0) break;
                        io_hit->tokens[k++] = ct;
                    }
                    if (k > 0) {
                        io_hit->matched          = 1;
                        io_hit->lcs_len          = best_lcs;
                        io_hit->valid_k          = k;
                        io_hit->bridge_offset    = br;
                        io_hit->matched_pos      = static_cast<int32_t>(best_pos);
                        io_hit->uniqueness_score = uniq;
                    }
                }
                if (io_hit->matched != 0 && br == 0) return;
            }
        }
    }
}

__device__ __forceinline__ float calibrate_t8_top1(const float* __restrict__ s_top1_lut, float raw_p) {
    if (!(raw_p > 0.0f)) return s_top1_lut[0];
    int32_t bin = static_cast<int32_t>(raw_p * 10.0f);
    if (bin < 0) bin = 0;
    if (bin > 9) bin = 9;
    return s_top1_lut[bin];
}

__global__ void __launch_bounds__(32) recall_v4_init_kernel(void* d_ws, T8Calibration cal) {
    GpuSamViews v = make_views(d_ws);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        v.hdr->magic             = kGpuSamMagic;
        v.hdr->cal               = cal;
        v.hdr->active_slot       = 0;
        v.hdr->last_state        = 0;
        v.hdr->active_generation = 0;
        v.hdr->num_tokens        = 0u;
        v.hdr->num_nodes         = 1u;
        v.hdr->total_ingested    = 0ULL;
        v.hdr->total_queries     = 0ULL;
        v.hdr->total_hits        = 0ULL;
        v.hdr->prefill_rsv_base  = 0u;
        v.hdr->prefill_rsv_len   = 0u;
        v.hdr->online_ht6_mode   = 0u;
        v.hdr->pending_clear_ht6 = 0u;
        v.hdr->packed_num_rows   = 0u;
        for (uint32_t s = 0; s < kMaxTrackSlots; ++s) {
            v.hdr->slot_last_tok[s]      = -1;
            v.hdr->slot_prev_tok[s]      = -1;
            v.hdr->slot_gen[s]           = -1;
            v.hdr->slot_tail_len[s]      = 0;
            v.hdr->slot_last_hit_gen[s]  = -1;
            v.hdr->slot_last_hit_pend[s] = -1;
            v.hdr->slot_last_hit_lcs[s]  = 0;
            v.hdr->slot_last_hit_k[s]    = 0;
            for (int j = 0; j < 16; ++j) v.hdr->slot_tail16[s][j] = -1;
        }
        v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
    }
}

__global__ void __launch_bounds__(256) recall_v4_clear_wrap_tables_kernel(void* d_ws) {
    GpuSamViews v = make_views(d_ws);
    if (v.hdr->pending_clear_ht6 == 0u) return;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    uint4* ht6_v4 = reinterpret_cast<uint4*>(v.online_ht6);
    for (uint32_t idx = tid; idx < kOnlineHt6Buckets; idx += stride) {
        ht6_v4[idx] = z4;
    }
    // Zero overflow transition hash table (v.edges, 16 MiB) and overflow chain (v.edge_next, 8 MiB)
    // on >1M wraparound so recycled SAM state IDs never alias stale edges from prior epochs!
    uint4* edges_v4 = reinterpret_cast<uint4*>(v.edges);
    const uint32_t edge_vec4_n = kGpuSamEdgeSlots >> 1;
    for (uint32_t idx = tid; idx < edge_vec4_n; idx += stride) {
        edges_v4[idx] = z4;
    }
    uint4* next_v4 = reinterpret_cast<uint4*>(v.edge_next);
    const uint32_t next_vec4_n = kGpuSamEdgeSlots >> 2;
    for (uint32_t idx = tid; idx < next_vec4_n; idx += stride) {
        next_v4[idx] = z4;
    }
    uint4* small_ht6_v4 = reinterpret_cast<uint4*>(v.ht6);
    for (uint32_t idx = tid; idx < kGpuHt6Buckets; idx += stride) {
        small_ht6_v4[idx] = z4;
    }
}

__device__ __forceinline__ void update_slot_tail_from_tokens(
    GpuSamViews& v,
    uint32_t uslot,
    const int64_t* __restrict__ src_tokens,
    int32_t live
) {
    int32_t cur_tl = v.hdr->slot_tail_len[uslot];
    if (cur_tl < 0 || cur_tl > 16) cur_tl = 0;
    if (live >= 16) {
        for (int j = 0; j < 16; ++j) {
            v.hdr->slot_tail16[uslot][j] = static_cast<int32_t>(src_tokens[live - 16 + j]);
        }
        cur_tl = 16;
    } else if (live > 0) {
        const int32_t keep = min(cur_tl, 16 - live);
        if (keep > 0 && keep < cur_tl) {
            const int32_t shift = cur_tl - keep;
            for (int j = 0; j < keep; ++j) {
                v.hdr->slot_tail16[uslot][j] = v.hdr->slot_tail16[uslot][j + shift];
            }
        }
        for (int j = 0; j < live; ++j) {
            v.hdr->slot_tail16[uslot][keep + j] = static_cast<int32_t>(src_tokens[j]);
        }
        cur_tl = keep + live;
    }
    v.hdr->slot_tail_len[uslot] = cur_tl;
    v.hdr->slot_last_tok[uslot] = (cur_tl >= 1) ? v.hdr->slot_tail16[uslot][cur_tl - 1] : -1;
    v.hdr->slot_prev_tok[uslot] = (cur_tl >= 2) ? v.hdr->slot_tail16[uslot][cur_tl - 2] : -1;
}

__global__ void __launch_bounds__(256) recall_v4_prefill_reserve_kernel(
    void* d_ws,
    void* d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int64_t* __restrict__ d_tokens_i64,
    const int32_t* __restrict__ d_live_counts_i32,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    int32_t max_tokens
) {
    __shared__ int32_t  s_mirror_len;
    __shared__ int32_t  s_mirror_src_off;
    __shared__ uint64_t s_next_pseq;
    __shared__ HostSeqlockRecallCtrl* s_ctrl;

    GpuSamViews v = make_views(d_ws);
    if (threadIdx.x == 0) {
        int32_t live = (d_live_counts_i32 != nullptr) ? d_live_counts_i32[0] : max_tokens;
        if (live < 0) live = 0;
        if (live > max_tokens) live = max_tokens;
        s_mirror_len     = 0;
        s_mirror_src_off = 0;
        s_ctrl           = nullptr;
        s_next_pseq      = 0ULL;
        v.hdr->prefill_rsv_len = 0u;

        HostSeqlockRecallCtrl* ctrl = resolve_ctrl(d_mailbox_u8, mailbox_bytes);
        const uint32_t mf_low = (ctrl != nullptr) ? (load_acq_sys_u32(&ctrl->mode_flags) & kModeFlagMaskLow) : 0u;
        const bool gpu_sam_disabled = (ctrl != nullptr) &&
            ((mf_low & 16u) != 0u || (mf_low != 0u && (mf_low & 1u) == 0u && (mf_low & 4u) == 0u));

        if (live > 0 && !gpu_sam_disabled) {
            const int32_t slot = (d_row_slots_i32 != nullptr) ? d_row_slots_i32[0] : 0;
            const int64_t gen  = (d_row_gens_i64 != nullptr) ? d_row_gens_i64[0] : 0LL;
            const uint32_t uslot = static_cast<uint32_t>(slot >= 0 ? (slot & 63) : 0);

            if (v.hdr->online_ht6_mode == 0u) {
                v.hdr->online_ht6_mode   = 1u;
                v.hdr->pending_clear_ht6 = 1u;
            }
            const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
            const bool need_wrap_reset =
                (v.hdr->num_tokens + static_cast<uint32_t>(live) + 2u > kGpuSamMaxTokens) ||
                (v.hdr->num_nodes + 1024u >= max_nodes_lim);

            if (v.hdr->slot_gen[uslot] != gen) {
                if (need_wrap_reset) {
                    v.hdr->num_tokens = 0u;
                    v.hdr->num_nodes  = 1u;
                    v.hdr->last_state = 0;
                    v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
                    v.hdr->pending_clear_ht6 = 1u;
                } else if (v.hdr->num_tokens > 0u) {
                    v.history[v.hdr->num_tokens] = -1;
                    v.hdr->num_tokens += 1u;
                    v.hdr->last_state = 0;
                }
                v.hdr->slot_gen[uslot]      = gen;
                v.hdr->slot_last_tok[uslot] = -1;
                v.hdr->slot_prev_tok[uslot] = -1;
                v.hdr->slot_tail_len[uslot] = 0;
            } else if (need_wrap_reset) {
                v.hdr->num_tokens = 0u;
                v.hdr->num_nodes  = 1u;
                v.hdr->last_state = 0;
                v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
                v.hdr->pending_clear_ht6 = 1u;
            }

            const uint32_t base = v.hdr->num_tokens;
            const uint32_t take = min(static_cast<uint32_t>(live), kGpuSamMaxTokens - base);
            v.hdr->prefill_rsv_base  = base;
            v.hdr->prefill_rsv_len   = take;
            v.hdr->num_tokens        = base + take;
            v.hdr->total_ingested   += static_cast<uint64_t>(take);
            v.hdr->active_slot       = static_cast<int32_t>(uslot);
            v.hdr->active_generation = gen;
            update_slot_tail_from_tokens(v, uslot, d_tokens_i64, live);
            v.hdr->last_state = 0;

            // Zero PCIe writes unless host REST worker is actively mounted (`ctrl->enabled != 0`)!
            if (ctrl != nullptr && load_acq_sys_u32(&ctrl->enabled) != 0u &&
                (mf_low == 0u || (mf_low & 2u) != 0u) &&
                slot >= 0 && slot < static_cast<int32_t>(kMaxTrackSlots)) {
                const uint64_t t0 = read_globaltimer_ns();
                while (load_acq_sys_u64(&ctrl->prefill_read_seq) < ctrl->prefill_write_seq) {
                    if (read_globaltimer_ns() - t0 > 15000000ULL) break;
                }
                const int32_t mlen = min(live, 256);
                ctrl->prefill_generation = gen;
                ctrl->prefill_slot       = slot;
                ctrl->prefill_len        = static_cast<uint32_t>(mlen);
                s_ctrl           = ctrl;
                s_mirror_len     = mlen;
                s_mirror_src_off = live - mlen;
                s_next_pseq      = ctrl->prefill_write_seq + 1ULL;
            }
        }
    }
    __syncthreads();

    if (s_ctrl != nullptr && s_mirror_len > 0) {
        const int32_t src_off = s_mirror_src_off;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < s_mirror_len; i += 256) {
            s_ctrl->prefill_tokens[i] = static_cast<int32_t>(d_tokens_i64[src_off + i]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            store_rel_sys_u64(&s_ctrl->prefill_write_seq, s_next_pseq);
        }
    }
}

__global__ void __launch_bounds__(256) recall_v4_prefill_index_kernel(
    void* d_ws,
    const int64_t* __restrict__ d_tokens_i64
) {
    GpuSamViews v = make_views(d_ws);
    if (blockIdx.x == 0u && threadIdx.x == 0u && v.hdr->pending_clear_ht6 != 0u) {
        v.hdr->pending_clear_ht6 = 0u;
    }
    const uint32_t len = v.hdr->prefill_rsv_len;
    if (len == 0u) return;
    const uint32_t base = v.hdr->prefill_rsv_base;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < len; i += stride) {
        v.history[base + i] = static_cast<int32_t>(d_tokens_i64[i]);
    }
    __syncthreads();

    const int32_t slot = v.hdr->active_slot & 63;
    const bool use_big = (v.hdr->online_ht6_mode != 0u);
    uint32_t* ht6_ptr  = use_big ? v.online_ht6 : v.ht6;
    const uint32_t ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;
    for (uint32_t i = tid; i < len; i += stride) {
        const uint32_t pos = base + i;
        const int32_t t5 = static_cast<int32_t>(d_tokens_i64[i]);
        if (t5 < 0 || pos < 5u) continue;
        const int32_t t0 = (i >= 5u) ? static_cast<int32_t>(d_tokens_i64[i - 5u]) : v.history[pos - 5u];
        const int32_t t1 = (i >= 4u) ? static_cast<int32_t>(d_tokens_i64[i - 4u]) : v.history[pos - 4u];
        const int32_t t2 = (i >= 3u) ? static_cast<int32_t>(d_tokens_i64[i - 3u]) : v.history[pos - 3u];
        const int32_t t3 = (i >= 2u) ? static_cast<int32_t>(d_tokens_i64[i - 2u]) : v.history[pos - 2u];
        const int32_t t4 = (i >= 1u) ? static_cast<int32_t>(d_tokens_i64[i - 1u]) : v.history[pos - 1u];
        if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0 && t4 >= 0) {
            const uint32_t b6 = hash_6gram_u32(t0, t1, t2, t3, t4, t5) & ht6_mask;
            const int32_t p1 = (i >= 6u) ? static_cast<int32_t>(d_tokens_i64[i - 6u]) : ((pos >= 6u) ? v.history[pos - 6u] : -1);
            const int32_t p2 = (i >= 7u) ? static_cast<int32_t>(d_tokens_i64[i - 7u]) : ((pos >= 7u) ? v.history[pos - 7u] : -1);
            uint32_t* bkt = ht6_ptr + (b6 << 2);
            atomicMax(&bkt[ht6_way2(p1, p2)], pos + 1u);
            atomicCAS(&bkt[2], 0u, pos + 1u);
            atomicMax(&bkt[3], pos + 1u);
        }
    }

    if (blockIdx.x == 0u && threadIdx.x == 0u && len >= 3u && (base == 0u || len <= 8192u)) {
        const uint32_t seed_lim = (len <= 8192u) ? len : 4096u;
        for (uint32_t i = 2u; i < seed_lim; ++i) {
            const int32_t t5 = static_cast<int32_t>(d_tokens_i64[i]);
            const int32_t prev1 = static_cast<int32_t>(d_tokens_i64[i - 1u]);
            const int32_t prev2 = static_cast<int32_t>(d_tokens_i64[i - 2u]);
            if (t5 >= 0 && prev1 >= 0) {
                ngram_bucket_record(v.bigram, hash_bigram(slot, prev1), t5);
                if (prev2 >= 0) {
                    ngram_bucket_record(v.trigram, hash_trigram(slot, prev2, prev1), t5);
                }
            }
        }
    }
}

// Native packed multi-row prefill reserve kernel for Recall v4 (eliminates any v3.6 packed fallback!).
__global__ void __launch_bounds__(256) recall_v4_prefill_packed_reserve_kernel(
    void* d_ws,
    void* d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int64_t* __restrict__ d_tokens_i64,
    const int32_t* __restrict__ d_query_start_loc_i32,
    const int32_t* __restrict__ d_lengths_i32,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    int32_t num_rows,
    int32_t max_tokens
) {
    __shared__ int32_t  s_mirror_len;
    __shared__ int32_t  s_mirror_src_off;
    __shared__ uint64_t s_next_pseq;
    __shared__ HostSeqlockRecallCtrl* s_ctrl;

    GpuSamViews v = make_views(d_ws);
    if (threadIdx.x == 0) {
        s_mirror_len     = 0;
        s_mirror_src_off = 0;
        s_ctrl           = nullptr;
        s_next_pseq      = 0ULL;
        const int32_t nr = min(max(num_rows, 0), static_cast<int32_t>(kMaxPackedRows));
        v.hdr->packed_num_rows = static_cast<uint32_t>(nr);
        for (int32_t r = 0; r < nr; ++r) {
            v.hdr->packed_row_len[r] = 0u;
        }

        HostSeqlockRecallCtrl* ctrl = resolve_ctrl(d_mailbox_u8, mailbox_bytes);
        const uint32_t mf_low = (ctrl != nullptr) ? (load_acq_sys_u32(&ctrl->mode_flags) & kModeFlagMaskLow) : 0u;
        const bool gpu_sam_disabled = (ctrl != nullptr) &&
            ((mf_low & 16u) != 0u || (mf_low != 0u && (mf_low & 1u) == 0u && (mf_low & 4u) == 0u));

        if (!gpu_sam_disabled && nr > 0) {
            if (v.hdr->online_ht6_mode == 0u) {
                v.hdr->online_ht6_mode   = 1u;
                v.hdr->pending_clear_ht6 = 1u;
            }
            const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
            int32_t last_active_slot = -1;
            int64_t last_active_gen  = 0LL;
            int32_t last_qstart      = 0;
            int32_t last_live        = 0;

            for (int32_t r = 0; r < nr; ++r) {
                int32_t live = d_lengths_i32[r];
                int32_t qstart = d_query_start_loc_i32[r];
                if (live <= 0 || qstart < 0 || qstart >= max_tokens) continue;
                if (qstart + live > max_tokens) live = max_tokens - qstart;
                const int32_t slot = d_row_slots_i32[r];
                const int64_t gen  = d_row_gens_i64[r];
                if (slot < 0 || slot >= static_cast<int32_t>(kMaxTrackSlots)) continue;
                const uint32_t uslot = static_cast<uint32_t>(slot);

                const bool need_wrap_reset =
                    (v.hdr->num_tokens + static_cast<uint32_t>(live) + 2u > kGpuSamMaxTokens) ||
                    (v.hdr->num_nodes + 1024u >= max_nodes_lim);
                if (need_wrap_reset) {
                    v.hdr->num_tokens = 0u;
                    v.hdr->num_nodes  = 1u;
                    v.hdr->last_state = 0;
                    v.nodes[0] = GpuSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, 0ULL};
                    v.hdr->pending_clear_ht6 = 1u;
                    // Invalidate earlier packed rows whose bases were pre-wrap
                    for (int32_t prev_r = 0; prev_r < r; ++prev_r) {
                        v.hdr->packed_row_len[prev_r] = 0u;
                    }
                } else if (v.hdr->slot_gen[uslot] != gen && v.hdr->num_tokens > 0u) {
                    v.history[v.hdr->num_tokens] = -1;
                    v.hdr->num_tokens += 1u;
                    v.hdr->last_state = 0;
                }
                if (v.hdr->slot_gen[uslot] != gen) {
                    v.hdr->slot_gen[uslot]      = gen;
                    v.hdr->slot_last_tok[uslot] = -1;
                    v.hdr->slot_prev_tok[uslot] = -1;
                    v.hdr->slot_tail_len[uslot] = 0;
                }

                const uint32_t base = v.hdr->num_tokens;
                const uint32_t take = min(static_cast<uint32_t>(live), kGpuSamMaxTokens - base);
                v.hdr->packed_row_base[r]   = base;
                v.hdr->packed_row_qstart[r] = static_cast<uint32_t>(qstart);
                v.hdr->packed_row_len[r]    = take;
                v.hdr->packed_row_slot[r]   = slot;
                v.hdr->num_tokens           = base + take;
                v.hdr->total_ingested      += static_cast<uint64_t>(take);
                v.hdr->active_slot          = slot;
                v.hdr->active_generation    = gen;
                update_slot_tail_from_tokens(v, uslot, d_tokens_i64 + qstart, live);
                v.hdr->last_state = 0;

                last_active_slot = slot;
                last_active_gen  = gen;
                last_qstart      = qstart;
                last_live        = live;
            }

            if (last_active_slot >= 0 && last_live > 0 &&
                ctrl != nullptr && load_acq_sys_u32(&ctrl->enabled) != 0u &&
                (mf_low == 0u || (mf_low & 2u) != 0u)) {
                const uint64_t t0 = read_globaltimer_ns();
                while (load_acq_sys_u64(&ctrl->prefill_read_seq) < ctrl->prefill_write_seq) {
                    if (read_globaltimer_ns() - t0 > 15000000ULL) break;
                }
                const int32_t mlen = min(last_live, 256);
                ctrl->prefill_generation = last_active_gen;
                ctrl->prefill_slot       = last_active_slot;
                ctrl->prefill_len        = static_cast<uint32_t>(mlen);
                s_ctrl           = ctrl;
                s_mirror_len     = mlen;
                s_mirror_src_off = last_qstart + (last_live - mlen);
                s_next_pseq      = ctrl->prefill_write_seq + 1ULL;
            }
        }
    }
    __syncthreads();

    if (s_ctrl != nullptr && s_mirror_len > 0) {
        const int32_t src_off = s_mirror_src_off;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < s_mirror_len; i += 256) {
            s_ctrl->prefill_tokens[i] = static_cast<int32_t>(d_tokens_i64[src_off + i]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            store_rel_sys_u64(&s_ctrl->prefill_write_seq, s_next_pseq);
        }
    }
}

__global__ void __launch_bounds__(256) recall_v4_prefill_packed_index_kernel(
    void* d_ws,
    const int64_t* __restrict__ d_tokens_i64
) {
    GpuSamViews v = make_views(d_ws);
    const uint32_t r = blockIdx.y;
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && v.hdr->pending_clear_ht6 != 0u) {
        v.hdr->pending_clear_ht6 = 0u;
    }
    if (r >= v.hdr->packed_num_rows) return;
    const uint32_t len = v.hdr->packed_row_len[r];
    if (len == 0u) return;
    const uint32_t base   = v.hdr->packed_row_base[r];
    const uint32_t qstart = v.hdr->packed_row_qstart[r];
    const int32_t  slot   = v.hdr->packed_row_slot[r] & 63;
    const int64_t* row_toks = d_tokens_i64 + qstart;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < len; i += stride) {
        v.history[base + i] = static_cast<int32_t>(row_toks[i]);
    }
    __syncthreads();

    const bool use_big = (v.hdr->online_ht6_mode != 0u);
    uint32_t* ht6_ptr  = use_big ? v.online_ht6 : v.ht6;
    const uint32_t ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;
    for (uint32_t i = tid; i < len; i += stride) {
        const uint32_t pos = base + i;
        const int32_t t5 = static_cast<int32_t>(row_toks[i]);
        if (t5 < 0 || pos < 5u) continue;
        const int32_t t0 = (i >= 5u) ? static_cast<int32_t>(row_toks[i - 5u]) : v.history[pos - 5u];
        const int32_t t1 = (i >= 4u) ? static_cast<int32_t>(row_toks[i - 4u]) : v.history[pos - 4u];
        const int32_t t2 = (i >= 3u) ? static_cast<int32_t>(row_toks[i - 3u]) : v.history[pos - 3u];
        const int32_t t3 = (i >= 2u) ? static_cast<int32_t>(row_toks[i - 2u]) : v.history[pos - 2u];
        const int32_t t4 = (i >= 1u) ? static_cast<int32_t>(row_toks[i - 1u]) : v.history[pos - 1u];
        if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0 && t4 >= 0) {
            const uint32_t b6 = hash_6gram_u32(t0, t1, t2, t3, t4, t5) & ht6_mask;
            const int32_t p1 = (i >= 6u) ? static_cast<int32_t>(row_toks[i - 6u]) : ((pos >= 6u) ? v.history[pos - 6u] : -1);
            const int32_t p2 = (i >= 7u) ? static_cast<int32_t>(row_toks[i - 7u]) : ((pos >= 7u) ? v.history[pos - 7u] : -1);
            uint32_t* bkt = ht6_ptr + (b6 << 2);
            atomicMax(&bkt[ht6_way2(p1, p2)], pos + 1u);
            atomicCAS(&bkt[2], 0u, pos + 1u);
            atomicMax(&bkt[3], pos + 1u);
        }
    }

    if (blockIdx.x == 0u && threadIdx.x == 0u && len >= 3u && (base == 0u || len <= 8192u)) {
        const uint32_t seed_lim = (len <= 8192u) ? len : 4096u;
        for (uint32_t i = 2u; i < seed_lim; ++i) {
            const int32_t t5 = static_cast<int32_t>(row_toks[i]);
            const int32_t prev1 = static_cast<int32_t>(row_toks[i - 1u]);
            const int32_t prev2 = static_cast<int32_t>(row_toks[i - 2u]);
            if (t5 >= 0 && prev1 >= 0) {
                ngram_bucket_record(v.bigram, hash_bigram(slot, prev1), t5);
                if (prev2 >= 0) {
                    ngram_bucket_record(v.trigram, hash_trigram(slot, prev2, prev1), t5);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32) recall_v4_decode_ingest_kernel(
    void* d_ws,
    void* d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    const int64_t* __restrict__ d_candidates_i64,
    const int64_t* __restrict__ d_emitted_ids_i64,
    const int32_t* __restrict__ d_emitted_count_i32,
    int32_t B,
    int32_t W
) {
    __shared__ GpuSamHit s_dec_hit;
    __shared__ int32_t   s_dec_br[4];
    if (threadIdx.x != 0) return;

    GpuSamViews v = make_views(d_ws);
    HostSeqlockRecallCtrl* ctrl = resolve_ctrl(d_mailbox_u8, mailbox_bytes);
    const uint32_t mf_low = (ctrl != nullptr)
        ? (*reinterpret_cast<const volatile uint32_t*>(&ctrl->mode_flags) & kModeFlagMaskLow)
        : 0u;
    const bool sam_fast_off = (ctrl != nullptr) &&
        ((mf_low & 16u) != 0u || (mf_low != 0u && (mf_low & 1u) == 0u && (mf_low & 4u) == 0u));
    if (sam_fast_off) return;

    const bool host_sam_ok = (ctrl != nullptr) && (load_acq_sys_u32(&ctrl->enabled) != 0u);
    const bool mirror_host_ingest = host_sam_ok && (mf_low == 0u || (mf_low & 2u) != 0u);

    for (int32_t b = 0; b < B; ++b) {
        const int32_t cnt = d_emitted_count_i32[b];
        const int32_t slot = d_row_slots_i32[b];
        if (cnt <= 0 || slot < 0 || slot >= static_cast<int32_t>(kMaxTrackSlots)) continue;
        const int32_t n = min(cnt, W);
        const int64_t gen = d_row_gens_i64[b];
        const uint32_t uslot = static_cast<uint32_t>(slot);

        // Zero-Helios-patch KV snapshot generation transition: insert -1 boundary & clear stale tail
        if (v.hdr->slot_gen[uslot] != gen) {
            if (v.hdr->num_tokens > 0u && v.hdr->num_tokens + 32u <= kGpuSamMaxTokens) {
                sam_extend_token(v, -1);
            }
            v.hdr->slot_gen[uslot]      = gen;
            v.hdr->slot_last_tok[uslot] = -1;
            v.hdr->slot_prev_tok[uslot] = -1;
            v.hdr->slot_tail_len[uslot] = 0;
        }
        v.hdr->active_slot       = slot;
        v.hdr->active_generation = gen;

        int32_t cur_tl = v.hdr->slot_tail_len[uslot];
        if (cur_tl < 0 || cur_tl > 16) cur_tl = 0;
        int32_t prev1 = v.hdr->slot_last_tok[uslot];
        int32_t prev2 = v.hdr->slot_prev_tok[uslot];

        uint64_t next_seq = 0ULL;
        HostSeqlockIngestEntry* ent = nullptr;
        if (mirror_host_ingest) {
            next_seq = ctrl->ingest_write_seq + 1ULL;
            ent = &ctrl->ingest_ring[(next_seq - 1ULL) & (kMappedRecallIngestRing - 1u)];
            ent->generation = gen;
            ent->slot       = slot;
            ent->kind       = 1u;
        }
        uint32_t sam_cnt = 0u;

        for (int32_t j = 0; j < n; ++j) {
            const int32_t tok = (j == 0)
                ? static_cast<int32_t>(d_candidates_i64[b * W])
                : static_cast<int32_t>(d_emitted_ids_i64[b * W + (j - 1)]);
            if (tok < 0) continue;

            if (ent != nullptr && sam_cnt < 22u) {
                ent->tokens[sam_cnt] = tok;
            }
            ++sam_cnt;

            if (cur_tl < 16) {
                v.hdr->slot_tail16[uslot][cur_tl++] = tok;
            } else {
                for (int k = 0; k < 15; ++k) {
                    v.hdr->slot_tail16[uslot][k] = v.hdr->slot_tail16[uslot][k + 1];
                }
                v.hdr->slot_tail16[uslot][15] = tok;
            }

            const uint32_t max_nodes_lim = (v.hdr->online_ht6_mode != 0u) ? kOnlineSamMaxNodes : kGpuSamMaxNodes;
            if (v.hdr->num_tokens < kGpuSamMaxTokens && v.hdr->num_nodes + 3u < max_nodes_lim) {
                const uint32_t pos = v.hdr->num_tokens;
                sam_extend_token(v, tok);
                if (pos >= 5u) {
                    const int32_t t0 = v.history[pos - 5u];
                    const int32_t t1 = v.history[pos - 4u];
                    const int32_t t2 = v.history[pos - 3u];
                    const int32_t t3 = v.history[pos - 2u];
                    const int32_t t4 = v.history[pos - 1u];
                    if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0 && t4 >= 0) {
                        const bool use_big = (v.hdr->online_ht6_mode != 0u);
                        uint32_t* ht6_ptr = use_big ? v.online_ht6 : v.ht6;
                        const uint32_t ht6_mask = use_big ? kOnlineHt6Mask : kGpuHt6Mask;
                        const uint32_t b6 = hash_6gram_u32(t0, t1, t2, t3, t4, tok) & ht6_mask;
                        const int32_t p1 = (pos >= 6u) ? v.history[pos - 6u] : -1;
                        const int32_t p2 = (pos >= 7u) ? v.history[pos - 7u] : -1;
                        uint32_t* bkt = ht6_ptr + (b6 << 2);
                        bkt[ht6_way2(p1, p2)] = pos + 1u;
                        if (bkt[2] == 0u) bkt[2] = pos + 1u;
                        bkt[3] = pos + 1u;
                    }
                }
            } else {
                v.hdr->last_state = 0;
            }

            if (prev1 >= 0) {
                ngram_bucket_record(v.bigram, hash_bigram(slot, prev1), tok);
                if (prev2 >= 0) {
                    ngram_bucket_record(v.trigram, hash_trigram(slot, prev2, prev1), tok);
                }
            }
            prev2 = prev1;
            prev1 = tok;
        }

        v.hdr->slot_tail_len[uslot] = cur_tl;
        v.hdr->slot_last_tok[uslot] = prev1;
        v.hdr->slot_prev_tok[uslot] = prev2;

        const int32_t nxt_pend = static_cast<int32_t>(d_emitted_ids_i64[b * W + (n - 1)]);
        if (ent != nullptr && sam_cnt > 0u) {
            ent->count        = min(sam_cnt, 22u);
            ent->next_pending = nxt_pend;
            store_rel_sys_u64(&ent->entry_seq, next_seq);
            store_rel_sys_u64(&ctrl->ingest_write_seq, next_seq);
        }

        // Update VRAM-resident next-step hit cache (0 PCIe traffic!) for Trigram soft-prior gating.
        if (sam_cnt > 0u) {
            s_dec_br[0] = -1; s_dec_br[1] = -1; s_dec_br[2] = -1; s_dec_br[3] = -1;
            sam_query_core_smem(d_ws, nxt_pend, s_dec_br, 0, &s_dec_hit);
            ConstGpuSamViews cv_dec = make_const_views(d_ws);
            ht6_1m_query_smem(cv_dec, uslot, nxt_pend, s_dec_br, 0, &s_dec_hit);
            v.hdr->slot_last_hit_gen[uslot]  = gen;
            v.hdr->slot_last_hit_pend[uslot] = nxt_pend;
            v.hdr->slot_last_hit_lcs[uslot]  = (s_dec_hit.matched != 0) ? s_dec_hit.lcs_len : 0;
            v.hdr->slot_last_hit_k[uslot]    = (s_dec_hit.matched != 0) ? s_dec_hit.valid_k : 0;
        }
    }
}

__global__ void __launch_bounds__(32) recall_v4_apply_ngram_prior_step_kernel(
    const void* __restrict__ d_ws,
    const void* __restrict__ d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int64_t* __restrict__ d_pending_tokens_i64,
    int32_t capacity,
    const int64_t* __restrict__ d_candidates_i64,
    int64_t cand_stride,
    int32_t cand_cols,
    int32_t prefix_offset,
    const int32_t* __restrict__ d_slots_i32,
    void* __restrict__ d_draft_logits,
    int32_t logits_is_bf16,
    int64_t logit_stride,
    float prior_scale,
    int32_t B,
    int32_t V
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= B || threadIdx.x != 0) return;

    const HostSeqlockRecallCtrl* ctrl = resolve_const_ctrl(d_mailbox_u8, mailbox_bytes);
    if (ctrl != nullptr) {
        const uint32_t mf_low = *reinterpret_cast<const volatile uint32_t*>(&ctrl->mode_flags) & kModeFlagMaskLow;
        if ((mf_low & 16u) != 0u || (mf_low != 0u && (mf_low & 4u) == 0u)) {
            return;
        }
    }

    ConstGpuSamViews cv = make_const_views(d_ws);
    if (cv.hdr->magic != kGpuSamMagic || prior_scale <= 0.0f) return;

    const int32_t raw_slot = (d_slots_i32 != nullptr) ? d_slots_i32[b] : 0;
    if (raw_slot < 0 || raw_slot >= capacity) return;
    const int32_t slot = raw_slot & 63;
    const int32_t pend = static_cast<int32_t>(d_pending_tokens_i64[raw_slot]);

    // Suppress soft Trigram shift if a verbatim GPU SAM chain is already locked (pure VRAM read!)
    const int64_t cur_gen = cv.hdr->slot_gen[slot];
    if (cv.hdr->slot_last_hit_gen[slot] == cur_gen &&
        cv.hdr->slot_last_hit_pend[slot] == pend &&
        cv.hdr->slot_last_hit_lcs[slot] >= 6 &&
        cv.hdr->slot_last_hit_k[slot] > 0) {
        return;
    }
    if (ctrl != nullptr && *reinterpret_cast<const volatile uint32_t*>(&ctrl->enabled) != 0u) {
        const HostSeqlockSlotHint* rhp = &ctrl->hints[slot];
        if ((rhp->source_tier == 2u || rhp->source_tier == 3u) &&
            rhp->generation == cur_gen &&
            rhp->expected_pending == pend &&
            rhp->lcs_len >= 8 &&
            rhp->valid_k > 0) {
            return;
        }
    }

    if (prefix_offset <= 0 || d_candidates_i64 == nullptr || cand_cols < prefix_offset) return;
    int32_t prev1 = -1;
    int32_t prev2 = -1;
    if (prefix_offset == 1) {
        prev1 = static_cast<int32_t>(d_candidates_i64[static_cast<int64_t>(b) * cand_stride]);
        prev2 = pend;
    } else {
        prev1 = static_cast<int32_t>(d_candidates_i64[static_cast<int64_t>(b) * cand_stride + (prefix_offset - 1)]);
        prev2 = static_cast<int32_t>(d_candidates_i64[static_cast<int64_t>(b) * cand_stride + (prefix_offset - 2)]);
    }
    if (prev1 < 0 || prev2 < 0) return;

    int32_t t0 = -1;
    float   w0 = 0.0f;

    const uint32_t h3 = hash_trigram(slot, prev2, prev1);
    const GpuNgramBucket bk3 = cv.trigram[h3 & kGpuNgramMask];
    if (bk3.tag == (h3 | 1u)) {
        const uint32_t c0 = bk3.entries[0] >> 20;
        const uint32_t c1 = bk3.entries[1] >> 20;
        const uint32_t c2 = bk3.entries[2] >> 20;
        // Strict dominance gate: >= 8 occurrences and >= 5x competing continuations -> 0 prose noise!
        if (c0 >= 8u && c0 >= (c1 + c2) * 5u) {
            const float sum3 = static_cast<float>(c0 + c1 + c2);
            const float denom = log1pf(sum3 + 1.0f);
            const float scale3 = 0.05f * prior_scale / denom;
            t0 = static_cast<int32_t>(bk3.entries[0] & 0xFFFFFu);
            w0 = fminf(0.10f, scale3 * log1pf(static_cast<float>(c0)));
        }
    }

    if (t0 >= 0 && t0 < V && w0 > 0.0f) {
        const uint32_t h2 = hash_bigram(slot, prev1);
        const GpuNgramBucket bk2 = cv.bigram[h2 & kGpuNgramMask];
        if (bk2.tag == (h2 | 1u)) {
            const uint32_t c0 = bk2.entries[0] >> 20;
            const uint32_t c1 = bk2.entries[1] >> 20;
            const uint32_t c2 = bk2.entries[2] >> 20;
            const float sum2 = static_cast<float>(c0 + c1 + c2);
            if (sum2 > 0.0f && c0 > 0u && static_cast<int32_t>(bk2.entries[0] & 0xFFFFFu) == t0) {
                const float scale2_on = 0.015f * prior_scale / log1pf(sum2 + 2.0f);
                w0 = fminf(0.10f, w0 + scale2_on * log1pf(static_cast<float>(c0)));
            }
        }
        const int64_t row_off = static_cast<int64_t>(b) * logit_stride;
        if (logits_is_bf16 != 0) {
            __nv_bfloat16* row = reinterpret_cast<__nv_bfloat16*>(d_draft_logits) + row_off;
            row[t0] = __float2bfloat16_rn(__bfloat162float(row[t0]) + w0);
        } else {
            float* row = reinterpret_cast<float*>(d_draft_logits) + row_off;
            row[t0] += w0;
        }
    }
}

__global__ void __launch_bounds__(256, 1) recall_v4_propose_and_gate_kernel(
    void* __restrict__ d_ws,
    void* __restrict__ d_mailbox_u8,
    uint64_t mailbox_bytes,
    const int32_t* __restrict__ d_row_slots_i32,
    const int64_t* __restrict__ d_row_gens_i64,
    const uint8_t* __restrict__ d_submitted_u8,
    const int32_t* __restrict__ d_prefix_limits_i32,
    int64_t* __restrict__ d_candidates_i64,
    int64_t* __restrict__ d_drafts_i64,
    uint8_t* __restrict__ d_valid_u8,
    float* __restrict__ d_probabilities_f32,
    const float* __restrict__ d_raw_conf_f32,
    float* __restrict__ d_cal_conf_out_f32,
    int32_t* __restrict__ d_selected_m_out_i32,
    const void* __restrict__ d_frame_ptr,
    int32_t frame_is_i64,
    float* __restrict__ d_conf_frame_out_f32,
    int32_t num_frames,
    int32_t cap,
    int32_t out_d,
    int32_t B,
    int32_t D,
    int32_t V
) {
    __shared__ float     s_top1_lut[10];
    __shared__ int32_t   s_bridge[4];
    __shared__ GpuSamHit s_gpu_hit;
    __shared__ int32_t   s_override_tok[kMaxRecallChain];
    __shared__ uint8_t   s_override_active[kMaxRecallChain];
    __shared__ float     s_cal_conf[kMaxRecallChain];
    __shared__ float     s_host_conf[kMaxRecallChain];
    __shared__ int32_t   s_selected_m;
    __shared__ int32_t   s_host_limit;
    __shared__ int32_t   s_first_div;
    __shared__ int32_t   s_row_active;
    __shared__ int32_t   s_fast_dspark_sel_m;
    __shared__ uint8_t   s_fast_dspark_sub;

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= B) return;

    if (d_mailbox_u8 != nullptr) {
        if (threadIdx.x == 0) {
            const HostSeqlockRecallCtrl* fast_ctrl = resolve_const_ctrl(d_mailbox_u8, mailbox_bytes);
            const uint32_t mf_low = (fast_ctrl != nullptr)
                ? (*reinterpret_cast<const volatile uint32_t*>(&fast_ctrl->mode_flags) & kModeFlagMaskLow)
                : 0u;
            const bool is_fast_off = (fast_ctrl != nullptr) && ((mf_low & 16u) != 0u);
            if (is_fast_off) {
                const uint8_t sub = (d_submitted_u8 != nullptr) ? d_submitted_u8[b] : 1u;
                const int32_t host_limit = (sub == 0u || D <= 0)
                    ? 1
                    : ((d_prefix_limits_i32 != nullptr && d_prefix_limits_i32[b] > 0)
                        ? min(d_prefix_limits_i32[b], D + 1)
                        : (D + 1));
                s_fast_dspark_sub   = sub;
                s_fast_dspark_sel_m = max(1, host_limit);
            } else {
                s_fast_dspark_sub   = 0u;
                s_fast_dspark_sel_m = -1;
            }
        }
        __syncthreads();
        const int32_t sel_m = s_fast_dspark_sel_m;
        if (sel_m >= 1) {
            const uint8_t sub = s_fast_dspark_sub;
            const int32_t active_drafts = sel_m - 1;
            float my_rc = 0.0f;
            if (threadIdx.x < static_cast<uint32_t>(D)) {
                const int32_t d = static_cast<int32_t>(threadIdx.x);
                const uint8_t prev_v = (d_valid_u8 != nullptr) ? d_valid_u8[b * D + d] : 1u;
                const bool keep = (sub != 0u && d < active_drafts && prev_v != 0u);
                if (d_valid_u8 != nullptr) d_valid_u8[b * D + d] = keep ? 1u : 0u;
                my_rc = (keep && d_raw_conf_f32 != nullptr)
                    ? fminf(fmaxf(d_raw_conf_f32[b * D + d], 0.0f), 1.0f)
                    : 0.0f;
                if (d_cal_conf_out_f32 != nullptr) d_cal_conf_out_f32[b * D + d] = my_rc;
            }
            if (d_conf_frame_out_f32 != nullptr && d_frame_ptr != nullptr && num_frames > 0 && cap > 0 && out_d > 0) {
                int64_t fr = frame_is_i64
                    ? *reinterpret_cast<const int64_t*>(d_frame_ptr)
                    : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d_frame_ptr));
                int32_t f_idx = static_cast<int32_t>(fr % static_cast<int64_t>(num_frames));
                if (f_idx < 0) f_idx += num_frames;
                if (b < cap) {
                    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < out_d; c += static_cast<int32_t>(blockDim.x)) {
                        const float v_pub = (c < D && c == static_cast<int32_t>(threadIdx.x)) ? my_rc : 0.0f;
                        d_conf_frame_out_f32[(static_cast<size_t>(f_idx) * cap + b) * out_d + c] = v_pub;
                    }
                }
                if (b == 0 && B < cap) {
                    float* frame_base = d_conf_frame_out_f32 + static_cast<size_t>(f_idx) * cap * out_d;
                    for (int32_t idx = B * out_d + static_cast<int32_t>(threadIdx.x); idx < cap * out_d; idx += static_cast<int32_t>(blockDim.x)) {
                        frame_base[idx] = 0.0f;
                    }
                }
            }
            if (threadIdx.x == 0 && d_selected_m_out_i32 != nullptr) d_selected_m_out_i32[b] = sel_m;
            return;
        }
    }

    ConstGpuSamViews cv = make_const_views(d_ws);
    if (threadIdx.x < 10) s_top1_lut[threadIdx.x] = cv.hdr->cal.top1_lut[threadIdx.x];
    if (threadIdx.x < static_cast<uint32_t>(kMaxRecallChain)) {
        s_override_tok[threadIdx.x]    = -1;
        s_override_active[threadIdx.x] = 0u;
        s_cal_conf[threadIdx.x]        = 0.0f;
        s_host_conf[threadIdx.x]       = 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint8_t sub  = (d_submitted_u8 != nullptr) ? d_submitted_u8[b] : 1u;
        const int32_t slot = (d_row_slots_i32 != nullptr) ? d_row_slots_i32[b] : 0;
        const int64_t gen  = (d_row_gens_i64 != nullptr) ? d_row_gens_i64[b] : 0LL;

        if (sub == 0u || D <= 0) {
            s_row_active = 0;
            s_selected_m = 1;
            s_host_limit = 1;
            s_first_div  = kMaxRecallChain;
        } else {
            s_row_active = 1;
            const int32_t host_limit = (d_prefix_limits_i32 != nullptr && d_prefix_limits_i32[b] > 0)
                ? min(d_prefix_limits_i32[b], D + 1)
                : (D + 1);
            s_host_limit = host_limit;
            s_first_div  = kMaxRecallChain;
            const int32_t next_pending = static_cast<int32_t>(d_candidates_i64[b * (D + 1)]);
            const int32_t nb = min(D, 3);
            for (int32_t i = 0; i < 4; ++i) {
                s_bridge[i] = (i < nb) ? static_cast<int32_t>(d_drafts_i64[b * D + i]) : -1;
            }

            const HostSeqlockRecallCtrl* ctrl = resolve_const_ctrl(d_mailbox_u8, mailbox_bytes);
            bool allow_gpu_sam   = true;
            bool allow_host_hint = false;
            bool allow_t8_gate   = (ctrl == nullptr);
            bool raw_dspark_only = false;
            if (ctrl != nullptr) {
                const uint32_t mf_low = *reinterpret_cast<const volatile uint32_t*>(&ctrl->mode_flags) & kModeFlagMaskLow;
                const bool host_en = (load_acq_sys_u32(&ctrl->enabled) != 0u);
                if ((mf_low & 16u) != 0u) {
                    allow_gpu_sam   = false;
                    allow_host_hint = false;
                    allow_t8_gate   = false;
                    raw_dspark_only = true;
                } else if (mf_low != 0u) {
                    allow_gpu_sam   = ((mf_low & 1u) != 0u);
                    allow_host_hint = host_en && ((mf_low & 2u) != 0u);
                    allow_t8_gate   = ((mf_low & 8u) != 0u);
                } else {
                    allow_gpu_sam   = true;
                    allow_host_hint = host_en;
                    // Respect Helios native scheduler prefix_limits when mailbox is attached unless bit 3 requested
                    allow_t8_gate   = false;
                }
            }

            const int32_t min_ngram = (cv.hdr->cal.min_retrieval_ngram >= 6) ? cv.hdr->cal.min_retrieval_ngram : kMinRetrievalNgram;
            const float min_uniq = (cv.hdr->cal.min_uniqueness > 0.0f) ? cv.hdr->cal.min_uniqueness : 0.75f;

            s_gpu_hit.matched = 0;
            if (allow_gpu_sam && cv.hdr->magic == kGpuSamMagic) {
                GpuSamViews vw = make_views(d_ws);
                vw.hdr->total_queries += 1ULL;
                sam_query_core_smem(d_ws, next_pending, s_bridge, nb, &s_gpu_hit);
                const uint32_t uslot = static_cast<uint32_t>(slot >= 0 ? (slot & 63) : 0);
                ht6_1m_query_smem(cv, uslot, next_pending, s_bridge, nb, &s_gpu_hit);
                if (s_gpu_hit.matched != 0) vw.hdr->total_hits += 1ULL;
            }

            bool    host_matched = false;
            int32_t host_lcs     = 0;
            int32_t host_k       = 0;
            float   host_uniq    = 0.0f;
            if (allow_host_hint && ctrl != nullptr && slot >= 0 && slot < static_cast<int32_t>(kMaxTrackSlots)) {
                const uint32_t uslot_h  = static_cast<uint32_t>(slot & 63);
                const int32_t  cur_prev = (cv.hdr->magic == kGpuSamMagic) ? cv.hdr->slot_last_tok[uslot_h] : -1;
                const HostSeqlockSlotHint* hp = &ctrl->hints[slot];
                const uint64_t s1 = load_vol_u64(&hp->seq1);
                if ((s1 & 1ULL) == 0ULL && s1 != 0ULL) {
                    const int64_t  h_gen  = hp->generation;
                    const int32_t  h_pend = hp->expected_pending;
                    const int32_t  h_lcs  = hp->lcs_len;
                    const int32_t  h_k    = hp->valid_k;
                    const uint32_t h_tier = hp->source_tier;
                    const uint32_t u_bits = hp->extra_meta[0];
                    const int32_t  h_br   = static_cast<int32_t>(hp->extra_meta[1]);
                    const int32_t  h_prev = static_cast<int32_t>(hp->extra_meta[5]);
                    if ((h_tier == 2u || h_tier == 3u) && h_gen == gen && h_pend == next_pending &&
                        (cur_prev < 0 || h_prev < 0 || h_prev == cur_prev) &&
                        h_br == 0 && h_lcs >= 8 && h_k > 0) {
                        const float h_u = (u_bits != 0u) ? __uint_as_float(u_bits) : 1.0f;
                        if (h_u >= 0.90f && s1 == load_vol_u64(&hp->seq2)) {
                            host_matched = true;
                            host_lcs     = h_lcs;
                            host_k       = min(h_k, kMaxRecallChain - 1);
                            host_uniq    = h_u;
                        }
                    }
                }
            }

            bool    use_retrieval = false;
            bool    choose_gpu    = false;
            int32_t win_lcs       = 0;
            int32_t win_k         = 0;
            int32_t win_bridge    = 0;
            float   win_uniq      = 0.0f;

            const bool gpu_ok = (s_gpu_hit.matched != 0 &&
                                 s_gpu_hit.lcs_len >= min_ngram &&
                                 s_gpu_hit.uniqueness_score >= min_uniq &&
                                 s_gpu_hit.valid_k > 0);
            if (gpu_ok) {
                choose_gpu    = true;
                use_retrieval = true;
            } else if (host_matched) {
                choose_gpu    = false;
                use_retrieval = true;
            }

            if (use_retrieval) {
                if (choose_gpu) {
                    win_lcs    = s_gpu_hit.lcs_len;
                    win_k      = s_gpu_hit.valid_k;
                    win_bridge = s_gpu_hit.bridge_offset;
                    win_uniq   = s_gpu_hit.uniqueness_score;
                    for (int32_t j = 0; j < win_k && (win_bridge + j) < D; ++j) {
                        const int32_t d = win_bridge + j;
                        const int32_t rtok = s_gpu_hit.tokens[j];
                        if (rtok >= 0 && rtok < V) {
                            s_override_tok[d]    = rtok;
                            s_override_active[d] = 1u;
                        }
                    }
                } else {
                    win_lcs    = host_lcs;
                    win_k      = host_k;
                    win_bridge = 0;
                    win_uniq   = host_uniq;
                    const HostSeqlockSlotHint* hp = &ctrl->hints[slot];
                    for (int32_t j = 0; j < win_k && j < D; ++j) {
                        const int32_t rtok = hp->recalled[j];
                        if (rtok >= 0 && rtok < V) {
                            s_override_tok[j]    = rtok;
                            s_override_active[j] = 1u;
                        }
                    }
                }
            }

            const int32_t max_d = min(D, kMaxRecallChain);
            if (use_retrieval) {
                for (int32_t d = 0; d < max_d; ++d) {
                    if (s_override_active[d] != 0u) {
                        const uint8_t ov = (d_valid_u8 != nullptr) ? d_valid_u8[b * D + d] : 1u;
                        const int32_t dt = static_cast<int32_t>(d_drafts_i64[b * D + d]);
                        if (ov == 0u || dt != s_override_tok[d]) {
                            s_first_div = d;
                            break;
                        }
                    }
                }
                if (s_first_div < max_d) {
                    const float div_raw_c = (d_raw_conf_f32 != nullptr) ? d_raw_conf_f32[b * D + s_first_div] : 0.0f;
                    const bool weak_or_bridged = (win_bridge > 0) || (win_lcs < 9) || (win_uniq < 0.99f) || (!choose_gpu && win_lcs < 10);
                    const bool rest_blind_d0 = (!choose_gpu) && (s_first_div == 0) && (div_raw_c > 0.55f);
                    if (rest_blind_d0 || (weak_or_bridged && div_raw_c > 0.86f)) {
                        use_retrieval = false;
                        s_first_div   = kMaxRecallChain;
                        for (int32_t d = 0; d < kMaxRecallChain; ++d) s_override_active[d] = 0u;
                    }
                }
            }

            const float lcs_bonus = fminf(0.14f, 0.012f * static_cast<float>(max(0, win_lcs - 6)));
            const float base_ret  = fminf(0.966f, (0.825f + lcs_bonus) * win_uniq);
            const bool boost_host_forecast = ((win_lcs - win_bridge) >= 8 && win_uniq >= 0.88f);
            float ret_decay = 1.0f;
            for (int32_t d = 0; d < max_d; ++d) {
                const uint8_t orig_v = (d_valid_u8 != nullptr) ? d_valid_u8[b * D + d] : 1u;
                const float raw_c = (d_raw_conf_f32 != nullptr && orig_v != 0u) ? d_raw_conf_f32[b * D + d] : 0.0f;
                const float raw_clamped = fminf(fmaxf(raw_c, 0.0f), 1.0f);
                float p_cal = raw_dspark_only
                    ? raw_clamped
                    : ((orig_v != 0u) ? calibrate_t8_top1(s_top1_lut, raw_c) : 0.0f);
                float p_host = raw_clamped;
                if (s_override_active[d] != 0u) {
                    const float r_boost = base_ret * ret_decay;
                    p_cal = fmaxf(p_cal, r_boost);
                    if (boost_host_forecast) p_host = fmaxf(p_host, r_boost);
                    ret_decay *= 0.972f;
                }
                s_cal_conf[d]  = p_cal;
                s_host_conf[d] = p_host;
            }

            int32_t m_star = host_limit;
            if (allow_t8_gate) {
                if (!use_retrieval) {
                    const int32_t narrow_floor = min(host_limit, kNarrowMMin);
                    const int32_t narrow_ceil  = min(host_limit, kNarrowMMax);
                    m_star = narrow_floor;
                    float cum_surv = 1.0f;
                    for (int32_t d = 0; d < min(max_d, 3); ++d) cum_surv *= s_cal_conf[d];
                    if (narrow_ceil >= 5 && max_d >= 4) {
                        const float surv4 = cum_surv * s_cal_conf[3];
                        if (surv4 >= cv.hdr->cal.narrow_surv_m5) {
                            m_star = 5;
                            if (narrow_ceil >= 6 && max_d >= 5) {
                                const float surv5 = surv4 * s_cal_conf[4];
                                if (surv5 >= cv.hdr->cal.narrow_surv_m6) m_star = 6;
                            }
                        }
                    }
                } else {
                    const int32_t chain_m = 1 + min(D, win_bridge + win_k);
                    const int32_t target_wide = (chain_m >= kWideMMin) ? min(kWideMMax, chain_m) : max(kNarrowMMin, chain_m);
                    float cum_surv = 1.0f;
                    int32_t surv_m = min(host_limit, max(kNarrowMMin, 1 + win_bridge));
                    for (int32_t d = 0; d < min(max_d, target_wide - 1); ++d) {
                        cum_surv *= s_cal_conf[d];
                        if (d + 2 <= surv_m || cum_surv >= cv.hdr->cal.wide_surv_m10) surv_m = d + 2;
                        else break;
                    }
                    m_star = min(host_limit, surv_m);
                }
            }
            s_selected_m = max(1, min(host_limit, m_star));
        }
    }
    __syncthreads();

    if (s_row_active == 0) {
        if (threadIdx.x == 0 && d_selected_m_out_i32 != nullptr) d_selected_m_out_i32[b] = 1;
        if (d_conf_frame_out_f32 != nullptr && d_frame_ptr != nullptr && num_frames > 0 && cap > 0 && out_d > 0) {
            int64_t fr = frame_is_i64
                ? *reinterpret_cast<const int64_t*>(d_frame_ptr)
                : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d_frame_ptr));
            int32_t f_idx = static_cast<int32_t>(fr % static_cast<int64_t>(num_frames));
            if (f_idx < 0) f_idx += num_frames;
            if (b < cap) {
                for (int32_t c = static_cast<int32_t>(threadIdx.x); c < out_d; c += static_cast<int32_t>(blockDim.x)) {
                    d_conf_frame_out_f32[(static_cast<size_t>(f_idx) * cap + b) * out_d + c] = 0.0f;
                }
            }
            if (b == 0 && B < cap) {
                float* frame_base = d_conf_frame_out_f32 + static_cast<size_t>(f_idx) * cap * out_d;
                for (int32_t idx = B * out_d + static_cast<int32_t>(threadIdx.x); idx < cap * out_d; idx += static_cast<int32_t>(blockDim.x)) {
                    frame_base[idx] = 0.0f;
                }
            }
        }
        return;
    }

    const int32_t active_drafts = s_selected_m - 1;
    const int32_t commit_drafts = (d_conf_frame_out_f32 != nullptr)
        ? max(active_drafts, s_host_limit - 1)
        : active_drafts;
    const int32_t first_div = s_first_div;

    if (d_probabilities_f32 != nullptr) {
        const int32_t max_d = min(D, kMaxRecallChain);
        for (int32_t d = first_div; d < max_d; ++d) {
            if (d < commit_drafts && s_override_active[d] != 0u) {
                const int32_t rtok = s_override_tok[d];
                float* prob_row = d_probabilities_f32 + (static_cast<size_t>(b * D + d) * static_cast<size_t>(V));
                const int32_t vec4_n = V >> 2;
                float4* prob_v4 = reinterpret_cast<float4*>(prob_row);
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < vec4_n; idx += static_cast<int32_t>(blockDim.x)) {
                    prob_v4[idx] = z4;
                }
                for (int32_t idx = (vec4_n << 2) + static_cast<int32_t>(threadIdx.x); idx < V; idx += static_cast<int32_t>(blockDim.x)) {
                    prob_row[idx] = 0.0f;
                }
                __syncthreads();
                if (threadIdx.x == 0 && rtok >= 0 && rtok < V) {
                    prob_row[rtok] = 1.0f;
                }
            }
        }
    }

    if (threadIdx.x < static_cast<uint32_t>(D)) {
        const int32_t d = static_cast<int32_t>(threadIdx.x);
        const bool keep = (d < commit_drafts);
        if (keep && d >= first_div && d < kMaxRecallChain && s_override_active[d] != 0u) {
            const int64_t rtok64 = static_cast<int64_t>(s_override_tok[d]);
            d_drafts_i64[b * D + d]               = rtok64;
            d_candidates_i64[b * (D + 1) + d + 1] = rtok64;
        }
        if (d_valid_u8 != nullptr) {
            const uint8_t prev_v = d_valid_u8[b * D + d];
            const bool force_v = (keep && d < kMaxRecallChain && s_override_active[d] != 0u);
            d_valid_u8[b * D + d] = (keep && (prev_v != 0u || force_v)) ? 1u : 0u;
        }
        if (d_cal_conf_out_f32 != nullptr) {
            d_cal_conf_out_f32[b * D + d] = (d < commit_drafts && d < kMaxRecallChain) ? s_cal_conf[d] : 0.0f;
        }
    }
    if (d_conf_frame_out_f32 != nullptr && d_frame_ptr != nullptr && num_frames > 0 && cap > 0 && out_d > 0) {
        int64_t fr = frame_is_i64
            ? *reinterpret_cast<const int64_t*>(d_frame_ptr)
            : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d_frame_ptr));
        int32_t f_idx = static_cast<int32_t>(fr % static_cast<int64_t>(num_frames));
        if (f_idx < 0) f_idx += num_frames;
        const int32_t orig_d_lim = s_host_limit - 1;
        if (b < cap) {
            for (int32_t c = static_cast<int32_t>(threadIdx.x); c < out_d; c += static_cast<int32_t>(blockDim.x)) {
                const float v_pub = (c < D && c < orig_d_lim && c < kMaxRecallChain) ? s_host_conf[c] : 0.0f;
                d_conf_frame_out_f32[(static_cast<size_t>(f_idx) * cap + b) * out_d + c] = v_pub;
            }
        }
        if (b == 0 && B < cap) {
            float* frame_base = d_conf_frame_out_f32 + static_cast<size_t>(f_idx) * cap * out_d;
            for (int32_t idx = B * out_d + static_cast<int32_t>(threadIdx.x); idx < cap * out_d; idx += static_cast<int32_t>(blockDim.x)) {
                frame_base[idx] = 0.0f;
            }
        }
    }
    if (threadIdx.x == 0 && d_selected_m_out_i32 != nullptr) {
        d_selected_m_out_i32[b] = commit_drafts + 1;
    }
}

__global__ void __launch_bounds__(32) recall_v4_query_debug_kernel(
    void* d_ws,
    int32_t slot_id,
    int32_t next_pending,
    const int32_t* __restrict__ d_bridge_tokens,
    int32_t num_bridge,
    int32_t* __restrict__ d_out_meta_i32,
    int32_t* __restrict__ d_out_tokens_i32
) {
    __shared__ int32_t   s_br[4];
    __shared__ GpuSamHit s_hit;
    if (threadIdx.x < 4) {
        s_br[threadIdx.x] = (d_bridge_tokens != nullptr && threadIdx.x < num_bridge) ? d_bridge_tokens[threadIdx.x] : -1;
    }
    __syncwarp();
    if (threadIdx.x == 0) {
        ConstGpuSamViews cv = make_const_views(d_ws);
        sam_query_core_smem(d_ws, next_pending, s_br, num_bridge, &s_hit);
        const uint32_t uslot = static_cast<uint32_t>(slot_id >= 0 ? (slot_id & 63) : 0);
        ht6_1m_query_smem(cv, uslot, next_pending, s_br, num_bridge, &s_hit);
        d_out_meta_i32[0] = s_hit.matched;
        d_out_meta_i32[1] = s_hit.lcs_len;
        d_out_meta_i32[2] = s_hit.valid_k;
        d_out_meta_i32[3] = s_hit.bridge_offset;
        d_out_meta_i32[4] = s_hit.matched_pos;
        d_out_meta_i32[5] = static_cast<int32_t>(cv.hdr->num_tokens);
        d_out_meta_i32[6] = static_cast<int32_t>(cv.hdr->num_nodes);
        d_out_meta_i32[7] = static_cast<int32_t>(cv.hdr->total_hits);
        for (int i = 0; i < kMaxRecallChain; ++i) {
            d_out_tokens_i32[i] = s_hit.tokens[i];
        }
    }
}

inline T8Calibration default_t8_calibration() {
    T8Calibration c;
    static constexpr float kTop1[10] = {
        0.054081f, 0.207768f, 0.308953f, 0.399610f, 0.497703f,
        0.603509f, 0.693934f, 0.794942f, 0.859243f, 0.966039f
    };
    static constexpr float kNonTop1[10] = {
        0.057810f, 0.223828f, 0.339815f, 0.415623f, 0.483764f,
        0.541427f, 0.590580f, 0.658525f, 0.658525f, 0.783314f
    };
    std::memcpy(c.top1_lut, kTop1, sizeof(kTop1));
    std::memcpy(c.non_top1_lut, kNonTop1, sizeof(kNonTop1));
    c.marginal_cost_ms    = 1.95f;
    c.base_m4_step_ms     = 18.62f;
    c.narrow_surv_m5      = 0.18f;
    c.narrow_surv_m6      = 0.15f;
    c.wide_surv_m10       = 0.14f;
    c.min_retrieval_ngram = kMinRetrievalNgram;
    c.min_uniqueness      = 0.75f;
    return c;
}

inline uint64_t ws_bytes() {
    return kTotalGpuSamWsBytes;
}

inline cudaError_t launch_init_ws(void* d_ws, uint64_t ws_len, cudaStream_t stream) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(d_ws, 0, static_cast<size_t>(kTotalGpuSamWsBytes), stream);
    if (err != cudaSuccess) return err;
    recall_v4_init_kernel<<<1, 32, 0, stream>>>(d_ws, default_t8_calibration());
    return cudaGetLastError();
}

inline cudaError_t launch_ingest_prefill(
    void*          d_ws,
    uint64_t       ws_len,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int64_t* d_tokens_i64,
    const int32_t* d_live_counts_i32,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    int32_t        max_tokens,
    cudaStream_t   stream
) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes || !d_tokens_i64) return cudaErrorInvalidValue;
    if (max_tokens <= 0) return cudaSuccess;
    recall_v4_prefill_reserve_kernel<<<1, 256, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_tokens_i64, d_live_counts_i32, d_row_slots_i32, d_row_gens_i64, max_tokens
    );
    recall_v4_clear_wrap_tables_kernel<<<256, 256, 0, stream>>>(d_ws);
    const int gx = min(max((max_tokens + 255) / 256, 1), 256);
    recall_v4_prefill_index_kernel<<<static_cast<uint32_t>(gx), 256, 0, stream>>>(d_ws, d_tokens_i64);
    return cudaGetLastError();
}

inline cudaError_t launch_ingest_prefill_packed(
    void*          d_ws,
    uint64_t       ws_len,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int64_t* d_tokens_i64,
    const int32_t* d_query_start_loc_i32,
    const int32_t* d_lengths_i32,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    int32_t        num_rows,
    int32_t        max_tokens,
    cudaStream_t   stream
) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes || !d_tokens_i64 || !d_query_start_loc_i32 || !d_lengths_i32) {
        return cudaErrorInvalidValue;
    }
    if (num_rows <= 0 || max_tokens <= 0) return cudaSuccess;
    const int32_t eff_rows = min(num_rows, static_cast<int32_t>(kMaxPackedRows));
    recall_v4_prefill_packed_reserve_kernel<<<1, 256, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_tokens_i64, d_query_start_loc_i32, d_lengths_i32, d_row_slots_i32, d_row_gens_i64,
        eff_rows, max_tokens
    );
    recall_v4_clear_wrap_tables_kernel<<<256, 256, 0, stream>>>(d_ws);
    const int gx = min(max((max_tokens + 255) / 256, 1), 256);
    const dim3 grid(static_cast<uint32_t>(gx), static_cast<uint32_t>(eff_rows), 1u);
    recall_v4_prefill_packed_index_kernel<<<grid, 256, 0, stream>>>(d_ws, d_tokens_i64);
    return cudaGetLastError();
}

inline cudaError_t launch_ingest_decode(
    void*          d_ws,
    uint64_t       ws_len,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    const int64_t* d_candidates_i64,
    const int64_t* d_emitted_ids_i64,
    const int32_t* d_emitted_count_i32,
    int32_t        B,
    int32_t        W,
    cudaStream_t   stream
) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes || !d_row_slots_i32 || !d_row_gens_i64 ||
        !d_candidates_i64 || !d_emitted_ids_i64 || !d_emitted_count_i32) {
        return cudaErrorInvalidValue;
    }
    if (B <= 0 || W <= 0) return cudaSuccess;
    recall_v4_decode_ingest_kernel<<<1, 32, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_row_slots_i32, d_row_gens_i64, d_candidates_i64, d_emitted_ids_i64, d_emitted_count_i32,
        B, W
    );
    return cudaGetLastError();
}

inline cudaError_t launch_propose_and_gate(
    void*          d_ws,
    uint64_t       ws_len,
    void*          d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int32_t* d_row_slots_i32,
    const int64_t* d_row_gens_i64,
    const uint8_t* d_submitted_u8,
    const int32_t* d_prefix_limits_i32,
    int64_t*       d_candidates_i64,
    int64_t*       d_drafts_i64,
    uint8_t*       d_valid_u8,
    float*         d_probabilities_f32,
    const float*   d_raw_conf_f32,
    float*         d_cal_conf_out_f32,
    int32_t*       d_selected_m_out_i32,
    const void*    d_frame_ptr,
    int32_t        frame_is_i64,
    float*         d_conf_frame_out_f32,
    int32_t        num_frames,
    int32_t        cap,
    int32_t        out_d,
    int32_t        B,
    int32_t        D,
    int32_t        V,
    cudaStream_t   stream
) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes || !d_candidates_i64 || !d_drafts_i64) {
        return cudaErrorInvalidValue;
    }
    if (B <= 0 || D <= 0 || D > kMaxRecallChain || V <= 0) return cudaErrorInvalidValue;
    recall_v4_propose_and_gate_kernel<<<static_cast<uint32_t>(B), 256, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_row_slots_i32, d_row_gens_i64, d_submitted_u8, d_prefix_limits_i32,
        d_candidates_i64, d_drafts_i64, d_valid_u8, d_probabilities_f32,
        d_raw_conf_f32, d_cal_conf_out_f32, d_selected_m_out_i32,
        d_frame_ptr, frame_is_i64, d_conf_frame_out_f32, num_frames, cap, out_d,
        B, D, V
    );
    return cudaGetLastError();
}

inline cudaError_t launch_apply_ngram_prior_step(
    const void*    d_ws,
    uint64_t       ws_len,
    const void*    d_mailbox_u8,
    uint64_t       mailbox_bytes,
    const int64_t* d_pending_tokens_i64,
    int32_t        capacity,
    const int64_t* d_candidates_i64,
    int64_t        cand_stride,
    int32_t        cand_cols,
    int32_t        prefix_offset,
    const int32_t* d_slots_i32,
    void*          d_draft_logits,
    int32_t        logits_is_bf16,
    int64_t        logit_stride,
    float          prior_scale,
    int32_t        B,
    int32_t        V,
    cudaStream_t   stream
) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes || !d_pending_tokens_i64 || !d_draft_logits) {
        return cudaErrorInvalidValue;
    }
    if (B <= 0 || V <= 0 || capacity <= 0) return cudaErrorInvalidValue;
    recall_v4_apply_ngram_prior_step_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        d_ws, d_mailbox_u8, mailbox_bytes,
        d_pending_tokens_i64, capacity, d_candidates_i64, cand_stride, cand_cols, prefix_offset,
        d_slots_i32, d_draft_logits, logits_is_bf16, logit_stride, prior_scale, B, V
    );
    return cudaGetLastError();
}

inline cudaError_t launch_query_debug(
    void*          d_ws,
    uint64_t       ws_len,
    int32_t        slot_id,
    int32_t        next_pending,
    const int32_t* d_bridge_tokens,
    int32_t        num_bridge,
    int32_t*       d_out_meta_i32,
    int32_t*       d_out_tokens_i32,
    cudaStream_t   stream
) {
    if (!d_ws || ws_len < kTotalGpuSamWsBytes || !d_out_meta_i32 || !d_out_tokens_i32) {
        return cudaErrorInvalidValue;
    }
    recall_v4_query_debug_kernel<<<1, 32, 0, stream>>>(
        d_ws, slot_id, next_pending, d_bridge_tokens, num_bridge, d_out_meta_i32, d_out_tokens_i32
    );
    return cudaGetLastError();
}

} // namespace xflare_recall_v4
