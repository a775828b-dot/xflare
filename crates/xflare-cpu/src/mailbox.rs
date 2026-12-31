//! Lock-free Node-0 Mapped-Host Mailbox ABI shared between SM120 CUDA Graphs (`csrc/hybrid_moe/`)
//! and the pure-Rust 8-NUMA CPU Expert Engine (`crates/xflare-cpu`).
//!
//! Layout invariants (verified in T0.5 at 2.18 us empty / 3.58 us full round-trip):
//! - Allocated via Ignition `core_storage.host_allocate("xflare_mailbox", ...)` as a single 2 MiB
//!   Node-0 Mapped-Host region so Helios maps it at the recorded CPU==GPU UVA on startup.
//! - Cache-line isolated control words: `doorbell_seq` (GPU->CPU, CL0), `done_seq` (CPU->GPU, CL1),
//!   `abort_flag` (GPU->CPU hardware `globaltimer` timeout indicator, CL2).
//! - Payload buffers follow at 64B alignment (100% model-agnostic raw BF16 activations, no
//!   backend-specific FP8 scale swizzle dependency):
//!   - `x_bf16`: `[MAX_MAILBOX_TOKENS, MAX_MAILBOX_HIDDEN]` BF16 activation words
//!   - `routes`: `[MAX_MAILBOX_ROUTES]` `CpuRoute` entries (expert_id, token_id, flags, weight)
//!   - `out_bf16`: `[MAX_MAILBOX_TOKENS, MAX_MAILBOX_HIDDEN]` BF16 CPU-computed output

use crate::CpuRoute;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const MAILBOX_MAGIC: u32 = 0x5846_4C52; // "XFLR"
pub const MAILBOX_ABI_VERSION: u32 = 10;
pub const MAX_MAILBOX_TOKENS: usize = 256;
pub const MAX_MAILBOX_HIDDEN: usize = 6144;
pub const MAX_MAILBOX_ROUTES: usize = 1536;
pub const MAX_MAILBOX_ROUTES_V9: usize = 4096;
pub const MAX_HOT_LAYERS: usize = 80;
pub const MAX_HOT_SLOTS_TRACKED: usize = 128;
pub const MAX_HOT_SLOTS_EXT: usize = 512;
pub const LEGACY_MAILBOX_V10_BYTES: usize = 6_519_360;
pub const MAILBOX_ALLOC_BYTES: usize = 8 * 1024 * 1024; // 8 MiB (4 THP pages on Node 0; 4x faster prefill chunks!)

pub const MAILBOX_FLAG_HOT_HITS: u32 = 1 << 0;
pub const MAILBOX_FLAG_ACTIVE_TOK_MASK: u32 = 1 << 1;
pub const MAILBOX_FLAG_ROUTES_EXT: u32 = 1 << 2;
pub const MAILBOX_FLAG_STAGE_V9: u32 = 1 << 3;
pub const MAILBOX_FLAG_STAGE_RING_V9: u32 = 1 << 4;
pub const MAILBOX_FLAG_MISS_GPU_STOLEN: u32 = 1 << 5;
pub const MAILBOX_FLAG_HOT_HITS_EXT: u32 = 1 << 6;
pub const TP_COOP_FLAG_DECODE_CPU: u32 = 1 << 0;
pub const TP_COOP_FLAG_STAGE_DMA: u32 = 1 << 1;
pub const MAX_MISS_GPU_SLOTS: usize = 2;
pub const MAX_MISS_GPU_EXPERTS: usize = 256;
pub const MISS_GPU_UNPINNED: u32 = 0xFFFF_FFFF;

pub const EXPERT_FMT_B12X_MXFP4: u32 = 0;
pub const EXPERT_FMT_ROW_NVFP4: u32 = 1;
pub const EXPERT_FMT_ROW_MXFP8: u32 = 2;

pub const MAILBOX_CMD_MOE_FORWARD: u32 = 1;
pub const MAILBOX_CMD_PRESTASH_L3: u32 = 2;
pub const MAILBOX_CMD_EMPTY_PING: u32 = 3;
pub const MAILBOX_CMD_STAGE_B12X_TILE: u32 = 4;
pub const MAILBOX_CMD_STAGE_DMA_TILE: u32 = 5;
pub const MAILBOX_CMD_CPUSHARE_START: u32 = 6;
pub const MAILBOX_CMD_CPUSHARE_COLLECT: u32 = 7;
pub const MAILBOX_CMD_STAGE_PREFETCH_RING: u32 = 8;
pub const MAILBOX_CMD_ELASTIC_INVALIDATE: u32 = 9;
pub const MAILBOX_CMD_BATCH_PREFILL: u32 = 10;
pub const MAX_BATCH_PREFILL_TOKENS: usize = 4096;
pub const MAX_BATCH_PREFILL_TOPK: usize = 16;
pub const MAX_CPUSHARE_EXPERTS: usize = 64;
pub const MAX_CPUSHARE_BATCH_ROWS: usize = 16384;
pub const MAX_STAGE_RING_BUFS: usize = 8;
pub const MAX_SAM_SLOTS: usize = 64;
pub const MAX_SAM_INGEST_RING: usize = 256;
pub const MAX_SAM_INLINE_TOKS: usize = 22;
pub const MAX_SAM_PREFILL_TOKS: usize = 65536;

#[repr(C, align(64))]
pub struct DoorbellLine {
    pub doorbell_seq: AtomicU64,
    pub cmd: u32,
    pub layer_id: u32,
    pub num_tokens: u32,
    pub num_routes: u32,
    pub hidden_size: u32,
    pub flags: u32,
    /// Round 3 ABI: 256-bit mask of tokens with >=1 CPU route (`flags & 2 != 0` -> valid).
    pub active_tok_mask: [u64; 4],
}

#[repr(C, align(64))]
pub struct DoneLine {
    pub done_seq: AtomicU64,
    pub status: AtomicU32, // 0 = OK, 1 = GPU_TIMEOUT, 2 = CPU_ERR
    pub _pad: [u32; 13],
}

#[repr(C, align(64))]
pub struct AbortLine {
    pub abort_flag: AtomicU32,
    pub magic: AtomicU32,
    pub abi_version: AtomicU32,
    pub timeout_count: AtomicU32,
    /// Optional GPU hardware combine wait telemetry (written by GPU `combine_kernel` only, 0 on older Cores).
    pub gpu_wait_ns: AtomicU64,
    pub combine_calls: AtomicU32,
    pub cpu_early_calls: AtomicU32,
    /// ABI v10.4+ lock-free Pre-Gate L3 prestash channel (`_pad[0..4]` packed top-8 u16 eids,
    /// `_pad[4]` layer_id, `_pad[5]` count, `_pad[6]` reserved, `_pad[7]` release-published seq).
    pub _pad: [AtomicU32; 8],
}

/// Per-layer GPU hot-slot device descriptors published once on step 0 by `hybrid_moe_dispatch_v4`
/// so the pure-Rust CPU engine can perform zero-cost inter-step async DMA dynamic hot-slot swaps.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct LayerHotDesc {
    pub hot_slot_map_ptr: u64,
    pub w1_fp4_ptr: u64,
    pub w1_bs_ptr: u64,
    pub w2_fp4_ptr: u64,
    pub w2_bs_ptr: u64,
    pub hot_slots: u32,
    pub num_experts: u32,
    pub initialized: u32,
    pub _pad: [u32; 3],
}

/// Per-layer Phase 3.5 contiguous cold-tile descriptors (appended after `layer_hot` so existing
/// v3 and v4 Cores remain 100% binary-compatible!).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct LayerTileDesc {
    pub tile_eids_ptr: u64, // int32[num_tiles, tile_size]
    pub tile_maps_ptr: u64, // int32[num_tiles, num_experts]
    pub num_tiles: u32,
    pub tile_size: u32,
    pub initialized: u32,
    pub _pad: u32,
}

/// Phase 3.6 ABI v6: Double-buffered GPU VRAM staging weight pointers published once by
/// `hybrid_stage_dma_request` so Rust's `StageDmaEngine` repacks into `MPOL_INTERLEAVE(Node 0..3)`
/// pinned RAM (`232 GB/s`) and DMAs directly to GPU VRAM via Hardware Copy Engine (`cuMemcpyHtoDAsync`),
/// achieving 100% overlap with `b12x stage_moe` Tensor Core compute and zero SM copy overhead!
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct StageBufDesc {
    pub w1_fp4_ptr: [u64; 2],
    pub w1_bs_ptr: [u64; 2],
    pub w2_fp4_ptr: [u64; 2],
    pub w2_bs_ptr: [u64; 2],
}

/// v2.4 ABI v8: Zero-VRAM Compact Zipf MXFP8 Cooperative Prefill CPU-Share descriptor (256 B).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CpuShareDesc {
    pub x_gpu_ptr: u64,
    pub ids_gpu_ptr: u64,
    pub weights_gpu_ptr: u64,
    pub tmp_gpu_ptr: u64,
    pub sc_gpu_ptr: u64,
    pub num_tokens: u32,
    pub top_k: u32,
    pub chunk_cap: u32,
    pub num_cpu_experts: u32,
    pub batch_rows: u32,
    pub more_batches: u32,
    pub mxfp8_mode: u32,
    pub compact_rows: u32,
    pub compact_overflow: u32,
    pub _pad: [u32; 13],
    pub cpu_eids: [u16; MAX_CPUSHARE_EXPERTS],
}

/// ABI v9 8-plane per-layer GPU hot-slot descriptor supporting multi-format experts
/// (`EXPERT_FMT_B12X_MXFP4`, `EXPERT_FMT_ROW_NVFP4`, `EXPERT_FMT_ROW_MXFP8`, 128 B).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct LayerHotDescV9 {
    pub hot_slot_map_ptr: u64,
    pub w1_ptr: u64,
    pub s1_ptr: u64,
    pub g1_ptr: u64,
    pub w2_ptr: u64,
    pub s2_ptr: u64,
    pub g2_ptr: u64,
    pub aux_ptr: u64,
    pub hot_slots: u32,
    pub num_experts: u32,
    pub expert_format: u32,
    pub initialized: u32,
    pub g1_cols: u32,
    pub _pad: [u32; 11],
}

/// ABI v9 double-buffered GPU VRAM staging weight pointers supporting 6 planes (`w1, s1, g1, w2, s2, g2`)
/// plus per-buffer `expert_format` (128 B).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct StageBufDescV9 {
    pub w1_ptr: [u64; 2],
    pub s1_ptr: [u64; 2],
    pub g1_ptr: [u64; 2],
    pub w2_ptr: [u64; 2],
    pub s2_ptr: [u64; 2],
    pub g2_ptr: [u64; 2],
    pub expert_format: [u32; 2],
    pub initialized: [u32; 2],
    pub g1_cols: [u32; 2],
    pub _pad: [u32; 2],
}

/// Cache-line isolated control state for read-only elastic GPU hot-expert slots sharing a prefill workspace arena (64 B).
#[repr(C, align(64))]
pub struct ElasticCtrlLine {
    pub elastic_epoch: AtomicU64,
    pub active_elastic_count: AtomicU32,
    pub _pad: [u32; 13],
}

/// Multi-buffer (`<= 8`) GPU VRAM Stage-DMA ring pointers for Phase-A attention-overlapped tile prefetching
/// and full-layer autonomous streaming Stage-DMA (`total_tiles`, `cpu_ready_tiles`, `gpu_consumed_tiles`) (448 B).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct StageRingDescV9 {
    pub w1_ptr: [u64; MAX_STAGE_RING_BUFS],
    pub s1_ptr: [u64; MAX_STAGE_RING_BUFS],
    pub g1_ptr: [u64; MAX_STAGE_RING_BUFS],
    pub w2_ptr: [u64; MAX_STAGE_RING_BUFS],
    pub s2_ptr: [u64; MAX_STAGE_RING_BUFS],
    pub g2_ptr: [u64; MAX_STAGE_RING_BUFS],
    pub num_bufs: u32,
    pub expert_format: u32,
    pub initialized: u32,
    pub total_tiles: u32,
    pub cpu_ready_tiles: u32,
    pub gpu_consumed_tiles: u32,
    pub stream_seq_started: u64,
    pub stream_seq_done: u64,
    pub g1_cols: u32,
    pub _pad: [u32; 5],
}

impl StageRingDescV9 {
    #[inline(always)]
    pub fn store_cpu_ready(&self, val: u32) {
        unsafe {
            let p = &self.cpu_ready_tiles as *const u32 as *const AtomicU32;
            (*p).store(val, Ordering::Release);
        }
    }

    #[inline(always)]
    pub fn load_gpu_consumed(&self) -> u32 {
        unsafe {
            let p = &self.gpu_consumed_tiles as *const u32 as *const AtomicU32;
            (*p).load(Ordering::Acquire)
        }
    }

    #[inline(always)]
    pub fn load_stream_started(&self) -> u64 {
        unsafe {
            let p = &self.stream_seq_started as *const u64 as *const AtomicU64;
            (*p).load(Ordering::Acquire)
        }
    }

    #[inline(always)]
    pub fn load_stream_done(&self) -> u64 {
        unsafe {
            let p = &self.stream_seq_done as *const u64 as *const AtomicU64;
            (*p).load(Ordering::Acquire)
        }
    }

    #[inline(always)]
    pub fn store_stream_done(&self, val: u64) {
        unsafe {
            let p = &self.stream_seq_done as *const u64 as *const AtomicU64;
            (*p).store(val, Ordering::Release);
        }
    }

    #[inline(always)]
    pub fn is_stream_idle(&self) -> bool {
        self.load_stream_done() >= self.load_stream_started()
    }
}

/// ABI v10.1 Decode Miss-GPU descriptor (`82,112 B`, appended strictly at the tail of `XFlareMailbox`
/// inside the existing `8 MiB` allocation so all v10 Cores preserve 100% identical field offsets!).
#[repr(C, align(64))]
pub struct MissGpuDesc {
    /// 8-NUMA shard host==GPU UVA base pointers (verified via `cuMemHostGetDevicePointer`).
    pub shard_uva_base: [u64; 8],
    /// Updated by GPU `hybrid_miss_gpu_load_b12x_nvfp4` last block with Release when UVA reads complete.
    pub load_done_seq: AtomicU64,
    /// Stolen local expert IDs for the current decode layer (`0xFFFF` = unused).
    pub active_stolen_eids: [u16; 4],
    /// 4 KiB page offsets of the stolen experts (`0xFFFFFFFF` = unused).
    pub active_stolen_page_off: [u32; 4],
    /// Number of stolen experts (`0..=2`) on the current decode layer.
    pub active_stolen_count: u32,
    /// Runtime enable flag published by Rust at boot (`0` = disabled, `1` = enabled).
    pub enabled: AtomicU32,
    /// Max experts to steal per decode layer (`0`, `1`, or `2`).
    pub max_steal: u32,
    /// Minimum unique CPU miss experts required to steal `k = 1` expert.
    pub min_unique_for_1: u32,
    /// Minimum unique CPU miss experts required to steal `k = 2` experts.
    pub min_unique_for_2: u32,
    /// Uniform 8-NUMA geometry parameters published by Rust at boot.
    pub hidden: u32,
    pub inter: u32,
    pub num_nodes: u32,
    pub inter_per_node: u32,
    pub hidden_per_node: u32,
    pub gu_bytes_per_node: u32,
    pub dn_bytes_per_node: u32,
    /// GPU block completion counter reset by dispatch and incremented by `miss_gpu_load`.
    pub load_block_counter: AtomicU32,
    pub _pad0: u32,
    /// GPU telemetry counters.
    pub steal_calls: u64,
    pub stolen_experts_total: u64,
    pub stolen_routes_total: u64,
    pub _pad1: [u32; 4],
    /// Per-layer, per-expert logical RAM slot index (`0..pin_slots[l]-1`, or `0xFFFFFFFF` = unpinned/absent).
    pub slot_page_off: [AtomicU32; MAX_HOT_LAYERS * MAX_MISS_GPU_EXPERTS],
    /// Scheme B non-uniform 8-NUMA shard geometry + per-(layer, node) pinned UVA bases.
    pub active_layer: u32,
    pub _pad2: [u32; 3],
    pub node_inter_start: [u32; 8],
    pub node_inter_count: [u32; 8],
    pub node_hidden_start: [u32; 8],
    pub node_hidden_count: [u32; 8],
    pub node_gu_bytes: [u32; 8],
    pub node_stride: [u32; 8],
    pub layer_node_base_uva: [u64; MAX_HOT_LAYERS * 8],
    pub _pad3: [u32; 12],
}


/// Multi-GPU TP cooperative control + extended hot-slot hit counters (appended strictly after
/// `miss_gpu` inside the existing 8 MiB `MAILBOX_ALLOC_BYTES` region so all legacy TP1 ABI v10
/// Cores keep 100% identical byte offsets in `0..6_519_360`!).
#[repr(C, align(64))]
pub struct TpCoopDesc {
    /// `0` on legacy TP1 Cores (treated identically to `1`), or active tensor-parallel world size (`1/2/4/8`).
    pub world_size: AtomicU32,
    /// Local TP rank (`0..world_size-1`).
    pub rank_id: AtomicU32,
    /// Bitmask of `TP_COOP_FLAG_*` (`DECODE_CPU` active on Rank 0, `STAGE_DMA` active on all ranks).
    pub flags: AtomicU32,
    /// Number of valid entries in `hot_hits_ext` written by the current decode dispatch (`0..=512`).
    pub hot_slots_ext: u32,
    pub _pad: [u32; 12],
    /// Extended per-slot hot hit counts supporting `S > 128` (e.g. TP2 `S=150`, TP4 `S=264`).
    pub hot_hits_ext: [u32; MAX_HOT_SLOTS_EXT],
}

/// ABI v10.3 GPU -> Host lock-free token commit entry for zero-wait inter-step Suffix Automaton (`128 B`).
#[repr(C, align(64))]
pub struct SamIngestEntry {
    pub entry_seq: AtomicU64,
    pub generation: i64,
    pub slot: i32,
    pub kind: u32,
    pub count: u32,
    pub next_pending: i32,
    pub tokens: [i32; MAX_SAM_INLINE_TOKS],
    pub _pad: [u32; 2],
}

/// ABI v10.3 Host -> GPU Seqlock suffix continuation hint (`128 B`, cache-line isolated per slot).
#[repr(C, align(64))]
pub struct SamSlotHint {
    pub seq1: AtomicU64,
    pub generation: i64,
    pub expected_pending: i32,
    pub lcs_len: i32,
    pub valid_k: i32,
    pub source_tier: u32,
    pub recalled: [i32; 16],
    pub extra_meta: [u32; 6],
    pub seq2: AtomicU64,
}

/// ABI v10.3 Zero-Wait Inter-Step Host SAM + Strict Causal Draft Truncation control block (`303,232 B`,
/// appended strictly after `tp_coop` inside the existing 8 MiB `MAILBOX_ALLOC_BYTES` region so all
/// existing v10/v10.2 Cores keep 100% identical byte offsets in `0..6_521_472`!).
pub const SAM_MODE_FLAG_GPU_SAM: u32 = 1 << 0;
pub const SAM_MODE_FLAG_HOST_REST: u32 = 1 << 1;
pub const SAM_MODE_FLAG_NGRAM: u32 = 1 << 2;
pub const SAM_MODE_FLAG_T8_GATE: u32 = 1 << 3;
pub const SAM_MODE_FLAG_DSPARK_ONLY: u32 = 1 << 4;
pub const SAM_MODE_FLAG_V4_GPU_SAM: u32 = 1 << 8;

#[repr(C, align(64))]
pub struct SamRecallDesc {
    pub enabled: AtomicU32,
    pub trunc_enabled: AtomicU32,
    pub tau_b1: f32,
    pub tau_b2: f32,
    pub tau_b4: f32,
    pub mode_flags: AtomicU32,
    pub ingest_write_seq: AtomicU64,
    pub ingest_read_seq: AtomicU64,
    pub sam_hits: AtomicU64,
    pub trunc_saved_tokens: AtomicU64,
    pub _pad1: [u32; 2],
    // Cache-line 1: 64K prefill chunk mirror header
    pub prefill_write_seq: AtomicU64,
    pub prefill_read_seq: AtomicU64,
    pub prefill_generation: i64,
    pub prefill_slot: i32,
    pub prefill_len: u32,
    pub _pad2: [u32; 8],
    pub prefill_tokens: [i32; MAX_SAM_PREFILL_TOKS],
    pub ingest_ring: [SamIngestEntry; MAX_SAM_INGEST_RING],
    pub hints: [SamSlotHint; MAX_SAM_SLOTS],
}

/// ABI v10.4 Single-Shot Batched Medium Prefill (`256 < T < stage_min_tokens`) DMA descriptor.
/// Strictly appended after `sam_ctrl` inside the fixed 8 MiB `xflare_mailbox` allocation
/// (100% backward compatible with all ABI v10.0..v10.3 Cores!).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BatchPrefillDesc {
    pub x_gpu_ptr: u64,
    pub miss_ids_gpu_ptr: u64,
    pub weights_gpu_ptr: u64,
    pub out_gpu_ptr: u64,
    pub num_tokens: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub layer_id: u32,
    pub flags: u32,
    pub has_miss: u32,
    pub _pad: [u32; 18],
}

#[repr(C, align(64))]
pub struct XFlareMailbox {
    pub door: DoorbellLine,
    pub done: DoneLine,
    pub abort: AbortLine,
    pub x_bf16: [u16; MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN],
    pub routes: [CpuRoute; MAX_MAILBOX_ROUTES],
    pub out_bf16: [u16; MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN],
    // ABI v4 tail (appended safely inside the existing 8 MiB allocation; 0 on legacy v3 Cores!)
    pub hot_hits: [u32; MAX_HOT_SLOTS_TRACKED],
    pub layer_hot: [LayerHotDesc; MAX_HOT_LAYERS],
    // ABI v5 tail (appended safely after `layer_hot`; 0 on v3 and v4 Cores!)
    pub layer_tiles: [LayerTileDesc; MAX_HOT_LAYERS],
    // ABI v6 tail (appended safely after `layer_tiles`; 0 on v3/v4/v5 Cores!)
    pub stage_bufs: StageBufDesc,
    // ABI v7/v8 tail (v2.3/v2.4 Cooperative Prefill CPU-Share; 0 on v3..v6 Cores!)
    pub cpushare: CpuShareDesc,
    pub cpushare_row_ids: [u32; MAX_CPUSHARE_BATCH_ROWS],
    // ABI v9 tail (appended strictly after `cpushare_row_ids` so ALL v4..v8 Cores keep 100% identical offsets!)
    pub routes_ext: [CpuRoute; MAX_MAILBOX_ROUTES_V9],
    pub layer_hot_v9: [LayerHotDescV9; MAX_HOT_LAYERS],
    pub stage_bufs_v9: StageBufDescV9,
    // ABI v9.1 elastic hot-slot + multi-buffer Stage-DMA ring tail (appended strictly after `stage_bufs_v9`!)
    pub elastic_ctrl: ElasticCtrlLine,
    pub layer_elastic_v9: [LayerHotDescV9; MAX_HOT_LAYERS],
    pub stage_ring_v9: StageRingDescV9,
    // ABI v10.1 Decode Miss-GPU adaptive steal tail (appended strictly after `stage_ring_v9` inside existing 8 MiB!)
    pub miss_gpu: MissGpuDesc,
    // ABI v10.2 Multi-GPU TP cooperative control & extended hot-slot counters (strictly appended after `miss_gpu`!)
    pub tp_coop: TpCoopDesc,
    // ABI v10.3 Zero-Wait Host SAM + Strict Causal Draft Truncation control block (strictly appended after `tp_coop`!)
    pub sam_ctrl: SamRecallDesc,
    // ABI v10.4 Single-Shot Batched Medium Prefill DMA descriptor (strictly appended after `sam_ctrl`!)
    pub batch_prefill: BatchPrefillDesc,
}

impl XFlareMailbox {
    pub const fn byte_size() -> usize {
        std::mem::size_of::<Self>()
    }

    /// Initialize header fields on startup for TP1 (backward-compatible default).
    pub fn init_header(&self) {
        self.init_header_tp(0, 1, true, true);
    }

    /// Initialize header fields on startup with explicit TP rank/world cooperative flags.
    pub fn init_header_tp(&self, rank_id: u32, world_size: u32, decode_cpu: bool, stage_dma: bool) {
        self.door.doorbell_seq.store(0, Ordering::Relaxed);
        self.done.done_seq.store(0, Ordering::Relaxed);
        self.done.status.store(0, Ordering::Relaxed);
        self.abort.abort_flag.store(0, Ordering::Relaxed);
        self.abort.timeout_count.store(0, Ordering::Relaxed);
        self.abort.abi_version.store(MAILBOX_ABI_VERSION, Ordering::Relaxed);
        self.abort.gpu_wait_ns.store(0, Ordering::Relaxed);
        self.abort.combine_calls.store(0, Ordering::Relaxed);
        self.abort.cpu_early_calls.store(0, Ordering::Relaxed);
        for slot in &self.abort._pad {
            slot.store(0, Ordering::Relaxed);
        }
        self.elastic_ctrl.elastic_epoch.store(0, Ordering::Relaxed);
        self.elastic_ctrl.active_elastic_count.store(0, Ordering::Relaxed);
        unsafe {
            let p = self as *const Self as *mut Self;
            std::ptr::write_bytes((*p).hot_hits.as_mut_ptr(), 0, MAX_HOT_SLOTS_TRACKED);
            std::ptr::write_bytes((*p).layer_hot.as_mut_ptr(), 0, MAX_HOT_LAYERS);
            std::ptr::write_bytes((*p).layer_tiles.as_mut_ptr(), 0, MAX_HOT_LAYERS);
            std::ptr::write_bytes(&mut (*p).stage_bufs as *mut StageBufDesc, 0, 1);
            std::ptr::write_bytes(&mut (*p).cpushare as *mut CpuShareDesc, 0, 1);
            std::ptr::write_bytes((*p).layer_hot_v9.as_mut_ptr(), 0, MAX_HOT_LAYERS);
            std::ptr::write_bytes(&mut (*p).stage_bufs_v9 as *mut StageBufDescV9, 0, 1);
            std::ptr::write_bytes((*p).layer_elastic_v9.as_mut_ptr(), 0, MAX_HOT_LAYERS);
            std::ptr::write_bytes(&mut (*p).stage_ring_v9 as *mut StageRingDescV9, 0, 1);
            std::ptr::write_bytes(&mut (*p).miss_gpu as *mut MissGpuDesc, 0, 1);
            for slot in (*p).miss_gpu.slot_page_off.iter() {
                slot.store(MISS_GPU_UNPINNED, Ordering::Relaxed);
            }
            (*p).miss_gpu.active_stolen_eids = [u16::MAX; 4];
            (*p).miss_gpu.active_stolen_page_off = [MISS_GPU_UNPINNED; 4];
            std::ptr::write_bytes(&mut (*p).tp_coop as *mut TpCoopDesc, 0, 1);
            std::ptr::write_bytes(&mut (*p).sam_ctrl as *mut SamRecallDesc, 0, 1);
            std::ptr::write_bytes(&mut (*p).batch_prefill as *mut BatchPrefillDesc, 0, 1);
            (*p).sam_ctrl.tau_b1 = 0.08;
            (*p).sam_ctrl.tau_b2 = 0.14;
            (*p).sam_ctrl.tau_b4 = 0.22;
        }
        let sam_en: u32 = std::env::var("XFLARE_SAM_ENABLE")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1);
        let trunc_en: u32 = std::env::var("XFLARE_CAUSAL_TRUNC_ENABLE")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1);
        if let Ok(tau_str) = std::env::var("XFLARE_CAUSAL_TRUNC_TAU") {
            let parts: Vec<f32> = tau_str
                .split(',')
                .filter_map(|x| x.trim().parse::<f32>().ok())
                .collect();
            unsafe {
                let p = self as *const Self as *mut Self;
                if parts.len() == 1 {
                    (*p).sam_ctrl.tau_b1 = parts[0];
                    (*p).sam_ctrl.tau_b2 = parts[0];
                    (*p).sam_ctrl.tau_b4 = parts[0];
                } else if parts.len() >= 3 {
                    (*p).sam_ctrl.tau_b1 = parts[0];
                    (*p).sam_ctrl.tau_b2 = parts[1];
                    (*p).sam_ctrl.tau_b4 = parts[2];
                }
            }
        }
        self.sam_ctrl.enabled.store(sam_en, Ordering::Relaxed);
        self.sam_ctrl.trunc_enabled.store(trunc_en, Ordering::Relaxed);
        let mut tp_flags = 0u32;
        if decode_cpu {
            tp_flags |= TP_COOP_FLAG_DECODE_CPU;
        }
        if stage_dma {
            tp_flags |= TP_COOP_FLAG_STAGE_DMA;
        }
        self.tp_coop.rank_id.store(rank_id, Ordering::Relaxed);
        self.tp_coop.flags.store(tp_flags, Ordering::Relaxed);
        self.tp_coop.world_size.store(world_size.max(1), Ordering::Release);
        // Publish magic with Release so GPU kernels enable live CPU mailbox handshakes.
        self.abort.magic.store(MAILBOX_MAGIC, Ordering::Release);
    }
}

const _: () = {
    assert!(std::mem::size_of::<DoorbellLine>() == 64);
    assert!(std::mem::size_of::<DoneLine>() == 64);
    assert!(std::mem::size_of::<AbortLine>() == 64);
    assert!(std::mem::size_of::<LayerHotDesc>() == 64);
    assert!(std::mem::size_of::<LayerTileDesc>() == 32);
    assert!(std::mem::size_of::<StageBufDesc>() == 64);
    assert!(std::mem::size_of::<CpuShareDesc>() == 256);
    assert!(std::mem::size_of::<LayerHotDescV9>() == 128);
    assert!(std::mem::size_of::<StageBufDescV9>() == 128);
    assert!(std::mem::size_of::<ElasticCtrlLine>() == 64);
    assert!(std::mem::size_of::<StageRingDescV9>() == 448);
    assert!(std::mem::offset_of!(XFlareMailbox, routes_ext) == 6_377_984);
    assert!(std::mem::offset_of!(XFlareMailbox, elastic_ctrl) == 6_421_120);
    assert!(std::mem::offset_of!(XFlareMailbox, miss_gpu) == 6_431_872);
    assert!(std::mem::size_of::<MissGpuDesc>() == 87_488);
    assert!(std::mem::offset_of!(XFlareMailbox, tp_coop) == LEGACY_MAILBOX_V10_BYTES);
    assert!(std::mem::size_of::<TpCoopDesc>() == 2_112);
    assert!(std::mem::size_of::<SamIngestEntry>() == 128);
    assert!(std::mem::size_of::<SamSlotHint>() == 128);
    assert!(std::mem::size_of::<SamRecallDesc>() == 303_232);
    assert!(std::mem::offset_of!(XFlareMailbox, sam_ctrl) == 6_521_472);
    assert!(std::mem::size_of::<BatchPrefillDesc>() == 128);
    assert!(std::mem::offset_of!(XFlareMailbox, batch_prefill) == 6_824_704);
    assert!(std::mem::size_of::<XFlareMailbox>() == 6_824_832);
    assert!(std::mem::size_of::<XFlareMailbox>() <= MAILBOX_ALLOC_BYTES);
};
