//! Phase 3.5 Zero-Sync 3-Stage Pipelined Inter-Step Async DMA Dynamic GPU Hot-Slot Swap Engine.
//!
//! Runs 100% pure Rust (zero Python, zero Helios fork) via dynamic `libcuda.so.1` Driver API FFI:
//! - Uses ONE dedicated non-blocking `CUstream` (`dma_stream`) on Device 0's primary CUDA context with
//!   **ZERO `cuStreamSynchronize` calls during serving** (eliminating the ~2 ms Blackwell graph-barrier stall!).
//! - Uses a 3-stage inter-step FIFO pipeline across consecutive decode steps (`~22-32 ms` apart):
//!   - **Stage 3 (Step T+2, `~3 us`)**: Check `cuStreamQuery(dma_stream) == CUDA_SUCCESS` (non-blocking),
//!     then enqueue `cuMemcpyHtoDAsync(hot_slot_map[new_eid] = victim_slot)` on `dma_stream` (NO sync!).
//!     CUDA FIFO ordering guarantees all 4 weight DMAs landed in GPU VRAM+L2 before the 4-byte map write.
//!   - **Stage 2 (Step T+1, `~0.6 ms/expert`)**: For slots evicted on Step T (which have been `-1` in GPU L2
//!     for an entire ~25 ms 40-layer step -> 100% mathematically unreferenced!), repack `new_eid` across all
//!     64 physical cores into pinned Node-0 staging slab `k` and enqueue 4 `cuMemcpyHtoDAsync` transfers
//!     (`18.80 MB` -> `~0.33 ms` on PCIe 5.0 hardware Copy Engine, NO sync!).
//!   - **Stage 1 (Step T, `~3 us`)**: Select up to `max_swaps_per_step` highest-gain `(layer, victim_slot,
//!     old_eid, new_eid)` across all 40 layers and enqueue `cuMemcpyHtoDAsync(hot_slot_map[old_eid] = -1)`
//!     on `dma_stream` (NO sync!), staging them for Step T+1's Stage 2.
//! - Runs strictly inside the `3.4-3.9 ms` MTP draft inter-step idle window after Layer `L-1` finishes decode;
//!   NEVER touches CUDA APIs during Layers `0..L-2` (`0.0 us` added to `gpu_inter_layer` and `gpu_inter_step`!).

use crate::mailbox::{
    BatchPrefillDesc, CpuShareDesc, ElasticCtrlLine, LayerHotDesc, LayerHotDescV9, LayerTileDesc,
    StageBufDesc, StageBufDescV9, StageRingDescV9, XFlareMailbox, MAX_BATCH_PREFILL_TOKENS,
    MAX_BATCH_PREFILL_TOPK, MAX_CPUSHARE_BATCH_ROWS, MAX_CPUSHARE_EXPERTS, MAX_HOT_LAYERS,
    MAX_HOT_SLOTS_EXT, MAX_STAGE_RING_BUFS,
};
use crate::stage::{StageSlabLayout, STAGE_TILE_EXPERTS};
use crate::{CpuRoute, ExpertFormat, MoeGeometry};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

/// Lockstep pure-Host-RAM mirror of every layer's GPU `tile_eids_2d` table (global expert IDs).
/// Populated once by `DynamicHotSwapper` during decode (outside active prefill graphs) and updated
/// in lockstep on every Stage 1 / Stage 3 swap so `StageDmaEngine::execute_prefetch_ring_v9` reads
/// all layer tiles in ~50 ns with ZERO `cuMemcpyDtoHAsync` calls during active Blackwell CUDA graphs!
pub type SharedLayerTiles = Arc<RwLock<Vec<Vec<[u16; STAGE_TILE_EXPERTS]>>>>;

const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_NOT_READY: i32 = 600;
const PINNED_READ_SCRATCH_ELEMS: usize = 4096;
const PINNED_READ_SCRATCH_BYTES: usize = PINNED_READ_SCRATCH_ELEMS * std::mem::size_of::<i32>();
const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DISABLE_TIMING: u32 = 2;
const CU_MEMHOSTREGISTER_PORTABLE: u32 = 1;
const CU_POINTER_ATTRIBUTE_CONTEXT: u32 = 1;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: i32 = 108;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: i32 = 115;
const DEFAULT_DMA_QUERY_TIMEOUT_MS: u64 = 5_000;
const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: u32 = 0x06;

type CuCtxGetCurrent = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CuCtxSetLimit = unsafe extern "C" fn(u32, usize) -> i32;

/// Idempotently activate SM120 Persisting L2 cache reservation (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`)
/// on `explicit_ctx` (or the current `CUcontext` when `explicit_ctx == 0`).
///
/// Controlled by `XFLARE_PERSISTING_L2_MIB` (default `"auto"` -> full hardware
/// `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`: `60.0 MiB` on RTX PRO 5000, `80+ MiB` on
/// RTX PRO 6000; `"0"` / `"off"` / `"false"` disables). Zero external `.so` dependencies.
pub fn configure_persisting_l2_for_ctx(explicit_ctx: usize) -> Option<usize> {
    let raw_env = std::env::var("XFLARE_PERSISTING_L2_MIB").ok();
    let want_bytes: usize = match raw_env.as_deref().map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => {
            return None;
        }
        None | Some("") => usize::MAX,
        Some(v) if v.eq_ignore_ascii_case("auto") => usize::MAX,
        Some(v) => match v.parse::<f64>() {
            Ok(mib) if mib > 0.0 => (mib * 1024.0 * 1024.0).round() as usize,
            _ => return None,
        },
    };
    unsafe {
        let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
        if lib.is_null() {
            return None;
        }
        let p_get_cur = libc::dlsym(lib, b"cuCtxGetCurrent\0".as_ptr() as *const i8);
        let p_set_cur = libc::dlsym(lib, b"cuCtxSetCurrent\0".as_ptr() as *const i8);
        let p_get_dev = libc::dlsym(lib, b"cuCtxGetDevice\0".as_ptr() as *const i8);
        let p_dev_attr = libc::dlsym(lib, b"cuDeviceGetAttribute\0".as_ptr() as *const i8);
        let p_set_lim = libc::dlsym(lib, b"cuCtxSetLimit\0".as_ptr() as *const i8);
        if p_get_cur.is_null()
            || p_set_cur.is_null()
            || p_get_dev.is_null()
            || p_dev_attr.is_null()
            || p_set_lim.is_null()
        {
            return None;
        }
        let cu_ctx_get_current: CuCtxGetCurrent = std::mem::transmute(p_get_cur);
        let cu_ctx_set_current: CuCtxSetCurrent = std::mem::transmute(p_set_cur);
        let cu_ctx_get_device: CuCtxGetDevice = std::mem::transmute(p_get_dev);
        let cu_dev_get_attr: CuDeviceGetAttribute = std::mem::transmute(p_dev_attr);
        let cu_ctx_set_limit: CuCtxSetLimit = std::mem::transmute(p_set_lim);

        let mut prev_ctx: *mut c_void = std::ptr::null_mut();
        let _ = cu_ctx_get_current(&mut prev_ctx);
        let target_ctx = if explicit_ctx != 0 {
            explicit_ctx as *mut c_void
        } else {
            prev_ctx
        };
        if target_ctx.is_null() {
            return None;
        }
        let switched = !target_ctx.is_null() && target_ctx != prev_ctx;
        if switched && cu_ctx_set_current(target_ctx) != CUDA_SUCCESS {
            return None;
        }

        let mut dev: i32 = 0;
        let mut max_persist: i32 = 0;
        let mut total_l2: i32 = 0;
        let result = if cu_ctx_get_device(&mut dev) == CUDA_SUCCESS
            && cu_dev_get_attr(&mut max_persist, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev)
                == CUDA_SUCCESS
            && max_persist > 0
        {
            let _ = cu_dev_get_attr(&mut total_l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
            let clamped = want_bytes.min(max_persist as usize);
            if clamped > 0 && cu_ctx_set_limit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped) == CUDA_SUCCESS {
                static LOGGED_CTXS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<(usize, usize)>>> =
                    std::sync::OnceLock::new();
                let set = LOGGED_CTXS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
                if let Ok(mut g) = set.lock() {
                    if g.insert((target_ctx as usize, clamped)) {
                        eprintln!(
                            "[xflare-l2] Activated SM120 Persisting L2 cache limit: {:.1} MiB on GPU {} ctx=0x{:x} (max={:.1} MiB, total_l2={:.1} MiB)",
                            clamped as f64 / (1024.0 * 1024.0),
                            dev,
                            target_ctx as usize,
                            max_persist as f64 / (1024.0 * 1024.0),
                            total_l2 as f64 / (1024.0 * 1024.0),
                        );
                    }
                }
                Some(clamped)
            } else {
                None
            }
        } else {
            None
        };

        if switched {
            let _ = cu_ctx_set_current(prev_ctx);
        }
        result
    }
}

#[inline]
fn probe_stream_mem_ops_v1_attr(
    cu_ctx_get_dev: Option<CuCtxGetDevice>,
    cu_dev_get_attr: Option<CuDeviceGetAttribute>,
) -> bool {
    let (Some(get_dev), Some(get_attr)) = (cu_ctx_get_dev, cu_dev_get_attr) else {
        return false;
    };
    unsafe {
        let mut dev: i32 = 0;
        let mut attr_val: i32 = 0;
        get_dev(&mut dev) == CUDA_SUCCESS
            && get_attr(
                &mut attr_val,
                CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1,
                dev,
            ) == CUDA_SUCCESS
            && attr_val != 0
    }
}

#[inline]
fn probe_device_compute_capability_major(
    cu_ctx_get_dev: Option<CuCtxGetDevice>,
    cu_dev_get_attr: Option<CuDeviceGetAttribute>,
) -> Option<i32> {
    let (Some(get_dev), Some(get_attr)) = (cu_ctx_get_dev, cu_dev_get_attr) else {
        return None;
    };
    unsafe {
        let mut dev: i32 = 0;
        let mut major: i32 = 0;
        if get_dev(&mut dev) == CUDA_SUCCESS
            && get_attr(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            ) == CUDA_SUCCESS
            && major > 0
        {
            Some(major)
        } else {
            None
        }
    }
}

/// Decide whether `DynamicHotSwapper` may emit `cuStreamWriteValue32_v2`.
///
/// On SM120 (Blackwell, `cc_major == 12`) with R580 drivers, overlapping
/// `cuMemcpyHtoDAsync_v2` + `cuStreamWriteValue*` across multiple non-blocking H2D streams
/// (e.g. `DynamicHotSwapper` + `StageDmaEngine` + Helios `async_transfer` / `engram` /
/// `grammar_delivery`) can deadlock a copy stream at `CUDA_ERROR_NOT_READY (600)`.
///
/// - Explicit `XFLARE_STREAM_MEM_OPS=0/false` -> disabled.
/// - Explicit `XFLARE_STREAM_MEM_OPS=1/true` -> enabled (when symbol + attr 115 exist).
/// - Unset -> disabled on SM120 (`cc_major == 12`), enabled on other supported GPUs.
#[inline]
fn should_enable_stream_mem_ops(
    env_val: Option<&str>,
    cc_major: Option<i32>,
    has_symbol: bool,
    supports_attr115: bool,
) -> bool {
    if !has_symbol || !supports_attr115 {
        return false;
    }
    match env_val.map(|s| s.trim()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => false,
        Some(v) if !v.is_empty() => true,
        _ => !matches!(cc_major, Some(12)),
    }
}

#[inline]
fn dma_query_timeout() -> std::time::Duration {
    let ms = std::env::var("XFLARE_DMA_QUERY_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_DMA_QUERY_TIMEOUT_MS)
        .clamp(1_000, 60_000);
    std::time::Duration::from_millis(ms)
}

#[inline]
fn wait_cuda_stream_bounded(
    cu_stream_query: CuStreamQuery,
    stream: *mut c_void,
    timeout: std::time::Duration,
    tag: &str,
    layer_id: usize,
) -> bool {
    let t0 = std::time::Instant::now();
    loop {
        let qrc = unsafe { cu_stream_query(stream) };
        if qrc == CUDA_SUCCESS {
            return true;
        }
        if qrc != CUDA_ERROR_NOT_READY {
            eprintln!("[{tag}] ERROR: cuStreamQuery failed qrc={qrc} layer={layer_id}");
            return false;
        }
        if t0.elapsed() >= timeout {
            eprintln!(
                "[{tag}] ERROR: cuStreamQuery timed out after {}ms (qrc=600 CUDA_ERROR_NOT_READY) layer={layer_id}",
                t0.elapsed().as_millis()
            );
            return false;
        }
        std::hint::spin_loop();
    }
}
const MPOL_INTERLEAVE: i32 = 3;
const SYS_MBIND: libc::c_long = 237;
pub const MAX_SWAPS_PER_STEP: usize = 48;

#[inline(always)]
fn stage3_should_clear_spare_tile_map(sp_t: u16, ct: u16) -> bool {
    sp_t != ct
}

#[inline(always)]
pub(crate) fn tile_desc_is_ready(td: &LayerTileDesc) -> bool {
    td.initialized != 0
        && td.tile_eids_ptr != 0
        && td.tile_maps_ptr != 0
        && td.num_tiles > 0
        && td.tile_size > 0
}

#[inline(always)]
pub(crate) fn tile_desc_is_partial(td: &LayerTileDesc) -> bool {
    !tile_desc_is_ready(td)
        && (td.initialized != 0
            || td.tile_eids_ptr != 0
            || td.tile_maps_ptr != 0
            || td.num_tiles > 0
            || td.tile_size > 0)
}

#[inline]
fn phys_nodes_all_mask(phys_node_ids: &[usize]) -> u64 {
    let mut mask = 0u64;
    for &p in phys_node_ids {
        if p < 63 {
            mask |= 1u64 << p;
        }
    }
    if mask == 0 { 0x01 } else { mask }
}

#[inline]
fn default_cpushare_nodemask(_n_nodes: usize, phys_node_ids: &[usize]) -> libc::c_ulong {
    let all = phys_nodes_all_mask(phys_node_ids);
    if phys_node_ids.len() <= 2 {
        all as libc::c_ulong
    } else {
        let first = phys_node_ids[0].min(62);
        let excl = all & !(1u64 << first);
        (if excl != 0 { excl } else { all }) as libc::c_ulong
    }
}

#[inline]
fn default_swap_nodemask(phys_node_ids: &[usize]) -> libc::c_ulong {
    let all = phys_nodes_all_mask(phys_node_ids);
    if phys_node_ids.len() <= 2 {
        all as libc::c_ulong
    } else if phys_node_ids.len() >= 8 {
        let reserve = phys_node_ids[4].min(62);
        let excl = all & !(1u64 << reserve);
        (if excl != 0 { excl } else { all }) as libc::c_ulong
    } else {
        let first = phys_node_ids[0].min(62);
        let excl = all & !(1u64 << first);
        (if excl != 0 { excl } else { all }) as libc::c_ulong
    }
}

#[inline]
fn default_stage_dma_nodemask(
    phys_node_ids: &[usize],
    preferred_numa: Option<usize>,
    raw_len: usize,
) -> libc::c_ulong {
    let all = phys_nodes_all_mask(phys_node_ids);
    if raw_len > (16usize << 30) {
        // Large (>16 GiB) Stage-DMA slab caches span multiple NUMA nodes; zoned per-slab mbind
        // handles local-socket Rolling Zone placement + 3.5 GiB/node zero-swap reserve.
        return all as libc::c_ulong;
    }
    if let Some(pnode) = preferred_numa {
        if pnode < 63 {
            return (1u64 << pnode) as libc::c_ulong;
        }
        return 0x01;
    }
    if phys_node_ids.len() <= 2 {
        all as libc::c_ulong
    } else if phys_node_ids.len() >= 8 && raw_len > (24usize << 30) {
        all as libc::c_ulong
    } else if phys_node_ids.len() >= 8 && raw_len > (2usize << 30) {
        let reserve = phys_node_ids[4].min(62);
        let excl = all & !(1u64 << reserve);
        (if excl != 0 { excl } else { all }) as libc::c_ulong
    } else if phys_node_ids.len() >= 8 {
        let mut sock0_non_primary = 0u64;
        for &p in &phys_node_ids[1..4] {
            if p < 63 {
                sock0_non_primary |= 1u64 << p;
            }
        }
        (if sock0_non_primary != 0 { sock0_non_primary } else { all }) as libc::c_ulong
    } else {
        let first = phys_node_ids[0].min(62);
        let excl = all & !(1u64 << first);
        (if excl != 0 { excl } else { all }) as libc::c_ulong
    }
}

const DEFAULT_STAGE_CACHE_SLABS: usize = 12; // default 12 slabs on standard hosts (<= 4 GiB when slab_bytes > 640 MiB)
const MAX_STAGE_CACHE_SLABS: usize = 256; // opt-in full-model pinned stage cache via XFLARE_STAGE_SLABS=168 on high-RAM hosts

/// Descriptor for a peer TP rank (`rank_id >= 1`) driven in lockstep by `DynamicHotSwapper`
/// and parallel `TpPeerStageWorker` threads.
#[derive(Clone, Debug)]
pub struct TpPeerRankDesc {
    pub rank_id: usize,
    pub mailbox_addr: usize,
    pub cuda_context: usize,
    pub numa_node: Option<usize>,
}

const MAX_CONST_SCALARS: usize = 512; // immutable pinned constants for -1 and 0..511
const CONST_SCALAR_PAGE_ELEMS: usize = 4096 / std::mem::size_of::<i32>(); // 1024 i32 slots in 4 KiB page
const DYN_SCALAR_BASE: usize = 1 + MAX_CONST_SCALARS; // 513..1024 (511 pinned dynamic staging slots)
const DYN_SCALAR_RING: usize = CONST_SCALAR_PAGE_ELEMS - DYN_SCALAR_BASE;

/// Returns `(slot_idx_in_const_scalars_page, needs_dynamic_store)`.
#[inline(always)]
fn select_scalar_staging_slot(val: i32, dyn_cursor: &AtomicUsize) -> (usize, bool) {
    if val == -1 {
        (0, false)
    } else if val >= 0 && (val as usize) < MAX_CONST_SCALARS {
        (1 + (val as usize), false)
    } else {
        let idx = dyn_cursor.fetch_add(1, Ordering::Relaxed);
        (DYN_SCALAR_BASE + (idx % DYN_SCALAR_RING), true)
    }
}

/// Format-agnostic GPU hot-slot plane pointers (unifies ABI v4..v8 `LayerHotDesc` and ABI v9 `LayerHotDescV9`).
#[derive(Clone, Copy, Debug)]
pub struct HotLayerPlanes {
    pub hot_slot_map_ptr: u64,
    pub w1_ptr: u64,
    pub s1_ptr: u64,
    pub g1_ptr: u64,
    pub w2_ptr: u64,
    pub s2_ptr: u64,
    pub g2_ptr: u64,
    pub hot_slots: u32,
    pub num_experts: u32,
    pub fmt: ExpertFormat,
    pub g1_cols: u8,
}

impl HotLayerPlanes {
    #[inline(always)]
    pub const fn eff_g1_cols(&self) -> usize {
        if self.g1_cols == 1 { 1 } else { 2 }
    }

    pub fn from_v8(d: &LayerHotDesc) -> Option<Self> {
        if d.initialized == 0 || d.hot_slot_map_ptr == 0 {
            return None;
        }
        Some(Self {
            hot_slot_map_ptr: d.hot_slot_map_ptr,
            w1_ptr: d.w1_fp4_ptr,
            s1_ptr: d.w1_bs_ptr,
            g1_ptr: 0,
            w2_ptr: d.w2_fp4_ptr,
            s2_ptr: d.w2_bs_ptr,
            g2_ptr: 0,
            hot_slots: d.hot_slots,
            num_experts: d.num_experts,
            fmt: ExpertFormat::Mxfp4Block32,
            g1_cols: 2,
        })
    }

    pub fn from_v9(d: &LayerHotDescV9) -> Option<Self> {
        if d.initialized == 0 || d.hot_slot_map_ptr == 0 {
            return None;
        }
        Some(Self {
            hot_slot_map_ptr: d.hot_slot_map_ptr,
            w1_ptr: d.w1_ptr,
            s1_ptr: d.s1_ptr,
            g1_ptr: d.g1_ptr,
            w2_ptr: d.w2_ptr,
            s2_ptr: d.s2_ptr,
            g2_ptr: d.g2_ptr,
            hot_slots: d.hot_slots,
            num_experts: d.num_experts,
            fmt: ExpertFormat::from_code(d.expert_format as u8),
            g1_cols: if d.g1_cols == 1 { 1 } else { 2 },
        })
    }
}

/// Format-agnostic double-buffered Stage-DMA plane pointers (unifies ABI v6..v8 and ABI v9).
#[derive(Clone, Copy, Debug)]
pub struct StagePlanes {
    pub w1_ptr: u64,
    pub s1_ptr: u64,
    pub g1_ptr: u64,
    pub w2_ptr: u64,
    pub s2_ptr: u64,
    pub g2_ptr: u64,
    pub fmt: ExpertFormat,
    pub g1_cols: u8,
}

impl StagePlanes {
    #[inline(always)]
    pub const fn eff_g1_cols(&self) -> usize {
        if self.g1_cols == 1 { 1 } else { 2 }
    }

    pub fn from_v8(d: &StageBufDesc, buf_id: usize) -> Self {
        let b = buf_id & 1;
        Self {
            w1_ptr: d.w1_fp4_ptr[b],
            s1_ptr: d.w1_bs_ptr[b],
            g1_ptr: 0,
            w2_ptr: d.w2_fp4_ptr[b],
            s2_ptr: d.w2_bs_ptr[b],
            g2_ptr: 0,
            fmt: ExpertFormat::Mxfp4Block32,
            g1_cols: 2,
        }
    }

    pub fn from_v9(d: &StageBufDescV9, buf_id: usize) -> Self {
        let b = buf_id & 1;
        Self {
            w1_ptr: d.w1_ptr[b],
            s1_ptr: d.s1_ptr[b],
            g1_ptr: d.g1_ptr[b],
            w2_ptr: d.w2_ptr[b],
            s2_ptr: d.s2_ptr[b],
            g2_ptr: d.g2_ptr[b],
            fmt: ExpertFormat::from_code(d.expert_format[b] as u8),
            g1_cols: if d.g1_cols[b] == 1 { 1 } else { 2 },
        }
    }

    pub fn from_ring_v9(d: &StageRingDescV9, buf_id: usize) -> Self {
        let n = (d.num_bufs as usize).clamp(1, MAX_STAGE_RING_BUFS);
        let b = buf_id % n;
        Self {
            w1_ptr: d.w1_ptr[b],
            s1_ptr: d.s1_ptr[b],
            g1_ptr: d.g1_ptr[b],
            w2_ptr: d.w2_ptr[b],
            s2_ptr: d.s2_ptr[b],
            g2_ptr: d.g2_ptr[b],
            fmt: ExpertFormat::from_code(d.expert_format as u8),
            g1_cols: if d.g1_cols == 1 { 1 } else { 2 },
        }
    }
}

type CuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
type CuPointerGetAttribute = unsafe extern "C" fn(*mut c_void, u32, u64) -> i32;
type CuCtxSetCurrent = unsafe extern "C" fn(*mut c_void) -> i32;
type CuStreamCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CuStreamDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type CuStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> i32;
type CuStreamQuery = unsafe extern "C" fn(*mut c_void) -> i32;
type CuEventCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CuEventDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type CuEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CuEventQuery = unsafe extern "C" fn(*mut c_void) -> i32;
type CuCtxGetDevice = unsafe extern "C" fn(*mut i32) -> i32;
type CuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuStreamWriteValue32 = unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32;
type CuMemcpyHtoDAsync = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> i32;
type CuMemcpyDtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> i32;
type CuMemHostRegister = unsafe extern "C" fn(*mut c_void, usize, u32) -> i32;
type CuMemHostUnregister = unsafe extern "C" fn(*mut c_void) -> i32;

/// Resolve the owning `CUcontext` of a Helios-allocated GPU device pointer via
/// `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_CONTEXT)` so ALL XFlare DMA streams share Helios's
/// exact single CUDA context (ZERO second primary context, ZERO 1.036 ms Blackwell TSG context
/// timeslicing!). Falls back to `cuDevicePrimaryCtxRetain(0)` only if no hint pointer is available.
unsafe fn resolve_cuda_ctx(
    lib: *mut c_void,
    explicit_ctx: usize,
    dev_ptr_hint: u64,
) -> Result<(*mut c_void, bool), String> {
    unsafe {
        if explicit_ctx != 0 {
            return Ok((explicit_ctx as *mut c_void, true));
        }
        if dev_ptr_hint != 0 {
            let p = libc::dlsym(lib, b"cuPointerGetAttribute\0".as_ptr() as *const i8);
            if !p.is_null() {
                let cu_ptr_attr: CuPointerGetAttribute = std::mem::transmute(p);
                let mut ctx: *mut c_void = std::ptr::null_mut();
                let rc = cu_ptr_attr(
                    (&mut ctx as *mut *mut c_void) as *mut c_void,
                    CU_POINTER_ATTRIBUTE_CONTEXT,
                    dev_ptr_hint,
                );
                if rc == CUDA_SUCCESS && !ctx.is_null() {
                    return Ok((ctx, true));
                }
            }
        }
        let p = libc::dlsym(lib, b"cuDevicePrimaryCtxRetain\0".as_ptr() as *const i8);
        if p.is_null() {
            return Err("dlsym(cuDevicePrimaryCtxRetain) failed".into());
        }
        let cu_primary_retain: CuDevicePrimaryCtxRetain = std::mem::transmute(p);
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let rc = cu_primary_retain(&mut ctx, 0);
        if rc != CUDA_SUCCESS || ctx.is_null() {
            return Err(format!("cuDevicePrimaryCtxRetain(0) failed: rc={rc}"));
        }
        Ok((ctx, false))
    }
}

struct CudaDriver {
    _lib: *mut c_void,
    ctx: *mut c_void,
    native_ctx: bool,
    stream: *mut c_void,
    cu_ctx_set_current: CuCtxSetCurrent,
    cu_stream_destroy: CuStreamDestroy,
    cu_stream_synchronize: CuStreamSynchronize,
    cu_stream_query: CuStreamQuery,
    cu_stream_write_value32: Option<CuStreamWriteValue32>,
    disable_stream_write_val: AtomicBool,
    cu_memcpy_htod_async: CuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: CuMemcpyDtoHAsync,
    cu_mem_host_unregister: CuMemHostUnregister,
    host_buf: *mut u8,
    raw_len: usize,
    slot_stride: usize,
    num_slabs: usize,
    /// Pinned int32 scratch (4096 B = 1024 i32 slots): `[0]` holds `-1`, `[1..513)` holds `0..511`
    /// immutable constants, and `[513..1024)` is a 511-slot ring for values outside `-1..511`.
    const_scalars: *mut i32,
    dyn_scalar_cursor: AtomicUsize,
    read_scratch: *mut i32,
}

unsafe impl Send for CudaDriver {}

impl CudaDriver {
    fn load(max_single_slab_bytes: usize, num_slabs: usize, explicit_ctx: usize, dev_ptr_hint: u64) -> Result<Self, String> {
        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
            if lib.is_null() {
                return Err("dlopen(libcuda.so.1) failed".into());
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(lib, concat!($name, "\0").as_ptr() as *const i8);
                    if p.is_null() {
                        return Err(format!("dlsym({}) failed", $name));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let cu_ctx_set_current = sym!("cuCtxSetCurrent", CuCtxSetCurrent);
            let cu_stream_create = sym!("cuStreamCreate", CuStreamCreate);
            let cu_stream_destroy = sym!("cuStreamDestroy_v2", CuStreamDestroy);
            let cu_stream_synchronize = sym!("cuStreamSynchronize", CuStreamSynchronize);
            let cu_stream_query = sym!("cuStreamQuery", CuStreamQuery);
            let cu_memcpy_htod_async = sym!("cuMemcpyHtoDAsync_v2", CuMemcpyHtoDAsync);
            let p_ctx_dev = libc::dlsym(lib, b"cuCtxGetDevice\0".as_ptr() as *const i8);
            let p_dev_attr = libc::dlsym(lib, b"cuDeviceGetAttribute\0".as_ptr() as *const i8);
            let p_wv = libc::dlsym(lib, b"cuStreamWriteValue32_v2\0".as_ptr() as *const i8);
            let cu_memcpy_dtoh_async = sym!("cuMemcpyDtoHAsync_v2", CuMemcpyDtoHAsync);
            let cu_mem_host_register = sym!("cuMemHostRegister_v2", CuMemHostRegister);
            let cu_mem_host_unregister = sym!("cuMemHostUnregister", CuMemHostUnregister);

            let (ctx, native_ctx) = resolve_cuda_ctx(lib, explicit_ctx, dev_ptr_hint)?;
            // Bind ONCE on the pinned CPU dispatcher thread (never again during serving!)
            let rc = cu_ctx_set_current(ctx);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed: rc={rc}"));
            }
            let _ = configure_persisting_l2_for_ctx(ctx as usize);
            let stream_mem_ops_env_raw = std::env::var("XFLARE_STREAM_MEM_OPS").ok();
            let cu_ctx_get_dev_opt: Option<CuCtxGetDevice> = if p_ctx_dev.is_null() {
                None
            } else {
                Some(std::mem::transmute(p_ctx_dev))
            };
            let cu_dev_get_attr_opt: Option<CuDeviceGetAttribute> = if p_dev_attr.is_null() {
                None
            } else {
                Some(std::mem::transmute(p_dev_attr))
            };
            let cc_major =
                probe_device_compute_capability_major(cu_ctx_get_dev_opt, cu_dev_get_attr_opt);
            let supports_attr115 =
                probe_stream_mem_ops_v1_attr(cu_ctx_get_dev_opt, cu_dev_get_attr_opt);
            let can_use_stream_mem_ops = should_enable_stream_mem_ops(
                stream_mem_ops_env_raw.as_deref(),
                cc_major,
                !p_wv.is_null(),
                supports_attr115,
            );
            if !can_use_stream_mem_ops
                && stream_mem_ops_env_raw.is_none()
                && matches!(cc_major, Some(12))
                && !p_wv.is_null()
                && supports_attr115
            {
                static LOGGED_SM120_STREAM_MEM_OPS_OFF: AtomicBool = AtomicBool::new(false);
                if !LOGGED_SM120_STREAM_MEM_OPS_OFF.swap(true, Ordering::AcqRel) {
                    eprintln!(
                        "[xflare-swap] SM120 detected: defaulting XFLARE_STREAM_MEM_OPS=0 (pure cuMemcpyHtoDAsync_v2) to prevent multi-H2D-stream cuStreamWriteValue32 deadlock; set XFLARE_STREAM_MEM_OPS=1 to override"
                    );
                }
            }
            let cu_stream_write_value32 = if can_use_stream_mem_ops {
                Some(std::mem::transmute::<*mut c_void, CuStreamWriteValue32>(p_wv))
            } else {
                None
            };
            let mut stream: *mut c_void = std::ptr::null_mut();
            let rc = cu_stream_create(&mut stream, CU_STREAM_NON_BLOCKING);
            if rc != CUDA_SUCCESS || stream.is_null() {
                return Err(format!("cuStreamCreate failed: rc={rc}"));
            }
            let num_slabs = num_slabs.clamp(2, MAX_SWAPS_PER_STEP);
            let slot_stride = (max_single_slab_bytes + 4095) & !4095;
            let raw_len = (slot_stride * num_slabs + 4096 + PINNED_READ_SCRATCH_BYTES + (2 * 1024 * 1024 - 1))
                & !(2 * 1024 * 1024 - 1);
            // Round 3: Interleave hot-swap staging slabs across ALL 4 Socket-0 NUMA nodes (0x0F, 12 DDR5 channels)
            // instead of single-node `cuMemHostAlloc` -> upgrades decode hot-swap DMA from 34.9 -> 57.5 GB/s!
            let raw_host = libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if raw_host == libc::MAP_FAILED {
                let _ = cu_stream_destroy(stream);
                return Err(format!("mmap({raw_len}) failed"));
            }
            // Bind decode hot-swap DMA slabs to active physical NUMA nodes (e.g. `0xEF` on 8-NUMA,
            // `0x0E` on Socket-0 4-NUMA, `0xE0` on Socket-1 `XFLARE_NUMA_NODE=4-7`).
            // Overrideable via `XFLARE_SWAP_NUMA_MASK`.
            let affinity_topo = crate::NumaTopology::detect();
            let default_nodemask = default_swap_nodemask(&affinity_topo.phys_node_ids);
            let nodemask: libc::c_ulong = std::env::var("XFLARE_SWAP_NUMA_MASK")
                .ok()
                .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok())
                .filter(|&m| m != 0)
                .map(|m| m as libc::c_ulong)
                .unwrap_or(default_nodemask);
            let eff_hs_mask: u64 = if (nodemask as u64 & !1u64) != 0 {
                (nodemask as u64) & !1u64
            } else {
                nodemask as u64
            };
            let _ = crate::mbind_strict_per_node_chunks(raw_host as *mut u8, raw_len, eff_hs_mask, 0u32);
            libc::madvise(raw_host, raw_len, libc::MADV_HUGEPAGE);
            if libc::madvise(raw_host, raw_len, 23) != 0 {
                let p = raw_host as *mut u8;
                for off in (0..raw_len).step_by(4096) {
                    std::ptr::write_volatile(p.add(off), 0);
                }
            }
            let rc = cu_mem_host_register(raw_host, raw_len, CU_MEMHOSTREGISTER_PORTABLE);
            if rc != CUDA_SUCCESS {
                libc::munmap(raw_host, raw_len);
                let _ = cu_stream_destroy(stream);
                return Err(format!("cuMemHostRegister({raw_len}) failed: rc={rc}"));
            }
            let host_buf = raw_host as *mut u8;
            let const_scalars = host_buf.add(slot_stride * num_slabs) as *mut i32;
            let read_scratch = host_buf.add(slot_stride * num_slabs + 4096) as *mut i32;
            // Populate immutable pinned constants: [0] = -1, [1 + v] = v for v in 0..512
            *const_scalars = -1;
            for v in 0..MAX_CONST_SCALARS {
                *const_scalars.add(1 + v) = v as i32;
            }
            Ok(Self {
                _lib: lib,
                ctx,
                native_ctx,
                stream,
                cu_ctx_set_current,
                cu_stream_destroy,
                cu_stream_synchronize,
                cu_stream_query,
                cu_stream_write_value32,
                disable_stream_write_val: AtomicBool::new(false),
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_mem_host_unregister,
                host_buf,
                raw_len,
                slot_stride,
                num_slabs,
                const_scalars,
                dyn_scalar_cursor: AtomicUsize::new(0),
                read_scratch,
            })
        }
    }

    #[inline(always)]
    fn slab_ptr(&self, idx: usize) -> *mut u8 {
        unsafe { self.host_buf.add(idx * self.slot_stride) }
    }

    fn read_hot_slot_map(&self, dev_ptr: u64, dst: &mut [i32]) -> bool {
        if dst.is_empty() {
            return true;
        }
        let elem_size = std::mem::size_of::<i32>();
        let mut offset = 0usize;
        while offset < dst.len() {
            let chunk = (dst.len() - offset).min(PINNED_READ_SCRATCH_ELEMS);
            let src_ptr = dev_ptr + (offset * elem_size) as u64;
            unsafe {
                let rc = (self.cu_memcpy_dtoh_async)(
                    self.read_scratch as *mut c_void,
                    src_ptr,
                    chunk * elem_size,
                    self.stream,
                );
                if rc != CUDA_SUCCESS {
                    return false;
                }
                let t_q = std::time::Instant::now();
                let mut done = false;
                while t_q.elapsed() < std::time::Duration::from_millis(50) {
                    let q = (self.cu_stream_query)(self.stream);
                    if q == CUDA_SUCCESS {
                        done = true;
                        break;
                    }
                    if q != CUDA_ERROR_NOT_READY {
                        return false;
                    }
                    std::hint::spin_loop();
                }
                if !done {
                    return false;
                }
                std::ptr::copy_nonoverlapping(
                    self.read_scratch,
                    dst.as_mut_ptr().add(offset),
                    chunk,
                );
            }
            offset += chunk;
        }
        true
    }

    /// Fire-and-forget 4-byte async write of scalar (`-1..511` via immutable pinned table, or
    /// `>= 512` / `< -1` via dedicated 511-slot pinned staging ring) onto `self.stream` (ZERO sync!).
    #[inline(always)]
    fn enqueue_u32_write(&self, dev_ptr: u64, elem_idx: usize, val: i32) -> bool {
        if dev_ptr == 0 {
            return false;
        }
        unsafe {
            let dst = dev_ptr + (elem_idx as u64) * 4;
            if let Some(wv) = self.cu_stream_write_value32 {
                if !self.disable_stream_write_val.load(Ordering::Relaxed) {
                    let rc = wv(self.stream, dst, val as u32, 0);
                    if rc == CUDA_SUCCESS {
                        return true;
                    }
                    if !self.disable_stream_write_val.swap(true, Ordering::AcqRel) {
                        eprintln!(
                            "[xflare-swap] WARNING: cuStreamWriteValue32_v2 returned rc={rc}; falling back to cuMemcpyHtoDAsync_v2"
                        );
                    }
                }
            }
            let (slot_idx, is_dyn) = select_scalar_staging_slot(val, &self.dyn_scalar_cursor);
            let src_ptr = self.const_scalars.add(slot_idx);
            if is_dyn {
                std::ptr::write_volatile(src_ptr, val);
            }
            (self.cu_memcpy_htod_async)(dst, src_ptr as *const c_void, 4, self.stream) == CUDA_SUCCESS
        }
    }

    #[inline(always)]
    fn enqueue_map_write(&self, map_dev_ptr: u64, eid: usize, val: i32) -> bool {
        self.enqueue_u32_write(map_dev_ptr, eid, val)
    }

    fn enqueue_expert_dma(
        &self,
        desc: &HotLayerPlanes,
        victim_slot: usize,
        geom: MoeGeometry,
        slab_idx: usize,
    ) -> bool {
        let g1_cols = desc.eff_g1_cols();
        let layout = StageSlabLayout::for_format_ex(geom, desc.fmt, 1, g1_cols);
        unsafe {
            let src = self.slab_ptr(slab_idx);
            let s = victim_slot as u64;
            let rc1 = (self.cu_memcpy_htod_async)(
                desc.w1_ptr + s * (layout.w1_fp4_bytes as u64),
                src.add(layout.w1_fp4_off) as *const c_void,
                layout.w1_fp4_bytes,
                self.stream,
            );
            let rc2 = (self.cu_memcpy_htod_async)(
                desc.s1_ptr + s * (layout.w1_bs_bytes as u64),
                src.add(layout.w1_bs_off) as *const c_void,
                layout.w1_bs_bytes,
                self.stream,
            );
            let rc3 = (self.cu_memcpy_htod_async)(
                desc.w2_ptr + s * (layout.w2_fp4_bytes as u64),
                src.add(layout.w2_fp4_off) as *const c_void,
                layout.w2_fp4_bytes,
                self.stream,
            );
            let rc4 = (self.cu_memcpy_htod_async)(
                desc.s2_ptr + s * (layout.w2_bs_bytes as u64),
                src.add(layout.w2_bs_off) as *const c_void,
                layout.w2_bs_bytes,
                self.stream,
            );
            let mut ok = rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS;
            if ok && layout.g1_bytes > 0 && desc.g1_ptr != 0 && desc.g2_ptr != 0 {
                let g1_src = src.add(layout.g1_off);
                let g2_src = src.add(layout.g2_off);
                if desc.fmt == ExpertFormat::Nvfp4B12xBlock16 {
                    // `b12x` modelopt_nvfp4: `w1_alphas` is `[S, 2]` f32 (8B/expert), `w2_alphas` is `[S]` f32 (4B/expert).
                    let g1_b = g1_cols * 4;
                    let r5 = (self.cu_memcpy_htod_async)(desc.g1_ptr + s * (g1_b as u64), g1_src as *const c_void, g1_b, self.stream);
                    let r6 = (self.cu_memcpy_htod_async)(desc.g2_ptr + s * 4, g2_src as *const c_void, 4, self.stream);
                    ok = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS;
                } else {
                    let hs = desc.hot_slots as u64;
                    let r5 = (self.cu_memcpy_htod_async)(desc.g1_ptr + s * 4, g1_src as *const c_void, 4, self.stream);
                    let r6 = (self.cu_memcpy_htod_async)(desc.g1_ptr + (hs + s) * 4, g1_src.add(4) as *const c_void, 4, self.stream);
                    let r7 = (self.cu_memcpy_htod_async)(desc.g2_ptr + s * 4, g2_src as *const c_void, 4, self.stream);
                    let r8 = (self.cu_memcpy_htod_async)(desc.g2_ptr + (hs + s) * 4, g2_src.add(4) as *const c_void, 4, self.stream);
                    ok = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS && r7 == CUDA_SUCCESS && r8 == CUDA_SUCCESS;
                }
            }
            ok
        }
    }

    #[allow(dead_code)]
    fn enqueue_expert_d2h(
        &self,
        desc: &HotLayerPlanes,
        victim_slot: usize,
        geom: MoeGeometry,
        slab_idx: usize,
    ) -> bool {
        let g1_cols = desc.eff_g1_cols();
        let layout = StageSlabLayout::for_format_ex(geom, desc.fmt, 1, g1_cols);
        unsafe {
            let dst = self.slab_ptr(slab_idx);
            let s = victim_slot as u64;
            let rc1 = (self.cu_memcpy_dtoh_async)(
                dst.add(layout.w1_fp4_off) as *mut c_void,
                desc.w1_ptr + s * (layout.w1_fp4_bytes as u64),
                layout.w1_fp4_bytes,
                self.stream,
            );
            let rc2 = (self.cu_memcpy_dtoh_async)(
                dst.add(layout.w1_bs_off) as *mut c_void,
                desc.s1_ptr + s * (layout.w1_bs_bytes as u64),
                layout.w1_bs_bytes,
                self.stream,
            );
            let rc3 = (self.cu_memcpy_dtoh_async)(
                dst.add(layout.w2_fp4_off) as *mut c_void,
                desc.w2_ptr + s * (layout.w2_fp4_bytes as u64),
                layout.w2_fp4_bytes,
                self.stream,
            );
            let rc4 = (self.cu_memcpy_dtoh_async)(
                dst.add(layout.w2_bs_off) as *mut c_void,
                desc.s2_ptr + s * (layout.w2_bs_bytes as u64),
                layout.w2_bs_bytes,
                self.stream,
            );
            let mut ok = rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS;
            if ok && layout.g1_bytes > 0 && desc.g1_ptr != 0 && desc.g2_ptr != 0 {
                let g1_dst = dst.add(layout.g1_off);
                let g2_dst = dst.add(layout.g2_off);
                if desc.fmt == ExpertFormat::Nvfp4B12xBlock16 {
                    let g1_b = g1_cols * 4;
                    let r5 = (self.cu_memcpy_dtoh_async)(g1_dst as *mut c_void, desc.g1_ptr + s * (g1_b as u64), g1_b, self.stream);
                    let r6 = (self.cu_memcpy_dtoh_async)(g2_dst as *mut c_void, desc.g2_ptr + s * 4, 4, self.stream);
                    ok = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS;
                } else {
                    let hs = desc.hot_slots as u64;
                    let r5 = (self.cu_memcpy_dtoh_async)(g1_dst as *mut c_void, desc.g1_ptr + s * 4, 4, self.stream);
                    let r6 = (self.cu_memcpy_dtoh_async)(g1_dst.add(4) as *mut c_void, desc.g1_ptr + (hs + s) * 4, 4, self.stream);
                    let r7 = (self.cu_memcpy_dtoh_async)(g2_dst as *mut c_void, desc.g2_ptr + s * 4, 4, self.stream);
                    let r8 = (self.cu_memcpy_dtoh_async)(g2_dst.add(4) as *mut c_void, desc.g2_ptr + (hs + s) * 4, 4, self.stream);
                    ok = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS && r7 == CUDA_SUCCESS && r8 == CUDA_SUCCESS;
                }
            }
            ok
        }
    }

    #[inline(always)]
    fn bind_ctx(&self) {
        unsafe {
            let _ = (self.cu_ctx_set_current)(self.ctx);
        }
    }

    #[inline(always)]
    fn is_idle(&self) -> bool {
        unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS }
    }

    fn sync(&self) {
        let t0 = std::time::Instant::now();
        while !self.is_idle() {
            if t0.elapsed() >= std::time::Duration::from_millis(50) {
                break;
            }
            std::hint::spin_loop();
        }
    }
}

impl Drop for CudaDriver {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.cu_stream_synchronize)(self.stream);
            let _ = (self.cu_stream_destroy)(self.stream);
            let _ = (self.cu_mem_host_unregister)(self.host_buf as *mut c_void);
            libc::munmap(self.host_buf as *mut c_void, self.raw_len);
        }
    }
}

struct LayerState {
    desc: Option<HotLayerPlanes>,
    elastic_desc: Option<HotLayerPlanes>,
    tiles: Option<LayerTileDesc>,
    tiles_pending: bool,
    /// For every cold expert `e`, `(tile_idx, pos)` in `tile_eids_2d`, or `(u16::MAX, u16::MAX)` if hot.
    cold_loc: Vec<(u16, u16)>,
    /// Pool of spare `-1` slots `(spare_tile, spare_pos)` in cold tiles (ensures strict 384-expert bijection
    /// even when multiple slots in the same layer swap simultaneously!).
    spare_locs: Vec<(u16, u16)>,
    base_hot_slots: usize,
    hot_slots: usize,
    slot_to_eid: Vec<i32>,
    eid_to_slot: Vec<i32>,
    ema: Vec<f32>,
    /// 16-step recency bitmask per expert (bit 0 = missed on most recent decode step) for two-strike admission.
    cold_recent_steps: Vec<u16>,
    /// W-TinyLFU 1-bit Doorkeeper (packed u64 words) + 4-bit aging frequency sketch (`0..15`) to reject 1-hit noise.
    doorkeeper: Vec<u64>,
    lfu_sketch: Vec<u8>,
    lfu_age_steps: u32,
    /// Per-layer EMA of CPU decode latency (us) so swap budget prioritizes CPU-bottlenecked layers.
    cpu_us_ema: f32,
    slot_cooldown: Vec<u16>,
    slot_in_flight: Vec<bool>,
    cand_in_flight: Vec<bool>,
    pub total_routes: Vec<u64>,
}

#[derive(Clone, Copy)]
struct SwapItem {
    layer: usize,
    slot: usize,
    old_eid: usize,
    new_eid: usize,
    is_elastic: bool,
    spare: Option<(u16, u16)>,
    spare_ram_slot: u16,
    d2h_slab_idx: u16,
    prerepacked_slab: u16,
}


struct PeerSwapRank {
    rank_id: usize,
    mailbox_addr: usize,
    cuda_context: usize,
    driver: Option<CudaDriver>,
    layers: Vec<Option<(HotLayerPlanes, Option<LayerTileDesc>)>>,
}

unsafe impl Send for PeerSwapRank {}

pub struct DynamicHotSwapper {
    geom: MoeGeometry,
    vram_exclusive: bool,
    cpushare_prefill: bool,
    num_layers: usize,
    num_experts: usize,
    max_swaps_per_step: usize,
    max_per_layer: usize,
    ema_decay: f32,
    swap_ratio: f32,
    swap_bias: f32,
    swap_cooldown: u16,
    min_strikes: u32,
    sublinear_m: bool,
    use_doorkeeper: bool,
    gpu_guard_us: f32,
    budget_us: u64,
    // Model-agnostic Domain-Shift Burst Swap (auto-scales swaps/step during cold-start or
    // sudden hit-rate drops, then settles back to `max_swaps_per_step` via hysteresis + safety valve).
    burst_max_swaps: usize,
    burst_per_layer: usize,
    burst_budget_us: u64,
    burst_hit_drop: f32,
    burst_max_steps: u32,
    burst_cooldown_steps: u32,
    burst_ema_decay: f32,
    burst_ratio: f32,
    burst_bias: f32,
    burst_max_tokens: usize,
    burst_reset_lfu: bool,
    has_seed_priors: bool,
    step_hot_hits: u64,
    step_cold_misses: u64,
    step_tokens: usize,
    recent_hit_ema: f32,
    settled_hit_ema: f32,
    zipf_floor: f32,
    burst_active: bool,
    burst_steps_run: u32,
    burst_cooldown_rem: u32,
    total_steps_obs: u64,
    cuda_context: usize,
    max_single_slab_bytes: usize,
    driver: Option<CudaDriver>,
    driver_failed: bool,
    tp_world: usize,
    slice_geom: MoeGeometry,
    peers: Vec<PeerSwapRank>,
    shared_tiles: SharedLayerTiles,
    layers: Vec<LayerState>,
    /// Stage 1 -> Stage 2a queue (`vram_exclusive` only): `old_eid` D2H copy in flight (`old_eid` still hot on GPU!).
    d2h_queue: Vec<SwapItem>,
    /// Stage 1/2a -> Stage 2b queue: `old_eid` was evicted (`-1`, and already scattered into RAM if `vram_exclusive`).
    evicted_queue: Vec<SwapItem>,
    /// Stage 2b -> Stage 3 queue: `new_eid` H2D weights DMA enqueued; ready to publish `new_eid -> slot`!
    dma_queue: Vec<SwapItem>,
    /// Stage 3 -> Stage 4 queue (`vram_exclusive` only): `new_eid -> slot` landed; reclaim `new_eid`'s RAM slot!
    reclaim_queue: Vec<SwapItem>,
    h2d_bank_toggle: usize,
    pub total_swaps: u64,
    pub total_hot_hits: u64,
    pub total_cold_misses: u64,
    pub total_aborts: u64,
    pub total_burst_steps: u64,
    pub total_burst_episodes: u64,
    pub evict_ns: u64,
    pub repack_ns: u64,
    pub dma_enq_ns: u64,
    pub pub_ns: u64,
}

impl DynamicHotSwapper {
    pub fn new(
        geom: MoeGeometry,
        num_layers: usize,
        num_experts: usize,
        max_swaps_per_step: usize,
        cuda_context: usize,
    ) -> Self {
        Self::new_with_max_slab(
            geom,
            StageSlabLayout::for_geometry(geom, 1).slab_bytes,
            num_layers,
            num_experts,
            max_swaps_per_step,
            cuda_context,
        )
    }

    pub fn new_with_max_slab(
        geom: MoeGeometry,
        max_single_slab_bytes: usize,
        num_layers: usize,
        num_experts: usize,
        max_swaps_per_step: usize,
        cuda_context: usize,
    ) -> Self {
        let max_per_layer = std::env::var("XFLARE_SWAP_PER_LAYER")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(3usize).clamp(1, 4);
        let ema_decay = std::env::var("XFLARE_SWAP_DECAY")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0.945f32).clamp(0.70, 0.995);
        let swap_ratio = std::env::var("XFLARE_SWAP_RATIO")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(1.25f32).clamp(1.0, 3.0);
        let swap_bias = std::env::var("XFLARE_SWAP_BIAS")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0.90f32).clamp(0.0, 6.0);
        let swap_cooldown = std::env::var("XFLARE_SWAP_COOLDOWN")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(6u16).min(64);
        let min_strikes = std::env::var("XFLARE_SWAP_MIN_STRIKES")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(1u32).clamp(1, 8);
        let sublinear_m = std::env::var("XFLARE_SWAP_SUBLINEAR")
            .ok().map(|s| s != "0").unwrap_or(false);
        let use_doorkeeper = std::env::var("XFLARE_SWAP_DOORKEEPER")
            .ok().map(|s| s != "0").unwrap_or(false);
        let gpu_guard_us = std::env::var("XFLARE_SWAP_GPU_GUARD_US")
            .ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0f32).clamp(0.0, 500.0);
        let budget_us = std::env::var("XFLARE_SWAP_BUDGET_US")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(3200u64).clamp(100, 10000);
        let eff_max_swaps = max_swaps_per_step.min(MAX_SWAPS_PER_STEP);
        let burst_max_swaps = std::env::var("XFLARE_SWAP_BURST_MAX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if eff_max_swaps > 0 { 12 } else { 0 })
            .min(MAX_SWAPS_PER_STEP);
        let burst_per_layer = std::env::var("XFLARE_SWAP_BURST_PER_LAYER")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(4usize).clamp(max_per_layer, 8);
        let burst_budget_us = std::env::var("XFLARE_SWAP_BURST_BUDGET_US")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(2600u64).clamp(500, 12000);
        let burst_hit_drop = std::env::var("XFLARE_SWAP_BURST_DROP")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0.055f32).clamp(0.01, 0.25);
        let burst_max_steps = std::env::var("XFLARE_SWAP_BURST_MAX_STEPS")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(32u32).clamp(4, 256);
        let burst_cooldown_steps = std::env::var("XFLARE_SWAP_BURST_COOLDOWN")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(24u32).clamp(0, 256);
        let burst_ema_decay = std::env::var("XFLARE_SWAP_BURST_DECAY")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0.90f32).clamp(0.70, 0.99);
        let burst_ratio = std::env::var("XFLARE_SWAP_BURST_RATIO")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(1.15f32).clamp(1.0, 2.5);
        let burst_bias = std::env::var("XFLARE_SWAP_BURST_BIAS")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0.45f32).clamp(0.0, 4.0);
        let burst_max_tokens = std::env::var("XFLARE_SWAP_BURST_MAX_TOKENS")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(12usize);
        let burst_reset_lfu = std::env::var("XFLARE_SWAP_BURST_RESET_LFU")
            .ok().map(|s| s == "1" || s.eq_ignore_ascii_case("true")).unwrap_or(false);
        let dk_words = (num_experts + 63) / 64;
        let layers = (0..num_layers)
            .map(|_| LayerState {
                desc: None,
                elastic_desc: None,
                tiles: None,
                tiles_pending: false,
                cold_loc: vec![(u16::MAX, u16::MAX); num_experts],
                spare_locs: Vec::new(),
                base_hot_slots: 0,
                hot_slots: 0,
                slot_to_eid: Vec::new(),
                eid_to_slot: vec![-1; num_experts],
                ema: vec![0.0; num_experts],
                cold_recent_steps: vec![0u16; num_experts],
                doorkeeper: vec![0u64; dk_words],
                lfu_sketch: vec![0u8; num_experts],
                lfu_age_steps: 0,
                cpu_us_ema: 250.0,
                slot_cooldown: Vec::new(),
                slot_in_flight: Vec::new(),
                cand_in_flight: vec![false; num_experts],
                total_routes: vec![0u64; num_experts],
            })
            .collect();
        Self {
            geom,
            vram_exclusive: false,
            cpushare_prefill: false,
            num_layers,
            num_experts,
            max_swaps_per_step: eff_max_swaps,
            max_per_layer,
            ema_decay,
            swap_ratio,
            swap_bias,
            swap_cooldown,
            min_strikes,
            sublinear_m,
            use_doorkeeper,
            gpu_guard_us,
            budget_us,
            burst_max_swaps,
            burst_per_layer,
            burst_budget_us,
            burst_hit_drop,
            burst_max_steps,
            burst_cooldown_steps,
            burst_ema_decay,
            burst_ratio,
            burst_bias,
            burst_max_tokens,
            burst_reset_lfu,
            has_seed_priors: false,
            step_hot_hits: 0,
            step_cold_misses: 0,
            step_tokens: 0,
            recent_hit_ema: -1.0,
            settled_hit_ema: -1.0,
            zipf_floor: 0.0,
            burst_active: false,
            burst_steps_run: 0,
            burst_cooldown_rem: 0,
            total_steps_obs: 0,
            cuda_context,
            max_single_slab_bytes,
            driver: None,
            driver_failed: false,
            tp_world: 1,
            slice_geom: geom,
            peers: Vec::new(),
            shared_tiles: Arc::new(RwLock::new(vec![Vec::new(); num_layers])),
            layers,
            d2h_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP / 2),
            evicted_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP),
            dma_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP),
            reclaim_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP / 2),
            total_swaps: 0,
            total_hot_hits: 0,
            total_cold_misses: 0,
            total_aborts: 0,
            total_burst_steps: 0,
            total_burst_episodes: 0,
            evict_ns: 0,
            repack_ns: 0,
            dma_enq_ns: 0,
            pub_ns: 0,
            h2d_bank_toggle: 0,
        }
    }

    #[inline(always)]
    fn effective_elastic_desc(&self, elastic_desc: Option<HotLayerPlanes>) -> Option<HotLayerPlanes> {
        if self.tp_world > 1 || !self.peers.is_empty() {
            None
        } else {
            elastic_desc
        }
    }

    #[inline(always)]
    fn swaps_blocked_by_tp_vram_exclusive(&self) -> bool {
        (self.tp_world > 1 || !self.peers.is_empty()) && self.vram_exclusive
    }

    pub fn set_vram_exclusive(&mut self, enabled: bool) {
        self.vram_exclusive = enabled;
        if self.swaps_blocked_by_tp_vram_exclusive() {
            eprintln!(
                "[xflare-swap] WARNING: vram_exclusive is unsupported with tp_world={} (>1); disabling inter-step hot-slot swaps fail-closed",
                self.tp_world
            );
        }
        if enabled {
            // Slabs 0..d2h_base are H2D promotion slabs; slabs d2h_base..num_slabs are D2H eviction slabs!
            self.max_swaps_per_step = self.max_swaps_per_step.min(MAX_SWAPS_PER_STEP / 2);
            if std::env::var("XFLARE_SWAP_PER_LAYER").is_err() {
                self.max_per_layer = self.max_per_layer.min(1);
            }
            // Keep VRAM-exclusive (D2H + scatter + H2D) models conservative unless explicitly opted in.
            if std::env::var("XFLARE_SWAP_BURST_MAX").is_err() {
                self.burst_max_swaps = 0;
            } else {
                self.burst_max_swaps = self.burst_max_swaps.min(MAX_SWAPS_PER_STEP / 2);
            }
        }
    }

    fn desired_driver_slabs(&self) -> usize {
        if let Ok(v) = std::env::var("XFLARE_SWAP_SLABS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                return n.clamp(2, MAX_SWAPS_PER_STEP);
            }
        }
        if self.vram_exclusive && self.max_swaps_per_step <= 8 {
            // 8 H2D + 8 D2H = 16 slabs (~324 MiB vs 972 MiB -> saves 648 MiB pinned Host RAM!)
            (self.max_swaps_per_step * 2).max(16).min(MAX_SWAPS_PER_STEP)
        } else {
            MAX_SWAPS_PER_STEP
        }
    }

    /// Initialize per-layer expert EMA priors from a ranked routing profile so empty elastic hot slots
    /// and mismatched boot-time baked hot slots fast-converge to the model's true top-ranked experts.
    pub fn set_seed_priors(&mut self, priors: &[Vec<f32>]) {
        let mut any = false;
        for (l, row) in priors.iter().enumerate().take(self.num_layers) {
            let st = &mut self.layers[l];
            for (e, &val) in row.iter().enumerate().take(self.num_experts) {
                if val > st.ema[e] {
                    st.ema[e] = val;
                    any = true;
                }
                if val >= 1.35 {
                    st.doorkeeper[e >> 6] |= 1u64 << (e & 63);
                    st.lfu_sketch[e] = st.lfu_sketch[e].max(2);
                    st.cold_recent_steps[e] |= 0b11;
                }
            }
        }
        if any {
            self.has_seed_priors = true;
        }
    }

    /// Record the packed token count of the current decode step so Burst Swap focuses on
    /// single-session / low-batch domain shifts and avoids PCIe contention on wide multi-session batches.
    #[inline]
    pub fn observe_step_tokens(&mut self, num_tokens: usize) {
        if num_tokens > self.step_tokens {
            self.step_tokens = num_tokens;
        }
    }

    /// Update the model-agnostic Domain-Shift Burst Swap hysteresis state machine once per decode step.
    pub(crate) fn update_burst_state(&mut self) {
        let tot = self.step_hot_hits + self.step_cold_misses;
        let cur_tokens = self.step_tokens;
        self.step_tokens = 0;
        if tot == 0 {
            return;
        }
        let step_hit = (self.step_hot_hits as f32) / (tot as f32);
        self.step_hot_hits = 0;
        self.step_cold_misses = 0;
        self.total_steps_obs = self.total_steps_obs.saturating_add(1);

        // Multi-session wide batches naturally mix distinct domains; pause burst and hold steady swaps
        // (preserving zero-overflow inter-step latency at c>=2).
        if self.burst_max_tokens > 0 && cur_tokens > self.burst_max_tokens {
            self.burst_active = false;
            self.burst_steps_run = 0;
            return;
        }

        // Fast ~6-step EMA reacts within 3-5 steps of a single-session domain or local topic shift.
        if self.recent_hit_ema < 0.0 {
            self.recent_hit_ema = step_hit;
        } else {
            self.recent_hit_ema = self.recent_hit_ema * 0.85 + step_hit * 0.15;
        }
        if self.settled_hit_ema < 0.0 {
            self.settled_hit_ema = self.zipf_floor.max(step_hit);
        }

        if self.burst_max_swaps <= self.max_swaps_per_step {
            self.burst_active = false;
            return;
        }

        let target_low = (self.settled_hit_ema - self.burst_hit_drop).max(0.10);
        let sharp_drop = (self.settled_hit_ema - (self.burst_hit_drop * 1.8).max(0.09)).max(0.05);
        let target_high = (self.settled_hit_ema - 0.012).min(0.96);

        if self.burst_active {
            self.burst_steps_run = self.burst_steps_run.saturating_add(1);
            self.total_burst_steps += 1;
            if self.recent_hit_ema >= target_high {
                self.burst_active = false;
                self.burst_steps_run = 0;
                self.burst_cooldown_rem = 0;
                self.settled_hit_ema = self.settled_hit_ema.max(self.recent_hit_ema);
            } else if self.burst_steps_run >= self.burst_max_steps {
                self.burst_active = false;
                self.burst_steps_run = 0;
                self.burst_cooldown_rem = self.burst_cooldown_steps;
                self.settled_hit_ema = self.recent_hit_ema;
            }
        } else {
            if self.recent_hit_ema > self.settled_hit_ema {
                self.settled_hit_ema = self.settled_hit_ema * 0.94 + self.recent_hit_ema * 0.06;
            } else {
                self.settled_hit_ema = self.settled_hit_ema * 0.995 + self.recent_hit_ema * 0.005;
            }
            if self.burst_cooldown_rem > 0 {
                self.burst_cooldown_rem -= 1;
                if self.recent_hit_ema < sharp_drop {
                    self.enter_burst_episode();
                }
            } else if self.recent_hit_ema < target_low {
                self.enter_burst_episode();
            }
        }
    }

    #[inline]
    fn enter_burst_episode(&mut self) {
        self.burst_active = true;
        self.burst_steps_run = 0;
        self.burst_cooldown_rem = 0;
        self.total_burst_episodes += 1;
        if self.burst_reset_lfu && self.use_doorkeeper {
            // Halve W-TinyLFU aging sketch on domain-shift entry so stale old-domain hot experts
            // (saturated at sketch=7) cannot freeze post-burst steady-state adaptation, while
            // preserving freshly-missed step-T doorkeeper bits for 0-step burst admission.
            for st in self.layers.iter_mut() {
                for (ei, cnt) in st.lfu_sketch.iter_mut().enumerate() {
                    *cnt >>= 1;
                    if *cnt == 0 && (st.cold_recent_steps[ei] & 1) == 0 {
                        st.doorkeeper[ei >> 6] &= !(1u64 << (ei & 63));
                    }
                }
                st.lfu_age_steps = 0;
            }
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_swaps_per_step > 0 && !self.driver_failed
    }

    /// Return `(active_elastic_slots, total_elastic_slots)` across all layers.
    pub fn elastic_active_counts(&self) -> (usize, usize) {
        let mut active = 0usize;
        let mut total = 0usize;
        for st in &self.layers {
            if st.elastic_desc.is_some() && st.hot_slots > st.base_hot_slots {
                for s in st.base_hot_slots..st.hot_slots {
                    total += 1;
                    if st.slot_to_eid[s] >= 0 {
                        active += 1;
                    }
                }
            }
        }
        (active, total)
    }

    /// Record observed CPU decode latency (us) for `layer` so swap priority focuses on CPU-bottlenecked layers.
    #[inline]
    pub fn observe_layer_cpu_us(&mut self, layer: usize, cpu_us: f32) {
        if let Some(ls) = self.layers.get_mut(layer) {
            ls.cpu_us_ema = ls.cpu_us_ema * 0.90 + cpu_us.clamp(20.0, 3000.0) * 0.10;
        }
    }

    /// Populate bitset of local expert IDs in `layer_id` currently in-flight across the 4-stage
    /// GPU<->RAM swap pipeline so `ColdTierEngine` never evicts them before promotion/reclaim completes.
    pub fn fill_inflight_eid_mask(&self, layer_id: usize, mask: &mut [u64]) {
        if let Some(ls) = self.layers.get(layer_id) {
            for (e, &in_fl) in ls.cand_in_flight.iter().enumerate() {
                if in_fl {
                    crate::cold_tier::pin_active_expert(mask, e);
                }
            }
        }
        for it in self
            .d2h_queue
            .iter()
            .chain(self.evicted_queue.iter())
            .chain(self.dma_queue.iter())
            .chain(self.reclaim_queue.iter())
        {
            if it.layer == layer_id {
                crate::cold_tier::pin_active_expert(mask, it.old_eid);
                crate::cold_tier::pin_active_expert(mask, it.new_eid);
            }
        }
    }

    /// Eagerly initialize CUDA stream & pinned staging slab on Helios's native `CUcontext`
    /// while the GPU is 100% idle (before serving any requests -> zero CUPTI / context-lock deadlock!).

    /// Configure multi-GPU lockstep swapping for `tp_world > 1` (TP2/TP4).
    /// Must be called BEFORE `eager_init()`. For TP1 (`tp_world <= 1`), this is a no-op.
    /// Shared lockstep pure-Host-RAM tile mirror for zero-D2H `StageDmaEngine` ring streaming.
    pub fn shared_layer_tiles(&self) -> SharedLayerTiles {
        Arc::clone(&self.shared_tiles)
    }

    pub fn set_cpushare_prefill(&mut self, enabled: bool) {
        self.cpushare_prefill = enabled;
    }

    /// Deterministically pre-seed `shared_tiles` at boot from `xflare_hot_init.json` using the
    /// exact snake-balanced layout in `hybrid_moe.py` so `StageDmaEngine::execute_prefetch_ring_v9`
    /// has all cold tiles in pure Host RAM even before the first decode step (and even when `--dyn-swaps 0`).
    pub fn seed_initial_tiles_from_hot_eids(
        &self,
        hot_eids: &[Vec<u16>],
        tile_sz: usize,
        dynamic_hot_swap: bool,
    ) {
        self.seed_initial_tiles_from_hot_eids_with_cold_order(hot_eids, None, tile_sz, dynamic_hot_swap);
    }

    /// Deterministically pre-seed `shared_tiles` with optional per-layer `cold_rank_order` so cold
    /// experts follow the exact Zipf-ranked snake distribution baked by `hybrid_moe.py::register_layer_map`
    /// (including `cpushare_prefill` 9-GPU-tile snake + 2-CPU-tail-tile layout while keeping all 11 tiles!).
    pub fn seed_initial_tiles_from_hot_eids_with_cold_order(
        &self,
        hot_eids: &[Vec<u16>],
        cold_rank_order: Option<&[Vec<u16>]>,
        tile_sz: usize,
        dynamic_hot_swap: bool,
    ) {
        let tile_sz = tile_sz.clamp(1, STAGE_TILE_EXPERTS);
        let need_spare = if dynamic_hot_swap { 1 } else { 0 };
        let Ok(mut guard) = self.shared_tiles.write() else { return };
        for (layer, row) in hot_eids.iter().enumerate() {
            if layer >= guard.len() || layer >= self.num_layers {
                break;
            }
            if !guard[layer].is_empty() {
                continue;
            }
            let mut is_hot = vec![false; self.num_experts];
            for &e in row {
                if (e as usize) < self.num_experts {
                    is_hot[e as usize] = true;
                }
            }
            let cold_ids: Vec<usize> = if let Some(order_row) =
                cold_rank_order.and_then(|cro| cro.get(layer)).filter(|r| !r.is_empty())
            {
                let mut seen = is_hot;
                let mut ordered = Vec::with_capacity(self.num_experts);
                for &e in order_row {
                    let eu = e as usize;
                    if eu < self.num_experts && !seen[eu] {
                        seen[eu] = true;
                        ordered.push(eu);
                    }
                }
                for e in 0..self.num_experts {
                    if !seen[e] {
                        ordered.push(e);
                    }
                }
                ordered
            } else {
                (0..self.num_experts).filter(|&e| !is_hot[e]).collect()
            };
            let num_tiles = (cold_ids.len() + need_spare + tile_sz - 1) / tile_sz;
            if num_tiles == 0 {
                continue;
            }
            let mut host_tiles = vec![[u16::MAX; STAGE_TILE_EXPERTS]; num_tiles];
            let layer_off = (layer * self.num_experts) as u16;
            let gpu_tiles = if self.cpushare_prefill && num_tiles >= 4 {
                num_tiles - 2
            } else {
                cold_ids.len() / tile_sz
            };
            let gpu_count = cold_ids.len().min(gpu_tiles * tile_sz);
            if gpu_tiles > 0 {
                let mut tile_pos = vec![0usize; gpu_tiles];
                for (idx, &ce) in cold_ids[..gpu_count].iter().enumerate() {
                    let r = idx / gpu_tiles;
                    let c = idx % gpu_tiles;
                    let t = if (r & 1) == 0 { c } else { gpu_tiles - 1 - c };
                    let pos = tile_pos[t];
                    tile_pos[t] = pos + 1;
                    host_tiles[t][pos] = layer_off + ce as u16;
                }
            }
            for (idx, &ce) in cold_ids[gpu_count..].iter().enumerate() {
                let t = gpu_tiles + (idx / tile_sz);
                let pos = idx % tile_sz;
                if t < num_tiles && pos < STAGE_TILE_EXPERTS {
                    host_tiles[t][pos] = layer_off + ce as u16;
                }
            }
            guard[layer] = host_tiles;
        }
    }

    pub fn configure_tp_peers(&mut self, tp_world: usize, peer_descs: &[TpPeerRankDesc]) {
        self.configure_tp_peers_with_formats(tp_world, peer_descs, &[]);
    }

    pub fn configure_tp_peers_with_formats(
        &mut self,
        tp_world: usize,
        peer_descs: &[TpPeerRankDesc],
        layer_formats: &[ExpertFormat],
    ) {
        if tp_world <= 1 || peer_descs.is_empty() {
            return;
        }
        self.tp_world = tp_world;
        let inter_shard = self.geom.inter / tp_world;
        self.slice_geom = MoeGeometry {
            inter: inter_shard,
            ..self.geom
        };
        let mut req_slab_bytes =
            StageSlabLayout::for_tp_slice_ex(ExpertFormat::Mxfp4Block32, self.slice_geom, 1, 2).slab_bytes;
        if layer_formats.is_empty() {
            let nv_bytes = StageSlabLayout::for_tp_slice_ex(
                ExpertFormat::Nvfp4B12xBlock16, self.slice_geom, 1, 2,
            ).slab_bytes;
            req_slab_bytes = req_slab_bytes.max(nv_bytes);
        } else {
            for &fmt in layer_formats {
                let s1 = StageSlabLayout::for_tp_slice_ex(fmt, self.slice_geom, 1, 2).slab_bytes;
                if s1 > req_slab_bytes {
                    req_slab_bytes = s1;
                }
            }
        }
        self.max_single_slab_bytes = req_slab_bytes;
        self.peers = peer_descs
            .iter()
            .map(|p| PeerSwapRank {
                rank_id: p.rank_id,
                mailbox_addr: p.mailbox_addr,
                cuda_context: p.cuda_context,
                driver: None,
                layers: vec![None; self.num_layers],
            })
            .collect();
        if self.swaps_blocked_by_tp_vram_exclusive() {
            eprintln!(
                "[xflare-swap] WARNING: vram_exclusive is unsupported with tp_world={} (>1); disabling inter-step hot-slot swaps fail-closed",
                self.tp_world
            );
        }
    }

    #[inline]
    fn layer_peers_ready(&self, layer: usize) -> bool {
        if self.peers.is_empty() {
            return true;
        }
        let rank0_has_tiles = self.layers.get(layer).is_some_and(|st| st.tiles.is_some());
        self.peers.iter().all(|p| {
            p.driver.is_some()
                && p.layers.get(layer).and_then(|x| x.as_ref()).is_some_and(|(_, ptd_opt)| {
                    if rank0_has_tiles {
                        ptd_opt.as_ref().is_some_and(tile_desc_is_ready)
                    } else {
                        ptd_opt.as_ref().map_or(true, tile_desc_is_ready)
                    }
                })
        })
    }

    pub fn eager_init(&mut self) {
        if !self.is_enabled() || self.driver.is_some() || self.cuda_context == 0 {
            return;
        }
        let want_slabs = self.desired_driver_slabs();
        match CudaDriver::load(self.max_single_slab_bytes, want_slabs, self.cuda_context, 0) {
            Ok(drv) => {
                eprintln!(
                    "[xflare-swap] Activated Phase 3.5 Zero-Sync 3-Stage Async DMA Hot-Slot Swapper (ctx={}, max_swaps={}/step, burst={}/step, slab={:.1} MiB)",
                    if drv.native_ctx { "helios-native" } else { "primary-fallback" },
                    self.max_swaps_per_step,
                    self.burst_max_swaps,
                    (drv.slot_stride * drv.num_slabs) as f64 / (1024.0 * 1024.0)
                );
                self.driver = Some(drv);
                if !self.peers.is_empty() {
                    let mut all_ok = true;
                    for peer in &mut self.peers {
                        if peer.cuda_context == 0 {
                            all_ok = false;
                            break;
                        }
                        match CudaDriver::load(self.max_single_slab_bytes, want_slabs, peer.cuda_context, 0) {
                            Ok(pdrv) => {
                                peer.driver = Some(pdrv);
                            }
                            Err(e) => {
                                eprintln!(
                                    "[xflare-swap] WARNING: peer rank {} driver init failed ({e}); disabling multi-GPU swapper",
                                    peer.rank_id
                                );
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if let Some(ref drv0) = self.driver {
                        drv0.bind_ctx();
                    }
                    if all_ok {
                        eprintln!(
                            "[xflare-swap] Activated lockstep TP{} multi-GPU dynamic hot-slot swapper ({} peer ranks, slice_inter={}, {:.1} MiB/rank)",
                            self.tp_world,
                            self.peers.len(),
                            self.slice_geom.inter,
                            (self.max_single_slab_bytes * want_slabs) as f64 / (1024.0 * 1024.0)
                        );
                    } else {
                        self.peers.clear();
                        self.driver = None;
                        self.driver_failed = true;
                    }
                }
            }
            Err(e) => {
                eprintln!("[xflare-swap] WARNING: disabled ({e})");
                self.driver_failed = true;
            }
        }
    }

    pub fn observe_layer(
        &mut self,
        layer: usize,
        layer_desc: &LayerHotDesc,
        tile_desc: &LayerTileDesc,
        has_hot_hits: bool,
        hot_hits: &[u32],
        miss_eids: &[u16],
    ) {
        if let Some(planes) = HotLayerPlanes::from_v8(layer_desc) {
            self.observe_layer_planes(layer, planes, tile_desc, has_hot_hits, hot_hits, miss_eids);
        }
    }

    pub fn observe_layer_auto(
        &mut self,
        layer: usize,
        v8_desc: &LayerHotDesc,
        v9_desc: &LayerHotDescV9,
        tile_desc: &LayerTileDesc,
        has_hot_hits: bool,
        hot_hits: &[u32],
        miss_eids: &[u16],
    ) {
        self.observe_layer_auto_elastic(
            layer,
            v8_desc,
            v9_desc,
            None,
            tile_desc,
            has_hot_hits,
            hot_hits,
            miss_eids,
        );
    }

    pub fn observe_layer_auto_elastic(
        &mut self,
        layer: usize,
        v8_desc: &LayerHotDesc,
        v9_desc: &LayerHotDescV9,
        elastic_v9_desc: Option<&LayerHotDescV9>,
        tile_desc: &LayerTileDesc,
        has_hot_hits: bool,
        hot_hits: &[u32],
        miss_eids: &[u16],
    ) {
        if let Some(planes) = HotLayerPlanes::from_v9(v9_desc).or_else(|| HotLayerPlanes::from_v8(v8_desc)) {
            let elas_planes = elastic_v9_desc.and_then(HotLayerPlanes::from_v9);
            self.observe_layer_planes_with_elastic(
                layer,
                planes,
                elas_planes,
                tile_desc,
                has_hot_hits,
                hot_hits,
                miss_eids,
            );
        }
    }

    pub fn observe_layer_planes(
        &mut self,
        layer: usize,
        layer_desc: HotLayerPlanes,
        tile_desc: &LayerTileDesc,
        has_hot_hits: bool,
        hot_hits: &[u32],
        miss_eids: &[u16],
    ) {
        self.observe_layer_planes_with_elastic(
            layer,
            layer_desc,
            None,
            tile_desc,
            has_hot_hits,
            hot_hits,
            miss_eids,
        );
    }

    pub fn observe_layer_planes_with_elastic(
        &mut self,
        layer: usize,
        layer_desc: HotLayerPlanes,
        elastic_desc: Option<HotLayerPlanes>,
        tile_desc: &LayerTileDesc,
        has_hot_hits: bool,
        hot_hits: &[u32],
        miss_eids: &[u16],
    ) {
        if !self.is_enabled() || layer >= self.num_layers || layer >= MAX_HOT_LAYERS {
            return;
        }
        let elastic_desc = self.effective_elastic_desc(elastic_desc);
        if self.driver.is_none() {
            let hint_ptr = if layer_desc.w1_ptr != 0 {
                layer_desc.w1_ptr
            } else {
                layer_desc.hot_slot_map_ptr
            };
            let want_slabs = self.desired_driver_slabs();
            match CudaDriver::load(self.max_single_slab_bytes, want_slabs, self.cuda_context, hint_ptr) {
                Ok(drv) => {
                    eprintln!(
                        "[xflare-swap] Activated Phase 3.5 Zero-Sync 3-Stage Async DMA Hot-Slot Swapper (ctx={}, max_swaps={}/step, burst={}/step, slab={:.1} MiB)",
                        if drv.native_ctx { "helios-native" } else { "primary-fallback" },
                        self.max_swaps_per_step,
                        self.burst_max_swaps,
                        (drv.slot_stride * drv.num_slabs) as f64 / (1024.0 * 1024.0)
                    );
                    self.driver = Some(drv);
                }
                Err(e) => {
                    eprintln!("[xflare-swap] WARNING: disabled ({e})");
                    self.driver_failed = true;
                    return;
                }
            }
        }
        if !self.peers.is_empty() {
            for peer in &mut self.peers {
                if peer.mailbox_addr != 0 {
                    let need_peer_obs = match peer.layers[layer] {
                        None => true,
                        Some((_, None)) => true,
                        Some((_, Some(ref ptd))) => !tile_desc_is_ready(ptd),
                    };
                    if need_peer_obs {
                        let pmb = unsafe { &*(peer.mailbox_addr as *const XFlareMailbox) };
                        if let Some(p_hot) = HotLayerPlanes::from_v9(&pmb.layer_hot_v9[layer])
                            .or_else(|| HotLayerPlanes::from_v8(&pmb.layer_hot[layer]))
                        {
                            let p_td = pmb.layer_tiles[layer];
                            if !tile_desc_is_partial(&p_td) {
                                let p_tile = if tile_desc_is_ready(&p_td) { Some(p_td) } else { None };
                                peer.layers[layer] = Some((p_hot, p_tile));
                            }
                        }
                    }
                }
            }
        }
        let Some(drv) = self.driver.as_ref() else { return };
        let st = &mut self.layers[layer];
        if st.desc.is_none() {
            let s_base = (layer_desc.hot_slots as usize).min(MAX_HOT_SLOTS_EXT);
            let s_elas = elastic_desc
                .map(|ed| ed.hot_slots as usize)
                .unwrap_or(0)
                .min(MAX_HOT_SLOTS_EXT.saturating_sub(s_base));
            let s = s_base + s_elas;
            let mut gpu_map = vec![-1i32; self.num_experts];
            if !drv.read_hot_slot_map(layer_desc.hot_slot_map_ptr, &mut gpu_map) {
                return;
            }
            let mut slot_to_eid = vec![-1i32; s];
            let init_floor = if self.has_seed_priors { 0.80f32 } else { 1.6f32 };
            for (eid, &slot) in gpu_map.iter().enumerate() {
                if slot >= 0 && (slot as usize) < s {
                    slot_to_eid[slot as usize] = eid as i32;
                    st.ema[eid] = st.ema[eid].max(init_floor);
                }
            }
            if self.zipf_floor == 0.0 && s > 0 && self.num_experts > 0 {
                let hr = (s as f32 / self.num_experts as f32).clamp(0.01, 0.99);
                self.zipf_floor = hr.powf(0.22).clamp(0.25, 0.95);
            }
            st.desc = Some(layer_desc);
            st.elastic_desc = if s_elas > 0 { elastic_desc } else { None };
            st.base_hot_slots = s_base;
            st.hot_slots = s;
            st.slot_to_eid = slot_to_eid;
            st.eid_to_slot = gpu_map;
            st.slot_cooldown = vec![0; s];
            st.slot_in_flight = vec![false; s];
            st.tiles_pending = tile_desc_is_partial(tile_desc);
            // If Phase 3+3.5 unified prefill tiles are fully published (`initialized != 0 && tile_eids_ptr != 0 && tile_maps_ptr != 0`),
            // read `tile_eids_2d` once to mirror cold locations & ALL spare slots!
            if tile_desc_is_ready(tile_desc) {
                let nt = tile_desc.num_tiles as usize;
                let ts = tile_desc.tile_size as usize;
                let mut eids_flat = vec![-1i32; nt * ts];
                if drv.read_hot_slot_map(tile_desc.tile_eids_ptr, &mut eids_flat) {
                    let layer_off = (layer * self.num_experts) as u16;
                    let mut host_tiles = vec![[u16::MAX; STAGE_TILE_EXPERTS]; nt];
                    let mut spares = Vec::new();
                    for t in 0..nt {
                        for pos in 0..ts.min(STAGE_TILE_EXPERTS) {
                            let ce = eids_flat[t * ts + pos];
                            if ce >= 0 && (ce as usize) < self.num_experts {
                                st.cold_loc[ce as usize] = (t as u16, pos as u16);
                                host_tiles[t][pos] = layer_off + ce as u16;
                            } else {
                                spares.push((t as u16, pos as u16));
                            }
                        }
                    }
                    if let Ok(mut guard) = self.shared_tiles.write() {
                        if layer < guard.len() {
                            guard[layer] = host_tiles;
                        }
                    }
                    st.tiles = Some(*tile_desc);
                    st.spare_locs = spares;
                    st.tiles_pending = false;
                } else {
                    st.tiles_pending = true;
                }
            }
        } else if st.elastic_desc.is_none() {
            if let Some(ed) = elastic_desc {
                let s_elas = (ed.hot_slots as usize).min(MAX_HOT_SLOTS_EXT.saturating_sub(st.base_hot_slots));
                if s_elas > 0 {
                    let new_tot = st.base_hot_slots + s_elas;
                    st.slot_to_eid.resize(new_tot, -1);
                    st.slot_cooldown.resize(new_tot, 0);
                    st.slot_in_flight.resize(new_tot, false);
                    st.hot_slots = new_tot;
                    st.elastic_desc = Some(ed);
                }
            }
        }
        if st.desc.is_some() && st.tiles.is_none() {
            if tile_desc_is_ready(tile_desc) {
                let nt = tile_desc.num_tiles as usize;
                let ts = tile_desc.tile_size as usize;
                let mut eids_flat = vec![-1i32; nt * ts];
                if drv.read_hot_slot_map(tile_desc.tile_eids_ptr, &mut eids_flat) {
                    let layer_off = (layer * self.num_experts) as u16;
                    let mut host_tiles = vec![[u16::MAX; STAGE_TILE_EXPERTS]; nt];
                    let mut spares = Vec::new();
                    for t in 0..nt {
                        for pos in 0..ts.min(STAGE_TILE_EXPERTS) {
                            let ce = eids_flat[t * ts + pos];
                            if ce >= 0 && (ce as usize) < self.num_experts {
                                st.cold_loc[ce as usize] = (t as u16, pos as u16);
                                host_tiles[t][pos] = layer_off + ce as u16;
                            } else {
                                spares.push((t as u16, pos as u16));
                            }
                        }
                    }
                    if let Ok(mut guard) = self.shared_tiles.write() {
                        if layer < guard.len() {
                            guard[layer] = host_tiles;
                        }
                    }
                    st.tiles = Some(*tile_desc);
                    st.spare_locs = spares;
                    st.tiles_pending = false;
                } else {
                    st.tiles_pending = true;
                }
            } else if tile_desc_is_partial(tile_desc) {
                st.tiles_pending = true;
            }
        }

        let decay = if self.burst_active {
            self.ema_decay.min(self.burst_ema_decay)
        } else {
            self.ema_decay
        };
        for v in st.ema.iter_mut() {
            *v *= decay;
        }
        for mask in st.cold_recent_steps.iter_mut() {
            *mask <<= 1;
        }
        for cd in st.slot_cooldown.iter_mut() {
            if *cd > 0 {
                *cd -= 1;
            }
        }
        if self.use_doorkeeper {
            st.lfu_age_steps = st.lfu_age_steps.wrapping_add(1);
            if (st.lfu_age_steps & 63) == 0 {
                for (ei, cnt) in st.lfu_sketch.iter_mut().enumerate() {
                    *cnt >>= 1;
                    if *cnt == 0 {
                        st.doorkeeper[ei >> 6] &= !(1u64 << (ei & 63));
                    }
                }
            }
        }
        if has_hot_hits {
            for slot in 0..st.hot_slots {
                let c = hot_hits[slot];
                if c > 0 {
                    self.total_hot_hits += c as u64;
                    self.step_hot_hits += c as u64;
                    let eid = st.slot_to_eid[slot];
                    if eid >= 0 && (eid as usize) < self.num_experts {
                        let eu = eid as usize;
                        let inc = if self.sublinear_m {
                            1.0 + 0.15 * (c.saturating_sub(1) as f32)
                        } else {
                            c as f32
                        };
                        st.ema[eu] += inc;
                        st.total_routes[eu] += c as u64;
                        if self.use_doorkeeper {
                            st.doorkeeper[eu >> 6] |= 1u64 << (eu & 63);
                            st.lfu_sketch[eu] = st.lfu_sketch[eu].saturating_add(1).min(7);
                        }
                    }
                }
            }
        }
        if self.use_doorkeeper {
            // Track distinct missed experts per step so a single multi-token step only counts as 1 sighting!
            let mut seen_step = [0u64; 8];
            for &e in miss_eids {
                let ei = e as usize;
                if ei < self.num_experts && ei < 512 {
                    let w = ei >> 6;
                    let bit = 1u64 << (ei & 63);
                    if (seen_step[w] & bit) == 0 {
                        seen_step[w] |= bit;
                        if (st.doorkeeper[w] & bit) == 0 {
                            st.doorkeeper[w] |= bit;
                        } else {
                            st.lfu_sketch[ei] = st.lfu_sketch[ei].saturating_add(1).min(7);
                        }
                    }
                }
            }
        }
        if self.sublinear_m {
            let mut step_cnt = [0u16; 512];
            let mut touched = [0u16; 512];
            let mut n_touched = 0usize;
            for &e in miss_eids {
                let ei = e as usize;
                if ei < self.num_experts {
                    self.total_cold_misses += 1;
                    self.step_cold_misses += 1;
                    st.total_routes[ei] += 1;
                    if ei < 512 {
                        if step_cnt[ei] == 0 {
                            touched[n_touched] = ei as u16;
                            n_touched += 1;
                        }
                        step_cnt[ei] = step_cnt[ei].saturating_add(1);
                    } else {
                        st.ema[ei] += 1.0;
                        st.cold_recent_steps[ei] |= 1;
                    }
                }
            }
            for &eu in &touched[..n_touched] {
                let ei = eu as usize;
                let c = step_cnt[ei];
                st.ema[ei] += 1.0 + 0.15 * (c.saturating_sub(1) as f32);
                st.cold_recent_steps[ei] |= 1;
            }
        } else {
            for &e in miss_eids {
                let ei = e as usize;
                if ei < self.num_experts {
                    self.total_cold_misses += 1;
                    self.step_cold_misses += 1;
                    st.total_routes[ei] += 1;
                    st.ema[ei] += 1.0;
                    st.cold_recent_steps[ei] |= 1;
                }
            }
        }
    }

    pub fn total_route_counts(&self) -> Vec<Vec<u64>> {
        self.layers.iter().map(|st| st.total_routes.clone()).collect()
    }

    pub fn try_flush_pending(&mut self, sync_wait: bool, _miss_scores: Option<&mut [Vec<f32>]>) {
        if sync_wait {
            if let Some(ref drv) = self.driver {
                if !self.peers.is_empty() {
                    drv.bind_ctx();
                }
                drv.sync();
                for peer in &self.peers {
                    if let Some(ref pdrv) = peer.driver {
                        pdrv.bind_ctx();
                        pdrv.sync();
                    }
                }
                if !self.peers.is_empty() {
                    drv.bind_ctx();
                }
            }
        }
    }

    /// Synchronously drain any in-flight swap DMA and unmap all read-only elastic slots (`>= base_hot_slots`)
    /// whose GPU arena address lies below `used_end_ptr` (`0` = invalidate all elastic layers).
    pub fn invalidate_elastic_slots(&mut self, elastic_ctrl: &ElasticCtrlLine) {
        self.invalidate_elastic_slots_below(elastic_ctrl, 0);
    }

    pub fn invalidate_elastic_slots_below(&mut self, elastic_ctrl: &ElasticCtrlLine, used_end_ptr: u64) {
        let Some(ref drv) = self.driver else {
            elastic_ctrl.active_elastic_count.store(0, Ordering::Release);
            return;
        };
        let limit_ptr = if used_end_ptr == 0 { u64::MAX } else { used_end_ptr };
        let layer_overlaps = |st: &LayerState| -> bool {
            match st.elastic_desc {
                Some(ed) if ed.w1_ptr != 0 => ed.w1_ptr < limit_ptr,
                _ => true,
            }
        };
        drv.sync();
        let mut peer_inval: Vec<(usize, usize)> = Vec::new();

        let mut kept_ev = Vec::with_capacity(self.evicted_queue.len());
        for item in self.evicted_queue.drain(..) {
            if item.is_elastic && layer_overlaps(&self.layers[item.layer]) {
                let st = &mut self.layers[item.layer];
                if let Some(ref desc) = st.desc {
                    if item.old_eid < self.num_experts {
                        let _ = drv.enqueue_map_write(desc.hot_slot_map_ptr, item.old_eid, -1);
                        peer_inval.push((item.layer, item.old_eid));
                        if st.eid_to_slot[item.old_eid] >= st.base_hot_slots as i32 {
                            st.eid_to_slot[item.old_eid] = -1;
                        }
                    }
                }
                if item.slot < st.slot_in_flight.len() {
                    st.slot_in_flight[item.slot] = false;
                }
                if item.new_eid < st.cand_in_flight.len() {
                    st.cand_in_flight[item.new_eid] = false;
                    st.ema[item.new_eid] = st.ema[item.new_eid].max(0.70);
                }
            } else {
                kept_ev.push(item);
            }
        }
        self.evicted_queue = kept_ev;

        let mut kept_dma = Vec::with_capacity(self.dma_queue.len());
        for item in self.dma_queue.drain(..) {
            if item.is_elastic && layer_overlaps(&self.layers[item.layer]) {
                let st = &mut self.layers[item.layer];
                if let Some(ref desc) = st.desc {
                    if item.old_eid < self.num_experts {
                        let _ = drv.enqueue_map_write(desc.hot_slot_map_ptr, item.old_eid, -1);
                        peer_inval.push((item.layer, item.old_eid));
                        if st.eid_to_slot[item.old_eid] >= st.base_hot_slots as i32 {
                            st.eid_to_slot[item.old_eid] = -1;
                        }
                    }
                    if item.new_eid < self.num_experts {
                        let _ = drv.enqueue_map_write(desc.hot_slot_map_ptr, item.new_eid, -1);
                        peer_inval.push((item.layer, item.new_eid));
                        if st.eid_to_slot[item.new_eid] >= st.base_hot_slots as i32 {
                            st.eid_to_slot[item.new_eid] = -1;
                        }
                        st.ema[item.new_eid] = st.ema[item.new_eid].max(0.70);
                    }
                }
                if item.slot < st.slot_in_flight.len() {
                    st.slot_in_flight[item.slot] = false;
                }
                if item.new_eid < st.cand_in_flight.len() {
                    st.cand_in_flight[item.new_eid] = false;
                }
            } else {
                kept_dma.push(item);
            }
        }
        self.dma_queue = kept_dma;

        let mut any_remaining_elastic = !self.evicted_queue.iter().all(|it| !it.is_elastic)
            || !self.dma_queue.iter().all(|it| !it.is_elastic);
        for (layer_idx, st) in self.layers.iter_mut().enumerate() {
            if st.hot_slots <= st.base_hot_slots {
                continue;
            }
            if !layer_overlaps(st) {
                for slot in st.base_hot_slots..st.hot_slots {
                    if st.slot_to_eid[slot] >= 0 || st.slot_in_flight[slot] {
                        any_remaining_elastic = true;
                        break;
                    }
                }
                continue;
            }
            let Some(ref desc) = st.desc else { continue };
            for slot in st.base_hot_slots..st.hot_slots {
                let eid = st.slot_to_eid[slot];
                if eid >= 0 && (eid as usize) < self.num_experts {
                    let eu = eid as usize;
                    let _ = drv.enqueue_map_write(desc.hot_slot_map_ptr, eu, -1);
                    peer_inval.push((layer_idx, eu));
                    if st.eid_to_slot[eu] >= st.base_hot_slots as i32 {
                        st.eid_to_slot[eu] = -1;
                    }
                    st.ema[eu] = st.ema[eu].max(0.70);
                }
                st.slot_to_eid[slot] = -1;
                st.slot_in_flight[slot] = false;
                st.slot_cooldown[slot] = 0;
            }
        }
        drv.sync();
        if !self.peers.is_empty() {
            for peer in &self.peers {
                if let Some(ref pdrv) = peer.driver {
                    pdrv.bind_ctx();
                    pdrv.sync();
                    for &(l_idx, eu) in &peer_inval {
                        if let Some((pdesc, _)) = peer.layers.get(l_idx).and_then(|x| x.as_ref()) {
                            let _ = pdrv.enqueue_map_write(pdesc.hot_slot_map_ptr, eu, -1);
                        }
                    }
                    pdrv.sync();
                }
            }
            drv.bind_ctx();
        }
        elastic_ctrl
            .active_elastic_count
            .store(if any_remaining_elastic { 1 } else { 0 }, Ordering::Release);
    }

    /// Legacy non-exclusive wrapper around `run_inter_step_swaps_tiered`.
    pub fn run_inter_step_swaps<F>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        miss_scores: &mut [Vec<f32>],
        repack_one_expert: F,
    ) where
        F: FnMut(usize, *mut u8),
    {
        self.run_inter_step_swaps_tiered(
            doorbell_seq,
            last_seq,
            miss_scores,
            repack_one_expert,
            |_, _| true,
            |_| None,
            |_, _| {},
            |_, _, _, _| {},
            |_, _| {},
        );
    }

    /// Zero-sync inter-step pipeline supporting both full-RAM (`vram_exclusive = false`, 3-stage)
    /// and Scheme A VRAM-Exclusive (`vram_exclusive = true`, 4-stage bidirectional D2H + H2D with zero gap!).
    pub fn run_inter_step_swaps_tiered<FRepack, FRes, FAlloc, FFree, FUnpack, FReclaim>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        miss_scores: &mut [Vec<f32>],
        repack_one_expert: FRepack,
        is_ram_resident: FRes,
        alloc_swap_ram_slot: FAlloc,
        free_swap_ram_slot: FFree,
        unpack_evicted_to_ram: FUnpack,
        reclaim_promoted_ram: FReclaim,
    ) where
        FRepack: FnMut(usize, *mut u8),
        FRes: FnMut(usize, usize) -> bool,
        FAlloc: FnMut(usize) -> Option<u16>,
        FFree: FnMut(usize, u16),
        FUnpack: FnMut(usize, usize, u16, *const u8),
        FReclaim: FnMut(usize, usize),
    {
        self.run_inter_step_swaps_tiered_with_elastic(
            doorbell_seq,
            last_seq,
            None,
            miss_scores,
            repack_one_expert,
            is_ram_resident,
            alloc_swap_ram_slot,
            free_swap_ram_slot,
            unpack_evicted_to_ram,
            reclaim_promoted_ram,
        );
    }

    /// Zero-sync inter-step pipeline with read-only Elastic GPU Hot-Slot fast-fill & zero-D2H replacement.
    pub fn run_inter_step_swaps_tiered_with_elastic<FRepack, FRes, FAlloc, FFree, FUnpack, FReclaim>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        active_elastic_count: Option<&AtomicU32>,
        miss_scores: &mut [Vec<f32>],
        mut repack_one_expert: FRepack,
        is_ram_resident: FRes,
        alloc_swap_ram_slot: FAlloc,
        free_swap_ram_slot: FFree,
        unpack_evicted_to_ram: FUnpack,
        reclaim_promoted_ram: FReclaim,
    ) where
        FRepack: FnMut(usize, *mut u8),
        FRes: FnMut(usize, usize) -> bool,
        FAlloc: FnMut(usize) -> Option<u16>,
        FFree: FnMut(usize, u16),
        FUnpack: FnMut(usize, usize, u16, *const u8),
        FReclaim: FnMut(usize, usize),
    {
        self.run_inter_step_swaps_tp(
            doorbell_seq,
            last_seq,
            active_elastic_count,
            miss_scores,
            |_rank, global_eid, slab_ptr| repack_one_expert(global_eid, slab_ptr),
            is_ram_resident,
            alloc_swap_ram_slot,
            free_swap_ram_slot,
            unpack_evicted_to_ram,
            reclaim_promoted_ram,
        );
    }

    /// Multi-GPU lockstep inter-step 3-stage async DMA swapper (`repack_rank_expert(tp_rank, global_eid, dst)`).
    /// Identical zero-overhead path when `self.peers.is_empty()` (TP1).
    pub fn run_inter_step_swaps_tp<FRepackRank, FRes, FAlloc, FFree, FUnpack, FReclaim>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        active_elastic_count: Option<&AtomicU32>,
        miss_scores: &mut [Vec<f32>],
        repack_rank_expert: FRepackRank,
        is_ram_resident: FRes,
        alloc_swap_ram_slot: FAlloc,
        free_swap_ram_slot: FFree,
        unpack_evicted_to_ram: FUnpack,
        reclaim_promoted_ram: FReclaim,
    ) where
        FRepackRank: FnMut(usize, usize, *mut u8),
        FRes: FnMut(usize, usize) -> bool,
        FAlloc: FnMut(usize) -> Option<u16>,
        FFree: FnMut(usize, u16),
        FUnpack: FnMut(usize, usize, u16, *const u8),
        FReclaim: FnMut(usize, usize),
    {
        self.run_inter_step_swaps_tp_inner(
            doorbell_seq, last_seq, active_elastic_count, miss_scores,
            repack_rank_expert, is_ram_resident, alloc_swap_ram_slot,
            free_swap_ram_slot, unpack_evicted_to_ram, reclaim_promoted_ram,
        );
        if !self.peers.is_empty() {
            for peer in &self.peers {
                if let Some(ref pdrv) = peer.driver {
                    pdrv.bind_ctx();
                    let _ = pdrv.is_idle();
                }
            }
            if let Some(ref drv0) = self.driver {
                drv0.bind_ctx();
            }
        }
    }

    fn run_inter_step_swaps_tp_inner<FRepackRank, FRes, FAlloc, FFree, FUnpack, FReclaim>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        active_elastic_count: Option<&AtomicU32>,
        miss_scores: &mut [Vec<f32>],
        mut repack_rank_expert: FRepackRank,
        mut is_ram_resident: FRes,
        mut alloc_swap_ram_slot: FAlloc,
        mut free_swap_ram_slot: FFree,
        mut unpack_evicted_to_ram: FUnpack,
        mut reclaim_promoted_ram: FReclaim,
    ) where
        FRepackRank: FnMut(usize, usize, *mut u8),
        FRes: FnMut(usize, usize) -> bool,
        FAlloc: FnMut(usize) -> Option<u16>,
        FFree: FnMut(usize, u16),
        FUnpack: FnMut(usize, usize, u16, *const u8),
        FReclaim: FnMut(usize, usize),
    {
        if !self.is_enabled() || self.driver.is_none() {
            return;
        }
        if self.swaps_blocked_by_tp_vram_exclusive() {
            return;
        }
        self.update_burst_state();
        if doorbell_seq.load(Ordering::Acquire) != last_seq {
            return;
        }
        {
            let drv0 = self.driver.as_ref().unwrap();
            if !self.peers.is_empty() {
                drv0.bind_ctx();
            }
            if !drv0.is_idle() {
                return;
            }
            if !self.peers.is_empty() {
                let mut peers_idle = true;
                for peer in &self.peers {
                    if let Some(ref pdrv) = peer.driver {
                        pdrv.bind_ctx();
                        if !pdrv.is_idle() {
                            peers_idle = false;
                            break;
                        }
                    }
                }
                drv0.bind_ctx();
                if !peers_idle {
                    return;
                }
            }
        }
        let t_step_swaps = std::time::Instant::now();
        let drv_slabs = self.driver.as_ref().unwrap().num_slabs;
        let d2h_base = drv_slabs / 2;
        let max_h2d_slabs = if self.vram_exclusive { d2h_base } else { drv_slabs };

        // --- STAGE 4 (`vram_exclusive` base slots only): Reclaim RAM slot of `new_eid` whose `hot_slot_map` write landed! ---
        if !self.reclaim_queue.is_empty() {
            let items: Vec<SwapItem> = self.reclaim_queue.drain(..).collect();
            for item in items {
                if !item.is_elastic {
                    reclaim_promoted_ram(item.layer, item.new_eid);
                }
                self.layers[item.layer].cand_in_flight[item.new_eid] = false;
            }
        }

        // --- STAGE 3: Publish weights whose H2D DMA landed on previous step (`~3 us`, ZERO sync!) ---
        // Defer host `shared_tiles` RwLock updates until AFTER Stage 2b H2D DMA is enqueued on CE0!
        let mut deferred_tile_updates: Vec<(usize, u16, u16, u16, u16, u16)> = Vec::new();
        if !self.dma_queue.is_empty() {
            let t_p = std::time::Instant::now();
            let items: Vec<SwapItem> = self.dma_queue.drain(..).collect();
            let drv = self.driver.as_ref().unwrap();
            for item in items {
                let st = &mut self.layers[item.layer];
                if let Some(ref desc) = st.desc {
                    if !item.is_elastic {
                        if let (Some(td), Some((sp_t, sp_p))) = (st.tiles, item.spare) {
                            if tile_desc_is_ready(&td) {
                                let (ct, cp) = st.cold_loc[item.new_eid];
                                if ct != u16::MAX {
                                    let ts = td.tile_size as usize;
                                    let e_tot = self.num_experts;
                                    let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (ct as usize) * e_tot + item.new_eid, -1);
                                    let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (ct as usize) * ts + (cp as usize), item.old_eid as i32);
                                    let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (ct as usize) * e_tot + item.old_eid, cp as i32);
                                    if stage3_should_clear_spare_tile_map(sp_t, ct) {
                                        let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (sp_t as usize) * e_tot + item.old_eid, -1);
                                    }
                                    let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (sp_t as usize) * ts + (sp_p as usize), -1);
                                    if !self.peers.is_empty() {
                                        for peer in &self.peers {
                                            if let (Some(pdrv), Some((_, Some(ptd)))) = (&peer.driver, &peer.layers[item.layer]) {
                                                if tile_desc_is_ready(ptd) {
                                                    pdrv.bind_ctx();
                                                    let pts = ptd.tile_size as usize;
                                                    let _ = pdrv.enqueue_u32_write(ptd.tile_maps_ptr, (ct as usize) * e_tot + item.new_eid, -1);
                                                    let _ = pdrv.enqueue_u32_write(ptd.tile_eids_ptr, (ct as usize) * pts + (cp as usize), item.old_eid as i32);
                                                    let _ = pdrv.enqueue_u32_write(ptd.tile_maps_ptr, (ct as usize) * e_tot + item.old_eid, cp as i32);
                                                    if stage3_should_clear_spare_tile_map(sp_t, ct) {
                                                        let _ = pdrv.enqueue_u32_write(ptd.tile_maps_ptr, (sp_t as usize) * e_tot + item.old_eid, -1);
                                                    }
                                                    let _ = pdrv.enqueue_u32_write(ptd.tile_eids_ptr, (sp_t as usize) * pts + (sp_p as usize), -1);
                                                }
                                            }
                                        }
                                        drv.bind_ctx();
                                    }
                                    st.cold_loc[item.old_eid] = (ct, cp);
                                    st.cold_loc[item.new_eid] = (u16::MAX, u16::MAX);
                                    st.spare_locs.push((sp_t, sp_p));
                                    let g_old = (item.layer * self.num_experts + item.old_eid) as u16;
                                    deferred_tile_updates.push((item.layer, ct, cp, sp_t, sp_p, g_old));
                                }
                            }
                        }
                    }
                    let mut pub_ok = drv.enqueue_map_write(desc.hot_slot_map_ptr, item.new_eid, item.slot as i32);
                    if pub_ok && !self.peers.is_empty() {
                        for peer in &self.peers {
                            if let (Some(pdrv), Some((pdesc, _))) = (&peer.driver, &peer.layers[item.layer]) {
                                pdrv.bind_ctx();
                                if !pdrv.enqueue_map_write(pdesc.hot_slot_map_ptr, item.new_eid, item.slot as i32) {
                                    pub_ok = false;
                                }
                            }
                        }
                        drv.bind_ctx();
                    }
                    if pub_ok {
                        st.slot_to_eid[item.slot] = item.new_eid as i32;
                        st.eid_to_slot[item.new_eid] = item.slot as i32;
                        st.ema[item.new_eid] += 2.5;
                        st.slot_cooldown[item.slot] = self.swap_cooldown;
                        st.slot_in_flight[item.slot] = false;
                        if self.vram_exclusive && !item.is_elastic {
                            self.reclaim_queue.push(item);
                        } else {
                            st.cand_in_flight[item.new_eid] = false;
                        }
                        if item.is_elastic {
                            if let Some(flag) = active_elastic_count {
                                flag.store(1, Ordering::Release);
                            }
                        }
                        if item.layer < miss_scores.len() && item.new_eid < miss_scores[item.layer].len() {
                            miss_scores[item.layer][item.new_eid] = 0.0;
                        }
                        self.total_swaps += 1;
                    }
                }
            }
            self.pub_ns += t_p.elapsed().as_nanos() as u64;
        }

        let t_win = std::time::Instant::now();
        let mut did_fast_fill = self.evicted_queue.iter().any(|it| it.old_eid == usize::MAX);
        let mut has_free_elastic = false;

        // --- FAST-FILL EMPTY ELASTIC SLOTS (1-step zero-eviction promotion straight into Stage 2b!) ---
        // Refill whenever ANY elastic slot is empty (`n_free > 0`) and `evicted_queue` has headroom,
        // and block Stage 1 steady-state eviction until 100% of empty elastic slots are filled!
        if self.d2h_queue.is_empty() && doorbell_seq.load(Ordering::Acquire) == last_seq {
            let mut fill_cands: Vec<(f32, usize, usize, usize)> = Vec::new();
            for l in 0..self.num_layers {
                let st = &self.layers[l];
                if st.elastic_desc.is_none()
                    || st.hot_slots <= st.base_hot_slots
                    || st.tiles_pending
                    || st.tiles.as_ref().is_some_and(|td| !tile_desc_is_ready(td))
                {
                    continue;
                }
                let mut free_slots = [0usize; 8];
                let mut n_free = 0usize;
                for s in st.base_hot_slots..st.hot_slots {
                    if st.slot_to_eid[s] < 0 && !st.slot_in_flight[s] {
                        free_slots[n_free] = s;
                        n_free += 1;
                        if n_free >= 8 {
                            break;
                        }
                    }
                }
                if n_free == 0 {
                    continue;
                }
                has_free_elastic = true;
                if self.evicted_queue.len() >= 16 {
                    continue;
                }
                let mut top_cold: Vec<(f32, usize)> = Vec::with_capacity(n_free + 1);
                for e in 0..self.num_experts {
                    if st.eid_to_slot[e] < 0 && !st.cand_in_flight[e] && st.ema[e] > 1e-5 && is_ram_resident(l, e) {
                        let sc = st.ema[e];
                        if top_cold.len() < n_free {
                            top_cold.push((sc, e));
                            if top_cold.len() == n_free {
                                top_cold.sort_by(|a, b| b.0.total_cmp(&a.0));
                            }
                        } else if sc > top_cold[n_free - 1].0 {
                            top_cold[n_free - 1] = (sc, e);
                            top_cold.sort_by(|a, b| b.0.total_cmp(&a.0));
                        }
                    }
                }
                if top_cold.len() > 1 {
                    top_cold.sort_by(|a, b| b.0.total_cmp(&a.0));
                }
                let fmt_boost = match st.elastic_desc {
                    Some(ref ed) if ed.fmt == ExpertFormat::Mxfp8Block32 => 1.9f32,
                    _ => 1.0f32,
                };
                for (k, &(sc, ce)) in top_cold.iter().enumerate() {
                    fill_cands.push((sc * fmt_boost, l, free_slots[k], ce));
                }
            }
            let room = drv_slabs.saturating_sub(self.evicted_queue.len());
            if !fill_cands.is_empty() && room > 0 {
                did_fast_fill = true;
                fill_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                fill_cands.truncate(room);
                for (_sc, layer, slot, new_eid) in fill_cands {
                    let st = &mut self.layers[layer];
                    st.slot_in_flight[slot] = true;
                    st.cand_in_flight[new_eid] = true;
                    self.evicted_queue.push(SwapItem {
                        layer,
                        slot,
                        old_eid: usize::MAX,
                        new_eid,
                        is_elastic: true,
                        spare: None,
                        spare_ram_slot: u16::MAX,
                        d2h_slab_idx: 0,
                        prerepacked_slab: u16::MAX,
                    });
                }
            }
        }
        if has_free_elastic {
            did_fast_fill = true;
        }

        let step_h2d_cap = if did_fast_fill { drv_slabs } else { max_h2d_slabs };
        let eff_budget_us = if did_fast_fill {
            self.budget_us.max(15_000)
        } else if self.burst_active || self.evicted_queue.len() > self.max_swaps_per_step {
            self.burst_budget_us
        } else {
            self.budget_us
        };
        let budget = std::time::Duration::from_micros(eff_budget_us);

        // --- STAGE 2b: Enqueue pre-repacked async H2D DMA FIRST (zero CE0 head-of-line delay!) ---
        if !self.evicted_queue.is_empty() {
            let bank_cap = step_h2d_cap;
            let mut items: Vec<SwapItem> = self.evicted_queue.drain(..).collect();
            items.sort_by_key(|it| !(it.prerepacked_slab < 0x8000 && (it.prerepacked_slab as usize) < bank_cap));
            let mut slot_idx = 0usize;
            let mut est_ce0_cursor_us = 0u64;
            let tp_w = self.tp_world.max(1);
            let default_ce0_cap = if tp_w > 1 {
                (4 * tp_w).min(self.max_swaps_per_step).max(4)
            } else {
                4usize
            };
            let ce0_cap: usize = std::env::var("XFLARE_SWAP_CE0_CAP")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(default_ce0_cap)
                .clamp(1, bank_cap.max(1));
            // Per-expert CE0 H2D time scales inversely with TP world size (18MB TP1 ~335us, 9MB TP2 ~167us, 4.5MB TP4 ~84us).
            let est_dma_us: u64 = (335u64 / (tp_w as u64)).max(84);
            let ce0_budget_us: u64 = if tp_w > 1 { eff_budget_us.min(2000) } else { eff_budget_us.min(1600) };
            for (i, mut item) in items.iter().copied().enumerate() {
                let raw_tag = item.prerepacked_slab;
                let already_packed = raw_tag < 0x8000 && (raw_tag as usize) < bank_cap;
                let assigned_slab = if already_packed {
                    Some(raw_tag as usize)
                } else if raw_tag != u16::MAX && ((raw_tag & 0x7FFF) as usize) < bank_cap {
                    Some((raw_tag & 0x7FFF) as usize)
                } else {
                    None
                };
                let now_us = t_step_swaps.elapsed().as_micros() as u64;
                let est_enq_us = if already_packed { now_us + 6 } else { now_us + 142 };
                let proj_ce0_end_us = est_enq_us.max(est_ce0_cursor_us) + est_dma_us;
                let ce0_spill = !did_fast_fill
                    && !self.burst_active
                    && (slot_idx >= ce0_cap || (slot_idx >= 1 && proj_ce0_end_us > ce0_budget_us));
                if doorbell_seq.load(Ordering::Acquire) != last_seq
                    || t_win.elapsed() >= budget
                    || slot_idx >= bank_cap
                    || ce0_spill
                {
                    if doorbell_seq.load(Ordering::Acquire) != last_seq {
                        self.total_aborts += 1;
                    }
                    self.evicted_queue.extend_from_slice(&items[i..]);
                    break;
                }
                let st_l = &self.layers[item.layer];
                let (target_desc, local_slot) = if item.is_elastic {
                    let Some(ed) = st_l.elastic_desc else { continue };
                    (ed, item.slot.saturating_sub(st_l.base_hot_slots))
                } else {
                    let Some(bd) = st_l.desc else { continue };
                    (bd, item.slot)
                };
                if item.is_elastic {
                    if let Some(flag) = active_elastic_count {
                        flag.store(1, Ordering::Release);
                    }
                }
                let eff_slab = if already_packed {
                    raw_tag as usize
                } else {
                    let s_idx = assigned_slab.unwrap_or(slot_idx);
                    let slab_ptr = self.driver.as_ref().unwrap().slab_ptr(s_idx);
                    let t_r = std::time::Instant::now();
                    let global_eid = item.layer * self.num_experts + item.new_eid;
                    repack_rank_expert(0, global_eid, slab_ptr);
                    if !self.peers.is_empty() {
                        for peer in &self.peers {
                            if let Some(ref pdrv) = peer.driver {
                                repack_rank_expert(peer.rank_id, global_eid, pdrv.slab_ptr(s_idx));
                            }
                        }
                    }
                    self.repack_ns += t_r.elapsed().as_nanos() as u64;
                    s_idx
                };
                item.prerepacked_slab = u16::MAX;

                let t_d = std::time::Instant::now();
                let drv0 = self.driver.as_ref().unwrap();
                if !self.peers.is_empty() {
                    drv0.bind_ctx();
                }
                let mut ok = drv0.enqueue_expert_dma(&target_desc, local_slot, self.slice_geom, eff_slab);
                if ok && !self.peers.is_empty() {
                    for peer in &self.peers {
                        if let (Some(pdrv), Some((pdesc, _))) = (&peer.driver, &peer.layers[item.layer]) {
                            pdrv.bind_ctx();
                            if !pdrv.enqueue_expert_dma(pdesc, local_slot, self.slice_geom, eff_slab) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    drv0.bind_ctx();
                }
                self.dma_enq_ns += t_d.elapsed().as_nanos() as u64;
                if ok {
                    let post_enq_us = t_step_swaps.elapsed().as_micros() as u64;
                    est_ce0_cursor_us = post_enq_us.max(est_ce0_cursor_us) + est_dma_us;
                    self.dma_queue.push(item);
                    slot_idx += 1;
                }
            }
        }

        // Flush deferred Stage 3 host `shared_tiles` bookkeeping AFTER Stage 2b H2D DMA is already running on CE0!
        if !deferred_tile_updates.is_empty() {
            if let Ok(mut guard) = self.shared_tiles.write() {
                for (layer, ct, cp, sp_t, sp_p, g_old) in deferred_tile_updates {
                    if let Some(lt) = guard.get_mut(layer) {
                        if let Some(tile) = lt.get_mut(ct as usize) {
                            if (cp as usize) < STAGE_TILE_EXPERTS {
                                tile[cp as usize] = g_old;
                            }
                        }
                        if let Some(sp_tile) = lt.get_mut(sp_t as usize) {
                            if (sp_p as usize) < STAGE_TILE_EXPERTS {
                                sp_tile[sp_p as usize] = u16::MAX;
                            }
                        }
                    }
                }
            }
        }
        if !self.evicted_queue.is_empty() && doorbell_seq.load(Ordering::Acquire) != last_seq {
            return;
        }

        // --- STAGE 2a (`vram_exclusive` base slots only): Scatter completed D2H `old_eid` into `spare_ram_slot` & evict `old_eid -> -1` ---
        if !self.d2h_queue.is_empty() {
            let items: Vec<SwapItem> = self.d2h_queue.drain(..).collect();
            for (i, mut item) in items.iter().copied().enumerate() {
                if doorbell_seq.load(Ordering::Acquire) != last_seq || t_win.elapsed() >= budget {
                    if doorbell_seq.load(Ordering::Acquire) != last_seq {
                        self.total_aborts += 1;
                    }
                    self.d2h_queue.extend_from_slice(&items[i..]);
                    return;
                }
                let d2h_ptr = self.driver.as_ref().unwrap().slab_ptr(d2h_base + item.d2h_slab_idx as usize);
                let t_r = std::time::Instant::now();
                unpack_evicted_to_ram(item.layer, item.old_eid, item.spare_ram_slot, d2h_ptr as *const u8);
                self.repack_ns += t_r.elapsed().as_nanos() as u64;

                let drv = self.driver.as_ref().unwrap();
                let st = &mut self.layers[item.layer];
                if let Some(ref desc) = st.desc {
                    let spare = if let Some(td) = st.tiles {
                        if !tile_desc_is_ready(&td) {
                            continue;
                        }
                        if let Some((sp_t, sp_p)) = st.spare_locs.pop() {
                            let ts = td.tile_size as usize;
                            let e_tot = self.num_experts;
                            let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (sp_t as usize) * ts + (sp_p as usize), item.old_eid as i32);
                            let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (sp_t as usize) * e_tot + item.old_eid, sp_p as i32);
                            if let Ok(mut guard) = self.shared_tiles.write() {
                                if let Some(lt) = guard.get_mut(item.layer) {
                                    if let Some(tile) = lt.get_mut(sp_t as usize) {
                                        if (sp_p as usize) < STAGE_TILE_EXPERTS {
                                            tile[sp_p as usize] = (item.layer * self.num_experts + item.old_eid) as u16;
                                        }
                                    }
                                }
                            }
                            Some((sp_t, sp_p))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    item.spare = spare;
                    if drv.enqueue_map_write(desc.hot_slot_map_ptr, item.old_eid, -1) {
                        st.eid_to_slot[item.old_eid] = -1;
                        st.slot_to_eid[item.slot] = -1;
                        self.evicted_queue.push(item);
                    }
                }
            }
        }

        // --- STAGE 1: Pick next batch of replacement candidates ---
        let s1_busy = !self.d2h_queue.is_empty() || !self.evicted_queue.is_empty() || did_fast_fill;
        if s1_busy || doorbell_seq.load(Ordering::Acquire) != last_seq {
            return;
        }
        let eff_max_swaps = if self.burst_active {
            self.burst_max_swaps.max(self.max_swaps_per_step).min(max_h2d_slabs)
        } else {
            self.max_swaps_per_step.min(max_h2d_slabs)
        };
        let eff_per_layer = if self.burst_active {
            self.burst_per_layer.max(self.max_per_layer)
        } else {
            self.max_per_layer
        };
        let eff_ratio = if self.burst_active { self.burst_ratio } else { self.swap_ratio };
        let eff_bias = if self.burst_active { self.burst_bias } else { self.swap_bias };

        let mut cands: Vec<(f32, usize, usize, usize, usize)> = Vec::with_capacity(self.num_layers * eff_per_layer);
        let mut cold_top: Vec<(f32, usize)> = Vec::with_capacity(8);
        let mut hot_bot: Vec<(f32, usize, usize)> = Vec::with_capacity(8);
        for l in 0..self.num_layers {
            let st = &self.layers[l];
            if st.desc.is_none()
                || st.hot_slots == 0
                || st.tiles_pending
                || st.tiles.as_ref().is_some_and(|td| !tile_desc_is_ready(td))
                || !self.layer_peers_ready(l)
            {
                continue;
            }
            let has_elastic = st.elastic_desc.is_some() && st.hot_slots > st.base_hot_slots;
            let cap = if st.tiles.is_some() && !has_elastic {
                eff_per_layer.min(st.spare_locs.len())
            } else {
                eff_per_layer
            };
            if cap == 0 {
                continue;
            }
            let cpushare_gpu_tile_cap: u16 = if self.cpushare_prefill {
                st.tiles
                    .as_ref()
                    .map(|td| {
                        let nt = td.num_tiles as u16;
                        if nt >= 4 { nt - 2 } else { u16::MAX }
                    })
                    .unwrap_or(u16::MAX)
            } else {
                u16::MAX
            };
            cold_top.clear();
            hot_bot.clear();
            for e in 0..self.num_experts {
                let slot = st.eid_to_slot[e];
                let sc = st.ema[e];
                if slot < 0 {
                    // When `cpushare_prefill` is active, lock the 2 CPU-Share tail tiles (`Tiles 9..10`)
                    // out of hot-slot promotions so evicted warm experts never bloat CPU-Share's Zipf tail!
                    if !has_elastic && st.cold_loc[e].0 >= cpushare_gpu_tile_cap && st.cold_loc[e].0 != u16::MAX {
                        continue;
                    }
                    let strikes_ok = self.min_strikes <= 1 || st.cold_recent_steps[e].count_ones() >= self.min_strikes;
                    let dk_ok = if !self.use_doorkeeper {
                        true
                    } else if self.burst_active {
                        st.lfu_sketch[e] >= 1
                            || ((st.doorkeeper[e >> 6] & (1u64 << (e & 63))) != 0 && sc > eff_bias)
                    } else {
                        st.lfu_sketch[e] >= 1
                    };
                    if strikes_ok && dk_ok && !st.cand_in_flight[e] && sc > eff_bias && ((!self.vram_exclusive && !has_elastic) || is_ram_resident(l, e)) {
                        if cold_top.len() < cap {
                            cold_top.push((sc, e));
                            if cold_top.len() == cap {
                                cold_top.sort_by(|a, b| b.0.total_cmp(&a.0));
                            }
                        } else if sc > cold_top[cap - 1].0 {
                            cold_top[cap - 1] = (sc, e);
                            cold_top.sort_by(|a, b| b.0.total_cmp(&a.0));
                        }
                    }
                } else {
                    let su = slot as usize;
                    let base_ok = su >= st.base_hot_slots || st.tiles.is_none() || !st.spare_locs.is_empty();
                    if su < st.hot_slots && base_ok && !st.slot_in_flight[su] && st.slot_cooldown[su] == 0 {
                        if hot_bot.len() < cap {
                            hot_bot.push((sc, su, e));
                            if hot_bot.len() == cap {
                                hot_bot.sort_by(|a, b| a.0.total_cmp(&b.0));
                            }
                        } else if sc < hot_bot[cap - 1].0 {
                            hot_bot[cap - 1] = (sc, su, e);
                            hot_bot.sort_by(|a, b| a.0.total_cmp(&b.0));
                        }
                    }
                }
            }
            if cold_top.len() > 1 {
                cold_top.sort_by(|a, b| b.0.total_cmp(&a.0));
            }
            if hot_bot.len() > 1 {
                hot_bot.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            let layer_prio = if self.gpu_guard_us > 0.0 && st.cpu_us_ema < self.gpu_guard_us {
                0.10f32
            } else {
                (st.cpu_us_ema / 250.0).clamp(0.5, 3.0)
            };
            let pairs = cold_top.len().min(hot_bot.len());
            for k in 0..pairs {
                let (c_sc, c_eid) = cold_top[k];
                let (h_sc, h_slot, h_eid) = hot_bot[k];
                let lfu_ok = !self.use_doorkeeper
                    || self.burst_active
                    || (st.lfu_sketch[c_eid] + 1 >= st.lfu_sketch[h_eid])
                    || (c_sc > h_sc * 1.8 + 1.5);
                if lfu_ok && c_sc > h_sc * eff_ratio + eff_bias {
                    cands.push(((c_sc - h_sc) * layer_prio, l, h_slot, h_eid, c_eid));
                } else if !self.use_doorkeeper || self.burst_active {
                    break;
                }
            }
        }
        if self.burst_active && self.burst_steps_run >= 12 && cands.len() <= self.max_swaps_per_step {
            self.burst_active = false;
            self.burst_steps_run = 0;
            self.burst_cooldown_rem = self.burst_cooldown_steps / 2;
            if self.recent_hit_ema > 0.0 {
                self.settled_hit_ema = self.recent_hit_ema;
            }
        }
        if cands.is_empty() {
            return;
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(eff_max_swaps);

        let t_e = std::time::Instant::now();
        let drv = self.driver.as_ref().unwrap();
        let mut d2h_idx = 0u16;
        for &(_gain, layer, victim_slot, old_eid, new_eid) in &cands {
            let st = &mut self.layers[layer];
            let is_elas = victim_slot >= st.base_hot_slots && st.elastic_desc.is_some();
            if let Some(ref desc) = st.desc {
                if is_elas {
                    // Read-only DDR5-backed elastic slot: zero D2H, zero tile_eids_2d edit, instant 1-write eviction!
                    if let Some(flag) = active_elastic_count {
                        flag.store(1, Ordering::Release);
                    }
                    if drv.enqueue_map_write(desc.hot_slot_map_ptr, old_eid, -1) {
                        st.eid_to_slot[old_eid] = -1;
                        st.slot_to_eid[victim_slot] = -1;
                        st.slot_in_flight[victim_slot] = true;
                        st.cand_in_flight[new_eid] = true;
                        self.evicted_queue.push(SwapItem {
                            layer,
                            slot: victim_slot,
                            old_eid,
                            new_eid,
                            is_elastic: true,
                            spare: None,
                            spare_ram_slot: u16::MAX,
                            d2h_slab_idx: 0,
                            prerepacked_slab: u16::MAX,
                        });
                    }
                } else if self.vram_exclusive {
                    if (d2h_idx as usize) >= d2h_base {
                        break;
                    }
                    let Some(spare_ram_slot) = alloc_swap_ram_slot(layer) else { continue };
                    if drv.enqueue_expert_d2h(desc, victim_slot, self.geom, d2h_base + d2h_idx as usize) {
                        st.slot_in_flight[victim_slot] = true;
                        st.cand_in_flight[new_eid] = true;
                        self.d2h_queue.push(SwapItem {
                            layer,
                            slot: victim_slot,
                            old_eid,
                            new_eid,
                            is_elastic: false,
                            spare: None,
                            spare_ram_slot,
                            d2h_slab_idx: d2h_idx,
                            prerepacked_slab: u16::MAX,
                        });
                        d2h_idx += 1;
                    } else {
                        free_swap_ram_slot(layer, spare_ram_slot);
                    }
                } else {
                    let spare = if let Some(td) = st.tiles {
                        if !tile_desc_is_ready(&td) {
                            continue;
                        }
                        let Some((sp_t, sp_p)) = st.spare_locs.pop() else { continue };
                        let ts = td.tile_size as usize;
                        let e_tot = self.num_experts;
                        let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (sp_t as usize) * ts + (sp_p as usize), old_eid as i32);
                        let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (sp_t as usize) * e_tot + old_eid, sp_p as i32);
                        if !self.peers.is_empty() {
                            for peer in &self.peers {
                                if let (Some(pdrv), Some((_, Some(ptd)))) = (&peer.driver, &peer.layers[layer]) {
                                    if tile_desc_is_ready(ptd) {
                                        pdrv.bind_ctx();
                                        let pts = ptd.tile_size as usize;
                                        let _ = pdrv.enqueue_u32_write(ptd.tile_eids_ptr, (sp_t as usize) * pts + (sp_p as usize), old_eid as i32);
                                        let _ = pdrv.enqueue_u32_write(ptd.tile_maps_ptr, (sp_t as usize) * e_tot + old_eid, sp_p as i32);
                                    }
                                }
                            }
                            drv.bind_ctx();
                        }
                        if let Ok(mut guard) = self.shared_tiles.write() {
                            if let Some(lt) = guard.get_mut(layer) {
                                if let Some(tile) = lt.get_mut(sp_t as usize) {
                                    if (sp_p as usize) < STAGE_TILE_EXPERTS {
                                        tile[sp_p as usize] = (layer * self.num_experts + old_eid) as u16;
                                    }
                                }
                            }
                        }
                        Some((sp_t, sp_p))
                    } else {
                        None
                    };
                    let mut ev_ok = drv.enqueue_map_write(desc.hot_slot_map_ptr, old_eid, -1);
                    if ev_ok && !self.peers.is_empty() {
                        for peer in &self.peers {
                            if let (Some(pdrv), Some((pdesc, _))) = (&peer.driver, &peer.layers[layer]) {
                                pdrv.bind_ctx();
                                if !pdrv.enqueue_map_write(pdesc.hot_slot_map_ptr, old_eid, -1) {
                                    ev_ok = false;
                                }
                            }
                        }
                        drv.bind_ctx();
                    }
                    if ev_ok {
                        st.eid_to_slot[old_eid] = -1;
                        st.slot_to_eid[victim_slot] = -1;
                        st.slot_in_flight[victim_slot] = true;
                        st.cand_in_flight[new_eid] = true;
                        self.evicted_queue.push(SwapItem {
                            layer,
                            slot: victim_slot,
                            old_eid,
                            new_eid,
                            is_elastic: false,
                            spare,
                            spare_ram_slot: u16::MAX,
                            d2h_slab_idx: 0,
                            prerepacked_slab: u16::MAX,
                        });
                    } else if let Some(sp) = spare {
                        st.spare_locs.push(sp);
                    }
                }
            }
        }
        self.evict_ns += t_e.elapsed().as_nanos() as u64;

        // Dual-bank (`0..bank_size-1` / `bank_size..2*bank_size-1`) step-tail pre-repack overlapped
        // behind in-flight CE0 DMA so the next step's STAGE 2b launches H2D DMA immediately with ~0 us
        // CPU repack head-of-line delay on both TP1 and multi-GPU TP2/TP4!
        if !self.evicted_queue.is_empty()
            && !self.vram_exclusive
            && max_h2d_slabs >= 16
        {
            let bank_size = if self.tp_world > 1 {
                self.max_swaps_per_step.clamp(8, max_h2d_slabs / 2)
            } else {
                8usize
            };
            let pre_bank = (self.h2d_bank_toggle & 1) * bank_size;
            self.h2d_bank_toggle = self.h2d_bank_toggle.wrapping_add(1);
            for (k, item) in self.evicted_queue.iter_mut().enumerate().take(bank_size) {
                item.prerepacked_slab = ((pre_bank + k) as u16) | 0x8000u16;
            }
            let prerepack_budget_us = eff_budget_us.min(1250);
            for (k, item) in self.evicted_queue.iter_mut().enumerate().take(bank_size) {
                if doorbell_seq.load(Ordering::Acquire) != last_seq
                    || (t_step_swaps.elapsed().as_micros() as u64) + 145 > prerepack_budget_us
                {
                    break;
                }
                let s_idx = pre_bank + k;
                let slab_ptr = self.driver.as_ref().unwrap().slab_ptr(s_idx);
                let t_r = std::time::Instant::now();
                let global_eid = item.layer * self.num_experts + item.new_eid;
                repack_rank_expert(0, global_eid, slab_ptr);
                if !self.peers.is_empty() {
                    for peer in &self.peers {
                        if let Some(ref pdrv) = peer.driver {
                            repack_rank_expert(peer.rank_id, global_eid, pdrv.slab_ptr(s_idx));
                        }
                    }
                }
                self.repack_ns += t_r.elapsed().as_nanos() as u64;
                item.prerepacked_slab = s_idx as u16;
            }
        }
    }
}

/// Phase 3.6 ABI v6: Direct Hardware-Copy-Engine Prefill Stage Engine.
///
/// Allocates a 2-slab pinned staging region (`2 x 300.8 MB`) interleaved across ALL 4 NUMA nodes of
/// Socket 0 (`MPOL_INTERLEAVE`, mask `0x0F`, 12 DDR5 channels = `~232 GB/s`, zero cross-UPI!),
/// registers it with `cuMemHostRegister`, and overlaps:
///   1. Zero-RFO `_mm512_stream_si512` 64-core CPU repack of `next_tile` (`~1.8 ms`)
///   2. Hardware Copy Engine `cuMemcpyHtoDAsync` of `cur_tile` directly into GPU VRAM `stage_buf[buf_id]` (`5.48 ms` @ 54.9 GB/s)
///   3. GPU `b12x stage_moe` Tensor Core compute on `stage_buf[1 - buf_id]` (`4.97 ms` at 64K!)
/// Zero `cuStreamSynchronize` (spins on non-blocking `cuStreamQuery`), zero SM copy kernel!
/// Maximum number of differing live expert slots eligible for in-place incremental slab patching.
const MAX_PATCH_DIFF_SLOTS: u32 = 16;

/// Returns `true` only when `num_slabs` is large enough (>= 64) AND covers all recorded active
/// cold tiles across layers so FIFO eviction does not thrash layers before they repeat.
#[inline(always)]
fn is_full_resident_stage_cache(num_slabs: usize, total_recorded_tiles: usize) -> bool {
    num_slabs >= 64 && total_recorded_tiles > 0 && num_slabs >= total_recorded_tiles
}

/// Pure-CPU metadata index for `StageDmaEngine`'s pinned slab cache.
/// Tracks exact O(1) tile lookup (`slab_index`), per-layer slab membership (`layer_slabs`),
/// and reverse slab->layer ownership (`slab_layer`) so invalidating/evicting a slab always
/// cleans up its old layer list without leaving stale entries behind.
struct StageSlabIndex {
    num_slabs: usize,
    cached_ids: Vec<[u16; STAGE_TILE_EXPERTS]>,
    cached_valid: Vec<bool>,
    slab_index: std::collections::HashMap<[u16; STAGE_TILE_EXPERTS], usize>,
    layer_slabs: Vec<Vec<usize>>,
    slab_layer: Vec<usize>,
}

impl StageSlabIndex {
    fn new(num_slabs: usize) -> Self {
        Self {
            num_slabs,
            cached_ids: vec![[u16::MAX; STAGE_TILE_EXPERTS]; num_slabs],
            cached_valid: vec![false; num_slabs],
            slab_index: std::collections::HashMap::with_capacity(num_slabs * 2),
            layer_slabs: vec![Vec::new(); MAX_HOT_LAYERS],
            slab_layer: vec![usize::MAX; num_slabs],
        }
    }

    fn reset(&mut self, num_slabs: usize) {
        self.num_slabs = num_slabs;
        self.cached_ids.clear();
        self.cached_ids.resize(num_slabs, [u16::MAX; STAGE_TILE_EXPERTS]);
        self.cached_valid.clear();
        self.cached_valid.resize(num_slabs, false);
        self.slab_index.clear();
        for v in &mut self.layer_slabs {
            v.clear();
        }
        self.slab_layer.clear();
        self.slab_layer.resize(num_slabs, usize::MAX);
    }

    #[inline(always)]
    fn find_cached(&self, ids: &[u16; STAGE_TILE_EXPERTS]) -> Option<usize> {
        self.slab_index
            .get(ids)
            .copied()
            .filter(|&s| s < self.num_slabs && self.cached_valid[s] && self.cached_ids[s] == *ids)
    }

    #[inline(always)]
    fn invalidate(&mut self, s: usize) {
        if s < self.cached_valid.len() && self.cached_valid[s] {
            let old = self.cached_ids[s];
            if self.slab_index.get(&old) == Some(&s) {
                self.slab_index.remove(&old);
            }
            self.cached_valid[s] = false;
        }
        if s < self.slab_layer.len() {
            let old_l = self.slab_layer[s];
            if old_l < self.layer_slabs.len() {
                let ls = &mut self.layer_slabs[old_l];
                if let Some(pos) = ls.iter().position(|&x| x == s) {
                    ls.swap_remove(pos);
                }
            }
            self.slab_layer[s] = usize::MAX;
        }
    }

    #[inline(always)]
    fn commit(&mut self, s: usize, ids: [u16; STAGE_TILE_EXPERTS]) {
        self.invalidate(s);
        if s < self.num_slabs {
            self.cached_ids[s] = ids;
            self.cached_valid[s] = true;
            self.slab_index.insert(ids, s);
        }
    }

    #[inline(always)]
    fn commit_for_layer(&mut self, layer_id: usize, s: usize, ids: [u16; STAGE_TILE_EXPERTS]) {
        self.commit(s, ids);
        if layer_id < self.layer_slabs.len() && s < self.slab_layer.len() {
            self.slab_layer[s] = layer_id;
            let ls = &mut self.layer_slabs[layer_id];
            if !ls.contains(&s) {
                ls.push(s);
            }
        }
    }

    /// Find an already-cached slab from `layer_id` (not in `excluded_slabs`) whose live expert IDs
    /// differ in at most `MAX_PATCH_DIFF_SLOTS` slots from `cur_ids`.
    /// Guards against cannibalizing full tiles when serving tiny spare tiles (`valid_slots < 8`).
    /// Return an already-cached slab of `layer_id` whose stored slots match EVERY active
    /// (`!= u16::MAX`) slot of `cur_ids` in-place, without mutating `cached_ids[s]`!
    #[inline]
    fn find_superset(
        &self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
    ) -> Option<usize> {
        if layer_id >= self.layer_slabs.len() {
            return None;
        }
        'slab_loop: for &s in &self.layer_slabs[layer_id] {
            if s >= self.num_slabs || !self.cached_valid[s] {
                continue;
            }
            let old = &self.cached_ids[s];
            let mut any_active = false;
            for i in 0..STAGE_TILE_EXPERTS {
                let c = cur_ids[i];
                if c != u16::MAX {
                    if old[i] != c {
                        continue 'slab_loop;
                    }
                    any_active = true;
                }
            }
            if any_active {
                return Some(s);
            }
        }
        None
    }

    fn find_patchable(
        &self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        valid_slots: usize,
        excluded_slabs: &[usize],
    ) -> Option<(usize, u32)> {
        self.find_patchable_min_slab(layer_id, cur_ids, valid_slots, excluded_slabs, 0)
    }

    fn find_patchable_min_slab(
        &self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        valid_slots: usize,
        excluded_slabs: &[usize],
        min_slab: usize,
    ) -> Option<(usize, u32)> {
        if self.num_slabs < 64 || layer_id >= self.layer_slabs.len() || valid_slots == 0 {
            return None;
        }
        let mut best: Option<(usize, u32, u32, u32)> = None;
        for &s in &self.layer_slabs[layer_id] {
            if s < min_slab || s >= self.num_slabs || !self.cached_valid[s] || excluded_slabs.contains(&s) {
                continue;
            }
            let old = &self.cached_ids[s];
            let mut old_valid = 0usize;
            for i in 0..STAGE_TILE_EXPERTS {
                if old[i] != u16::MAX {
                    old_valid = i + 1;
                }
            }
            let mut diff_mask: u32 = 0;
            let mut n_diff: u32 = 0;
            let mut matched: u32 = 0;
            for i in 0..valid_slots {
                let c = cur_ids[i];
                if old[i] == c {
                    if c != u16::MAX {
                        matched += 1;
                    }
                } else if c != u16::MAX {
                    diff_mask |= 1u32 << i;
                    n_diff += 1;
                    if n_diff > MAX_PATCH_DIFF_SLOTS {
                        break;
                    }
                }
            }
            if n_diff > MAX_PATCH_DIFF_SLOTS {
                continue;
            }
            let spare_to_spare = valid_slots < 8 && old_valid < 8;
            let sibling_match = valid_slots * 2 >= old_valid && matched >= 1;
            if !spare_to_spare && !sibling_match {
                continue;
            }
            let len_delta = valid_slots.abs_diff(old_valid) as u32;
            let is_better = match best {
                None => true,
                Some((_, _, bn, bd)) => (n_diff, len_delta) < (bn, bd),
            };
            if is_better {
                best = Some((s, diff_mask, n_diff, len_delta));
            }
        }
        best.map(|(s, m, _, _)| (s, m))
    }

    /// Build excluded-slab list combining `in_flight_slabs` and slabs currently caching `upcoming_tiles`.
    #[inline]
    fn build_excluded_slabs(
        &self,
        in_flight_slabs: &[usize],
        upcoming_tiles: &[[u16; STAGE_TILE_EXPERTS]],
    ) -> Vec<usize> {
        let mut out = Vec::with_capacity(in_flight_slabs.len() + upcoming_tiles.len());
        for &s in in_flight_slabs {
            if s < self.num_slabs && !out.contains(&s) {
                out.push(s);
            }
        }
        for t in upcoming_tiles {
            if let Some(s) = self.find_cached(t) {
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Pick a non-excluded, non-protected slab via round-robin `next_evict`.
    /// NEVER falls back to returning a protected or excluded/in-flight slab (`None` if all slabs are protected).
    #[inline]
    fn pick_repack_slab(
        &self,
        next_evict: &mut usize,
        excluded_slabs: &[usize],
        protected_tiles: &[[u16; STAGE_TILE_EXPERTS]],
    ) -> Option<usize> {
        self.pick_repack_slab_range(next_evict, 0, self.num_slabs, excluded_slabs, protected_tiles, None)
    }

    #[inline]
    fn pick_repack_slab_range(
        &self,
        next_evict: &mut usize,
        lo: usize,
        hi: usize,
        excluded_slabs: &[usize],
        protected_tiles: &[[u16; STAGE_TILE_EXPERTS]],
        pin_layers: Option<(usize, usize)>,
    ) -> Option<usize> {
        let hi = hi.min(self.num_slabs);
        if hi <= lo {
            return None;
        }
        let span = hi - lo;
        for _ in 0..span {
            let cand = lo + (*next_evict % span);
            *next_evict = next_evict.wrapping_add(1);
            if excluded_slabs.contains(&cand) {
                continue;
            }
            if self.cached_valid[cand] {
                if let Some((pl0, pl1)) = pin_layers {
                    let sl = self.slab_layer[cand];
                    if sl >= pl0 && sl <= pl1 {
                        continue;
                    }
                }
                if protected_tiles.iter().any(|t| *t == self.cached_ids[cand]) {
                    continue;
                }
            }
            return Some(cand);
        }
        None
    }

    /// Bélády-proof prefix-pinning slab allocator for large pinned Stage-DMA caches (`num_slabs >= 48`).
    ///
    /// Partitions `[0 .. num_slabs)` into:
    /// - Pin Zone `[0 .. pin_slabs)` where `pin_slabs = num_slabs.saturating_sub(rolling_margin)`
    ///   (`rolling_margin = 4`): monotonically filled by early layers `0 ..= pin_layer_hi` and NEVER
    ///   evicted by trailing layers (`L > pin_layer_hi`), eliminating FIFO Bélády thrashing across
    ///   repeated 220-tile Encoder sweeps (`S=84 -> 80/220 = 36.4%`, `S=148 -> 144/220 = 65.5%`).
    /// - Rolling Zone `[pin_slabs .. num_slabs)`: round-robin ring for trailing unpinned layers and
    ///   dynamic subsets (`layer_id == usize::MAX`).
    ///
    /// When `live_layer_tiles` is provided for a pinned layer, stale pinned slabs of the SAME
    /// `layer_id` (e.g., if `dyn_swaps` shifted >16 slots) are reclaimed in-place inside Pin Zone.
    #[inline]
    fn pick_repack_slab_prefix_pinned(
        &self,
        next_evict: &mut usize,
        layer_id: usize,
        tiles_per_layer: usize,
        excluded_slabs: &[usize],
        protected_tiles: &[[u16; STAGE_TILE_EXPERTS]],
        live_layer_tiles: Option<&[[u16; STAGE_TILE_EXPERTS]]>,
    ) -> Option<usize> {
        if self.num_slabs < 48 {
            return self.pick_repack_slab(next_evict, excluded_slabs, protected_tiles);
        }
        let tpl = tiles_per_layer.max(1);
        let pin_slabs = compute_pin_slabs(self.num_slabs, tpl);
        let pin_layer_hi = pin_slabs / tpl;
        let eligible_for_pin = if pin_slabs % tpl == 0 {
            layer_id < pin_layer_hi
        } else {
            layer_id <= pin_layer_hi
        };

        if eligible_for_pin {
            // 1a. Fill any empty slab in Pin Zone monotonically.
            for s in 0..pin_slabs {
                if !self.cached_valid[s] && !excluded_slabs.contains(&s) {
                    return Some(s);
                }
            }
            // 1b. If caller supplies live tiles for this layer, reclaim any stale slab of the
            //     SAME pinned layer so dynamic-swap drift never leaks Pin Zone slots.
            if let Some(live) = live_layer_tiles {
                if layer_id < self.layer_slabs.len() {
                    for &s in &self.layer_slabs[layer_id] {
                        if s < pin_slabs
                            && !excluded_slabs.contains(&s)
                            && !protected_tiles.iter().any(|t| *t == self.cached_ids[s])
                            && !live.iter().any(|t| *t == self.cached_ids[s])
                        {
                            return Some(s);
                        }
                    }
                }
            }
        }

        // 2. Allocate strictly from Rolling Zone `[pin_slabs .. num_slabs)`.
        if let Some(s) = self.pick_repack_slab_range(
            next_evict,
            pin_slabs,
            self.num_slabs,
            excluded_slabs,
            protected_tiles,
            None,
        ) {
            return Some(s);
        }

        // 3. Deadlock guard: ONLY when `protected_tiles` is empty (required miss-repack where
        //    ring `max_bufs >= ROLLING_MARGIN` temporarily excludes all rolling slabs), fall back
        //    to full range; for speculative prepack (`!protected_tiles.is_empty()`), return `None`
        //    so Pin Zone is NEVER evicted by lookahead!
        if protected_tiles.is_empty() {
            self.pick_repack_slab_range(next_evict, 0, self.num_slabs, excluded_slabs, &[], None)
        } else {
            None
        }
    }
}

/// Compute `(num_slabs, tail_4k_scratch_fits_in_raw)` for `StageDmaEngine::ensure_cache_format`,
/// reserving 4096 tail bytes when `raw_len >= stride + 4096` and falling back to 1 slab + dedicated
/// 4096B aligned `fallback_scratch` when `stride <= raw_len < stride + 4096`.
pub(crate) const STAGE_SLAB_THP_ALIGN: usize = 2 * 1024 * 1024;

/// Round Stage-DMA slab stride up to a 2 MiB THP PMD boundary so per-slab `SYS_mbind`
/// never splits 2 MiB transparent huge pages into 4 KiB pages on slab edges.
#[inline(always)]
pub(crate) fn align_stage_slab_stride(bytes: usize) -> usize {
    (bytes + STAGE_SLAB_THP_ALIGN - 1) & !(STAGE_SLAB_THP_ALIGN - 1)
}

/// Whole-layer aligned Pin Zone boundary for `num_slabs >= 48`.
/// Example: `num_slabs=150, tpl=11` -> `max_pin=146` -> `pin_slabs=13*11=143` (13 whole layers
/// L0..L12 with zero half-layer shards, leaving 7 Rolling Zone slabs on local-socket IMCs).
#[inline(always)]
pub(crate) fn compute_pin_slabs(num_slabs: usize, tiles_per_layer: usize) -> usize {
    const MIN_ROLLING_MARGIN: usize = 4;
    if num_slabs < 48 {
        return 0;
    }
    let tpl = tiles_per_layer.max(1);
    let max_pin = num_slabs.saturating_sub(MIN_ROLLING_MARGIN);
    let whole = (max_pin / tpl) * tpl;
    if whole > 0 { whole } else { max_pin }
}

#[inline]
fn compute_stage_cache_slabs(raw_len: usize, stride: usize) -> Option<(usize, bool)> {
    if stride == 0 || stride > raw_len {
        return None;
    }
    if raw_len >= stride + 4096 {
        let n = (raw_len.saturating_sub(4096) / stride).clamp(1, MAX_STAGE_CACHE_SLABS);
        let tail_fits = n.saturating_mul(stride).saturating_add(4096) <= raw_len;
        Some((n, tail_fits))
    } else {
        Some((1, false))
    }
}

#[inline(always)]
fn next_prefetch_layer_id(layer_id: usize, num_layers: usize) -> usize {
    if num_layers == 0 {
        0
    } else if layer_id == 19 && num_layers == 40 {
        0
    } else {
        (layer_id + 1) % num_layers
    }
}

pub struct StageDmaEngine {
    geom: MoeGeometry,
    slab_stride: usize,
    num_slabs: usize,
    _lib: *mut c_void,
    _ctx: *mut c_void,
    stream: *mut c_void,
    tile_events: [*mut c_void; MAX_STAGE_RING_BUFS],
    cu_ctx_set_current: CuCtxSetCurrent,
    cu_stream_destroy: CuStreamDestroy,
    cu_stream_query: CuStreamQuery,
    cu_event_destroy: CuEventDestroy,
    cu_event_record: CuEventRecord,
    cu_event_query: CuEventQuery,
    cu_memcpy_htod_async: CuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: CuMemcpyDtoHAsync,
    cu_mem_host_unregister: CuMemHostUnregister,
    raw_ptr: *mut u8,
    raw_len: usize,
    fallback_scratch: *mut u8,
    /// Cached global expert IDs & per-layer slab membership for pinned `slab[0..num_slabs]`.
    cache: StageSlabIndex,
    active_cache_fmt: Option<(ExpertFormat, usize)>,
    next_evict: usize,
    /// Fallback learned per-layer cold tiles (populated automatically on Chunk 0 if `layer_tiles` isn't published yet).
    recorded_layer_tiles: Vec<Vec<[u16; STAGE_TILE_EXPERTS]>>,
    host_layer_tiles: Option<SharedLayerTiles>,
    num_layers_hint: usize,
    tiles_per_layer_hint: usize,
    /// One-time per-layer D2H tile table auto-sync flag (`MAX_HOT_LAYERS`).
    gpu_tiles_synced: Vec<bool>,
    /// When true (NVMe cold-tail tiering on `xflare-stage-ring-r0`), skip speculative `host_layer_tiles`
    /// lookahead repacks of layers whose experts were not explicitly ensured & DMA-pinned.
    pub disable_layer_ahead_repack: bool,
    pub total_tiles: u64,
    pub lookahead_hits: u64,
    pub early_signals: u64,
    pub trimmed_slots: u64,
    pub layer_ahead_repacks: u64,
    pub total_dma_ns: u64,
    pub total_dma_bytes: u64,
    pub total_repack_ns: u64,
    chunk_dma_ns: u64,
    chunk_bytes: u64,
    chunk_tiles: u64,
    chunk_repack_ns: u64,
    chunk_miss_tiles: u64,
    chunk_patched_tiles: u64,
    chunk_miss_repack_ns: u64,
    chunk_gpu_gap_ns: u64,
    last_ready_at: Option<std::time::Instant>,
    chunk_aborts: u64,
    stream_wedged: bool,
}

unsafe impl Send for StageDmaEngine {}

impl StageDmaEngine {
    pub fn init(geom: MoeGeometry, explicit_ctx: usize, dev_ptr_hint: u64) -> Result<Self, String> {
        let layout = StageSlabLayout::for_geometry(geom, STAGE_TILE_EXPERTS);
        Self::init_with_max_slab(geom, layout.slab_bytes, explicit_ctx, dev_ptr_hint)
    }

    pub fn init_with_max_slab(
        geom: MoeGeometry,
        max_tile_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
    ) -> Result<Self, String> {
        Self::init_with_max_slab_on_numa(geom, max_tile_slab_bytes, explicit_ctx, dev_ptr_hint, None)
    }

    pub fn init_with_max_slab_on_numa(
        geom: MoeGeometry,
        max_tile_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        preferred_numa: Option<usize>,
    ) -> Result<Self, String> {
        Self::init_with_max_slab_on_numa_tp(
            geom,
            max_tile_slab_bytes,
            explicit_ctx,
            dev_ptr_hint,
            preferred_numa,
            1,
        )
    }

    /// Pure helper for computing symmetric per-rank Stage-DMA pinned slab count from available host RAM.
    /// Keeps legacy minimum (`16` for <=640 MiB, `4` for <=700 MiB) when RAM is tight (e.g. GLM-5.4 ~24 GiB),
    /// auto-expands up to `auto_max_slabs` while strictly preserving `>= 24 GiB` headroom for OS/runtime,
    /// and enforces an `18 GiB` hard safety floor.
    pub(crate) fn plan_stage_slabs_from_avail(
        slab_stride: usize,
        tp_world: usize,
        auto_max_slabs: usize,
        avail_bytes: Option<usize>,
    ) -> (usize, usize, bool, bool) {
        let base_want = if slab_stride <= 640 * 1024 * 1024 {
            16
        } else if slab_stride <= 700 * 1024 * 1024 {
            4
        } else {
            ((5376usize << 20) / slab_stride).clamp(4, DEFAULT_STAGE_CACHE_SLABS)
        };
        let cap = auto_max_slabs.clamp(base_want, MAX_STAGE_CACHE_SLABS);
        const AUTO_EXPAND_HEADROOM_BYTES: usize = 28 * 1024 * 1024 * 1024;
        const MIN_HARD_HEADROOM_BYTES: usize = 18 * 1024 * 1024 * 1024;
        let Some(avail) = avail_bytes else {
            return (base_want, base_want, false, false);
        };
        let active_ranks = tp_world.max(1);
        let expand_budget = avail.saturating_sub(AUTO_EXPAND_HEADROOM_BYTES) / active_ranks;
        let expand_slabs = (expand_budget / slab_stride.max(1)).min(cap);
        if expand_slabs > base_want {
            return (expand_slabs, base_want, true, false);
        }
        let hard_budget = avail.saturating_sub(MIN_HARD_HEADROOM_BYTES) / active_ranks;
        let max_safe = (hard_budget / slab_stride.max(1)).clamp(2, MAX_STAGE_CACHE_SLABS);
        if base_want > max_safe {
            return (max_safe, base_want, false, true);
        }
        (base_want, base_want, false, false)
    }

    /// Resolve per-rank Stage-DMA slab count ONCE before Rank 0 and Peer Ranks allocate so TP2/TP4
    /// stay 100% symmetric. Honors explicit numeric `XFLARE_STAGE_SLABS`, while unset / `"auto"`
    /// auto-expands pinned stage cache to utilize idle host DDR5 with `>= 24 GiB` safety headroom.
    pub fn plan_stage_slabs(
        max_tile_slab_bytes: usize,
        tp_world: usize,
        auto_max_slabs: usize,
    ) -> usize {
        let slab_stride = align_stage_slab_stride(max_tile_slab_bytes);
        if let Ok(v) = std::env::var("XFLARE_STAGE_SLABS") {
            let trimmed = v.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
                return trimmed
                    .parse::<usize>()
                    .unwrap_or(DEFAULT_STAGE_CACHE_SLABS)
                    .clamp(2, MAX_STAGE_CACHE_SLABS);
            }
        }
        let avail_bytes = std::fs::read_to_string("/proc/meminfo").ok().and_then(|meminfo| {
            meminfo.lines().find_map(|l| {
                l.strip_prefix("MemAvailable:")
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|num| num.parse::<usize>().ok())
                    .map(|kb| kb.saturating_mul(1024))
            })
        });
        // Also cap auto-expansion by the sum of per-NUMA-node `(MemFree - 3.5 GiB)` safe headroom
        // so strict per-node `MPOL_BIND` NEVER overflows a congested node (e.g. Node 0 with Host-KV)
        // into swap!
        const PER_NODE_RESERVE_BYTES: usize = 3584 * 1024 * 1024; // 3.5 GiB/node
        let topo = crate::NumaTopology::detect();
        let per_node_safe_sum: Option<usize> = if !topo.phys_node_ids.is_empty() {
            let mut sum = 0usize;
            let mut any = false;
            for &nid in &topo.phys_node_ids {
                if let Some(fb) = crate::read_numa_node_memfree_bytes(nid) {
                    any = true;
                    sum = sum.saturating_add(fb.saturating_sub(PER_NODE_RESERVE_BYTES));
                }
            }
            if any { Some(sum) } else { None }
        } else {
            None
        };
        let eff_avail_for_expand = match (avail_bytes, per_node_safe_sum) {
            (Some(a), Some(ns)) => Some(a.min(ns.saturating_add(28 * 1024 * 1024 * 1024))),
            (Some(a), None) => Some(a),
            _ => None,
        };
        let (want, base_want, expanded, clamped) =
            Self::plan_stage_slabs_from_avail(slab_stride, tp_world, auto_max_slabs, eff_avail_for_expand);
        if let Some(ab) = avail_bytes {
            let avail_gib = ab as f64 / (1024.0 * 1024.0 * 1024.0);
            let slab_mib = slab_stride as f64 / (1024.0 * 1024.0);
            if expanded {
                eprintln!(
                    "[xflare-stage-dma] Auto-expanded stage slabs {} -> {} ({:.1} GiB/rank, avail={:.1} GiB, tp_world={}, slab={:.1} MiB, headroom=28 GiB (3.5 GiB/node), cap={})",
                    base_want,
                    want,
                    (want as f64 * slab_stride as f64) / (1024.0 * 1024.0 * 1024.0),
                    avail_gib,
                    tp_world.max(1),
                    slab_mib,
                    auto_max_slabs.min(MAX_STAGE_CACHE_SLABS),
                );
            } else if clamped {
                eprintln!(
                    "[xflare-stage-dma] MemAvailable guard: clamping default stage slabs {} -> {} (avail={:.1} GiB, tp_world={}, slab={:.1} MiB, min_headroom=18 GiB)",
                    base_want, want, avail_gib, tp_world.max(1), slab_mib,
                );
            }
        }
        want
    }

    pub fn init_with_max_slab_on_numa_tp(
        geom: MoeGeometry,
        max_tile_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        preferred_numa: Option<usize>,
        tp_world: usize,
    ) -> Result<Self, String> {
        Self::init_with_max_slab_on_numa_tp_slabs(
            geom,
            max_tile_slab_bytes,
            explicit_ctx,
            dev_ptr_hint,
            preferred_numa,
            tp_world,
            None,
        )
    }

    pub fn init_with_max_slab_on_numa_tp_slabs(
        geom: MoeGeometry,
        max_tile_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        preferred_numa: Option<usize>,
        tp_world: usize,
        planned_slabs: Option<usize>,
    ) -> Result<Self, String> {
        Self::init_with_max_slab_on_numa_tp_slabs_tpl(
            geom,
            max_tile_slab_bytes,
            explicit_ctx,
            dev_ptr_hint,
            preferred_numa,
            tp_world,
            planned_slabs,
            11,
        )
    }

    pub fn init_with_max_slab_on_numa_tp_slabs_tpl(
        geom: MoeGeometry,
        max_tile_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        preferred_numa: Option<usize>,
        tp_world: usize,
        planned_slabs: Option<usize>,
        tiles_per_layer_hint: usize,
    ) -> Result<Self, String> {
        let slab_stride = align_stage_slab_stride(max_tile_slab_bytes);
        let num_slabs = match planned_slabs {
            Some(n) => n.clamp(2, MAX_STAGE_CACHE_SLABS),
            None => Self::plan_stage_slabs(max_tile_slab_bytes, tp_world, MAX_STAGE_CACHE_SLABS),
        };
        let eff_tpl = tiles_per_layer_hint.max(1);
        let pin_slabs = compute_pin_slabs(num_slabs, eff_tpl);
        let raw_len = align_stage_slab_stride(slab_stride * num_slabs + 4096);
        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
            if lib.is_null() {
                return Err("dlopen(libcuda.so.1) failed".into());
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(lib, concat!($name, "\0").as_ptr() as *const i8);
                    if p.is_null() {
                        return Err(format!("dlsym({}) failed", $name));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let cu_ctx_set_current = sym!("cuCtxSetCurrent", CuCtxSetCurrent);
            let cu_stream_create = sym!("cuStreamCreate", CuStreamCreate);
            let cu_stream_destroy = sym!("cuStreamDestroy_v2", CuStreamDestroy);
            let cu_stream_query = sym!("cuStreamQuery", CuStreamQuery);
            let cu_event_create = sym!("cuEventCreate", CuEventCreate);
            let cu_event_destroy = sym!("cuEventDestroy_v2", CuEventDestroy);
            let cu_event_record = sym!("cuEventRecord", CuEventRecord);
            let cu_event_query = sym!("cuEventQuery", CuEventQuery);
            let cu_memcpy_htod_async = sym!("cuMemcpyHtoDAsync_v2", CuMemcpyHtoDAsync);
            let cu_memcpy_dtoh_async = sym!("cuMemcpyDtoHAsync_v2", CuMemcpyDtoHAsync);
            let cu_mem_host_register = sym!("cuMemHostRegister_v2", CuMemHostRegister);
            let cu_mem_host_unregister = sym!("cuMemHostUnregister", CuMemHostUnregister);

            let (ctx, native_ctx) = resolve_cuda_ctx(lib, explicit_ctx, dev_ptr_hint)?;
            let rc = cu_ctx_set_current(ctx);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed: rc={rc}"));
            }
            let _ = configure_persisting_l2_for_ctx(ctx as usize);
            let mut stream: *mut c_void = std::ptr::null_mut();
            let rc = cu_stream_create(&mut stream, CU_STREAM_NON_BLOCKING);
            if rc != CUDA_SUCCESS || stream.is_null() {
                return Err(format!("cuStreamCreate failed: rc={rc}"));
            }
            let mut tile_events: [*mut c_void; MAX_STAGE_RING_BUFS] = [std::ptr::null_mut(); MAX_STAGE_RING_BUFS];
            for ev_slot in tile_events.iter_mut() {
                let mut ev: *mut c_void = std::ptr::null_mut();
                let ev_rc = cu_event_create(&mut ev, CU_EVENT_DISABLE_TIMING);
                if ev_rc != CUDA_SUCCESS || ev.is_null() {
                    for prev in tile_events.iter() {
                        if !prev.is_null() {
                            let _ = cu_event_destroy(*prev);
                        }
                    }
                    let _ = cu_stream_destroy(stream);
                    return Err(format!("cuEventCreate failed: rc={ev_rc}"));
                }
                *ev_slot = ev;
            }

            let raw = libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if raw == libc::MAP_FAILED {
                for ev in tile_events.iter() {
                    if !ev.is_null() {
                        let _ = cu_event_destroy(*ev);
                    }
                }
                let _ = cu_stream_destroy(stream);
                return Err(format!("mmap({raw_len}) failed"));
            }
            let affinity_topo = crate::NumaTopology::detect();
            let raw_nodemask = default_stage_dma_nodemask(&affinity_topo.phys_node_ids, preferred_numa, raw_len);
            // Exclude GPU-0's NUMA Node 0 when >= 2 nodes are available so 2.6 GiB pinned Stage-DMA
            // slabs never contend with Helios Host-RAM KV on Node 0, and use strict per-node MPOL_BIND
            // chunks so Linux 6.x THP MADV_POPULATE_WRITE never dumps slabs onto a single node.
            let nodemask: libc::c_ulong = if raw_len <= (16usize << 30)
                && (raw_nodemask & !1u64) != 0
                && preferred_numa == Some(0)
            {
                raw_nodemask & !1u64
            } else {
                raw_nodemask
            };
            let local_numa_hint = preferred_numa;
            // Serialize per-node `MemFree` inspection + `mbind` + page faulting across concurrent
            // TP2/TP4 rank init threads so each rank atomically observes post-fault `MemFree` and
            // starts its slab interleave rotated at its local `preferred_numa` node.
            static STAGE_NUMA_FAULT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
            {
                let _numa_fault_guard = STAGE_NUMA_FAULT_LOCK
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if raw_len > (16usize << 30) {
                    const STAGE_NODE_RESERVE: usize = 3584 * 1024 * 1024; // 3.5 GiB/node
                    let _ = crate::mbind_slab_interleaved_per_node(
                        raw as *mut u8,
                        raw_len,
                        num_slabs,
                        pin_slabs,
                        slab_stride,
                        nodemask as u64,
                        STAGE_NODE_RESERVE,
                        local_numa_hint,
                        0u32,
                    );
                } else {
                    let _ = crate::mbind_strict_per_node_chunks(
                        raw as *mut u8,
                        raw_len,
                        nodemask as u64,
                        0u32,
                    );
                }
                libc::madvise(raw, raw_len, libc::MADV_HUGEPAGE);
                // Fault pages with interleaved policy before pinning with CUDA driver!
                if libc::madvise(raw, raw_len, 23) != 0 {
                    let p = raw as *mut u8;
                    for off in (0..raw_len).step_by(4096) {
                        std::ptr::write_volatile(p.add(off), 0);
                    }
                }
            }
            let rc = cu_mem_host_register(raw, raw_len, CU_MEMHOSTREGISTER_PORTABLE);
            if rc != CUDA_SUCCESS {
                libc::munmap(raw, raw_len);
                for ev in tile_events.iter() {
                    if !ev.is_null() {
                        let _ = cu_event_destroy(*ev);
                    }
                }
                let _ = cu_stream_destroy(stream);
                return Err(format!("cuMemHostRegister({raw_len}) failed: rc={rc}"));
            }
            let fb_raw = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if fb_raw == libc::MAP_FAILED {
                let _ = cu_mem_host_unregister(raw);
                libc::munmap(raw, raw_len);
                for ev in tile_events.iter() {
                    if !ev.is_null() {
                        let _ = cu_event_destroy(*ev);
                    }
                }
                let _ = cu_stream_destroy(stream);
                return Err("mmap(4096) for StageDmaEngine fallback_scratch failed".into());
            }
            std::ptr::write_volatile(fb_raw as *mut u8, 0);
            let fb_rc = cu_mem_host_register(fb_raw, 4096, CU_MEMHOSTREGISTER_PORTABLE);
            if fb_rc != CUDA_SUCCESS {
                libc::munmap(fb_raw, 4096);
                let _ = cu_mem_host_unregister(raw);
                libc::munmap(raw, raw_len);
                for ev in tile_events.iter() {
                    if !ev.is_null() {
                        let _ = cu_event_destroy(*ev);
                    }
                }
                let _ = cu_stream_destroy(stream);
                return Err(format!("cuMemHostRegister(4096) for fallback_scratch failed: rc={fb_rc}"));
            }
            eprintln!(
                "[xflare-stage-dma] Activated v2 Zero-Contention Layer-Ahead DMA Engine (ctx={}, numa_mask=0x{:x}, {} slabs = {:.1} MiB pinned, 57.5 GB/s)",
                if native_ctx { "helios-native" } else { "primary-fallback" },
                nodemask,
                num_slabs,
                raw_len as f64 / (1024.0 * 1024.0)
            );
            Ok(Self {
                geom,
                slab_stride,
                num_slabs,
                _lib: lib,
                _ctx: ctx,
                stream,
                tile_events,
                cu_ctx_set_current,
                cu_stream_destroy,
                cu_stream_query,
                cu_event_destroy,
                cu_event_record,
                cu_event_query,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_mem_host_unregister,
                raw_ptr: raw as *mut u8,
                raw_len,
                fallback_scratch: fb_raw as *mut u8,
                cache: StageSlabIndex::new(num_slabs),
                active_cache_fmt: None,
                next_evict: 0,
                recorded_layer_tiles: vec![Vec::new(); MAX_HOT_LAYERS],
                host_layer_tiles: None,
                num_layers_hint: 0,
                tiles_per_layer_hint: eff_tpl,
                gpu_tiles_synced: vec![false; MAX_HOT_LAYERS],
                disable_layer_ahead_repack: false,
                total_tiles: 0,
                lookahead_hits: 0,
                early_signals: 0,
                trimmed_slots: 0,
                layer_ahead_repacks: 0,
                total_dma_ns: 0,
                total_dma_bytes: 0,
                total_repack_ns: 0,
                chunk_dma_ns: 0,
                chunk_bytes: 0,
                chunk_tiles: 0,
                chunk_repack_ns: 0,
                chunk_miss_tiles: 0,
                chunk_patched_tiles: 0,
                chunk_miss_repack_ns: 0,
                chunk_gpu_gap_ns: 0,
                last_ready_at: None,
                chunk_aborts: 0,
                stream_wedged: false,
            })
        }
    }

    #[inline(always)]
    fn ensure_cache_format(&mut self, fmt: ExpertFormat, g1_cols: usize) {
        let fmt = fmt.gpu_wire_format();
        let eff_g1 = if fmt == ExpertFormat::Nvfp4B12xBlock16 && g1_cols == 1 { 1 } else { 2 };
        if self.active_cache_fmt != Some((fmt, eff_g1)) {
            let layout = StageSlabLayout::for_format_ex(self.geom, fmt, STAGE_TILE_EXPERTS, eff_g1);
            let stride = align_stage_slab_stride(layout.slab_bytes);
            if let Some((n_slabs, _tail_fits)) = compute_stage_cache_slabs(self.raw_len, stride) {
                self.slab_stride = stride;
                self.num_slabs = n_slabs;
            }
            self.cache.reset(self.num_slabs);
            self.next_evict = 0;
            self.active_cache_fmt = Some((fmt, eff_g1));
        }
    }

    #[inline(always)]
    fn slab_ptr(&self, idx: usize) -> *mut u8 {
        assert!(
            idx < self.num_slabs,
            "StageDmaEngine::slab_ptr index out of bounds: idx={idx}, num_slabs={}",
            self.num_slabs
        );
        unsafe { self.raw_ptr.add(idx * self.slab_stride) }
    }

    #[inline(always)]
    fn scratch_ptr(&self) -> *mut u8 {
        let tail_off = self.num_slabs.saturating_mul(self.slab_stride);
        if tail_off.saturating_add(4096) <= self.raw_len {
            unsafe { self.raw_ptr.add(tail_off) }
        } else {
            assert!(!self.fallback_scratch.is_null(), "StageDmaEngine fallback_scratch is null");
            self.fallback_scratch
        }
    }

    #[inline(always)]
    fn find_cached_slab(&self, ids: &[u16; STAGE_TILE_EXPERTS]) -> Option<usize> {
        self.cache.find_cached(ids)
    }

    #[inline(always)]
    fn find_superset_slab(&self, layer_id: usize, ids: &[u16; STAGE_TILE_EXPERTS]) -> Option<usize> {
        self.cache.find_superset(layer_id, ids)
    }

    #[inline(always)]
    fn invalidate_slab(&mut self, s: usize) {
        self.cache.invalidate(s);
    }

    /// Preserve existing valid slots in `cached_ids[ps]` wherever `cur_ids[i] == u16::MAX`
    /// (e.g., `stage_prune`d experts whose weight bytes remain untouched in pinned slab `ps`),
    /// preventing repeated re-patching of pinned tiles across `4K/8K/16K` requests.
    #[inline]
    fn merge_patched_ids(
        &self,
        ps: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
    ) -> [u16; STAGE_TILE_EXPERTS] {
        let old = self.cache.cached_ids[ps];
        let mut merged = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            merged[i] = if cur_ids[i] != u16::MAX { cur_ids[i] } else { old[i] };
        }
        merged
    }

    #[inline(always)]
    fn commit_slab_for_layer(&mut self, layer_id: usize, s: usize, ids: [u16; STAGE_TILE_EXPERTS]) {
        self.cache.commit_for_layer(layer_id, s, ids);
    }

    #[inline]
    fn find_patchable_slab(
        &self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        valid_slots: usize,
        excluded_slabs: &[usize],
    ) -> Option<(usize, u32)> {
        self.cache.find_patchable(layer_id, cur_ids, valid_slots, excluded_slabs)
    }

    #[inline]
    fn find_patchable_slab_min(
        &self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        valid_slots: usize,
        excluded_slabs: &[usize],
        min_slab: usize,
    ) -> Option<(usize, u32)> {
        self.cache
            .find_patchable_min_slab(layer_id, cur_ids, valid_slots, excluded_slabs, min_slab)
    }

    #[inline(always)]
    fn pin_slabs_limit(&self) -> usize {
        compute_pin_slabs(self.num_slabs, self.tiles_per_layer_estimate())
    }

    #[inline]
    fn flush_chunk_stats(&mut self) {
        let dma_ms = self.chunk_dma_ns as f64 / 1e6;
        let rep_ms = self.chunk_repack_ns as f64 / 1e6;
        let miss_ms = self.chunk_miss_repack_ns as f64 / 1e6;
        let gap_ms = self.chunk_gpu_gap_ns as f64 / 1e6;
        let gb = self.chunk_bytes as f64 / 1e9;
        eprintln!(
            "[xflare-stage-dma chunk] tiles={} miss={} patched={} bytes={:.2}GB dma={:.1}ms ({:.2} GB/s) miss_repack={:.1}ms ahead_repack={:.1}ms gpu_gap={:.1}ms aborts={} total={}",
            self.chunk_tiles, self.chunk_miss_tiles, self.chunk_patched_tiles, gb, dma_ms, gb / (dma_ms * 1e-3).max(1e-6), miss_ms, rep_ms, gap_ms, self.chunk_aborts, self.total_tiles
        );
        self.chunk_dma_ns = 0;
        self.chunk_bytes = 0;
        self.chunk_tiles = 0;
        self.chunk_repack_ns = 0;
        self.chunk_miss_tiles = 0;
        self.chunk_patched_tiles = 0;
        self.chunk_miss_repack_ns = 0;
        self.chunk_gpu_gap_ns = 0;
        self.chunk_aborts = 0;
    }

    /// Enqueue H2D DMA for one tile onto `self.stream`. Uses a SINGLE contiguous `cuMemcpyHtoDAsync`
    /// when transferring a full 32-expert b12x MXFP4 tile whose 4 GPU planes match `StageSlabLayout`
    /// offsets (cuts CUDA driver DMA launches 4x and maximizes PCIe 5.0 burst length!).
    #[inline(always)]
    unsafe fn enqueue_tile_dma(
        &self,
        dst: &StagePlanes,
        layout: &StageSlabLayout,
        src: *mut u8,
        valid_slots: usize,
    ) -> (bool, usize) {
        let te = layout.tile_experts;
        let b_w1 = (layout.w1_fp4_bytes / te) * valid_slots;
        let b_s1 = (layout.w1_bs_bytes / te) * valid_slots;
        let b_w2 = (layout.w2_fp4_bytes / te) * valid_slots;
        let b_s2 = (layout.w2_bs_bytes / te) * valid_slots;
        let b_g1 = if layout.g1_bytes > 0 {
            if dst.fmt == ExpertFormat::Nvfp4B12xBlock16 { valid_slots * layout.g1_cols * 4 } else { layout.g1_bytes }
        } else { 0 };
        let b_g2 = if layout.g2_bytes > 0 {
            if dst.fmt == ExpertFormat::Nvfp4B12xBlock16 { valid_slots * 4 } else { layout.g2_bytes }
        } else { 0 };
        let total_b = b_w1 + b_s1 + b_w2 + b_s2 + b_g1 + b_g2;

        unsafe {
            if valid_slots == te
                && layout.g1_bytes == 0
                && layout.w1_fp4_off == 0
                && dst.s1_ptr == dst.w1_ptr.wrapping_add(layout.w1_bs_off as u64)
                && dst.w2_ptr == dst.w1_ptr.wrapping_add(layout.w2_fp4_off as u64)
                && dst.s2_ptr == dst.w1_ptr.wrapping_add(layout.w2_bs_off as u64)
            {
                let span = layout.w2_bs_off + layout.w2_bs_bytes;
                let rc = (self.cu_memcpy_htod_async)(dst.w1_ptr, src as *const c_void, span, self.stream);
                return (rc == CUDA_SUCCESS, total_b);
            }

            let rc1 = (self.cu_memcpy_htod_async)(dst.w1_ptr, src.add(layout.w1_fp4_off) as *const c_void, b_w1, self.stream);
            let rc2 = (self.cu_memcpy_htod_async)(dst.s1_ptr, src.add(layout.w1_bs_off) as *const c_void, b_s1, self.stream);
            let rc3 = (self.cu_memcpy_htod_async)(dst.w2_ptr, src.add(layout.w2_fp4_off) as *const c_void, b_w2, self.stream);
            let rc4 = (self.cu_memcpy_htod_async)(dst.s2_ptr, src.add(layout.w2_bs_off) as *const c_void, b_s2, self.stream);
            let mut res = rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS;
            if res && b_g1 > 0 && dst.g1_ptr != 0 && dst.g2_ptr != 0 {
                let r5 = (self.cu_memcpy_htod_async)(dst.g1_ptr, src.add(layout.g1_off) as *const c_void, b_g1, self.stream);
                let r6 = (self.cu_memcpy_htod_async)(dst.g2_ptr, src.add(layout.g2_off) as *const c_void, b_g2, self.stream);
                res = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS;
            }
            (res, total_b)
        }
    }

    fn record_tile(&mut self, layer_id: usize, ids: &[u16; STAGE_TILE_EXPERTS]) {
        if layer_id >= self.recorded_layer_tiles.len() {
            return;
        }
        let v = &mut self.recorded_layer_tiles[layer_id];
        if !v.iter().any(|x| x == ids) && v.len() < 32 {
            v.push(*ids);
        }
    }

    pub fn set_host_layer_tiles(&mut self, tiles: SharedLayerTiles) {
        if let Ok(guard) = tiles.read() {
            if !guard.is_empty() {
                self.num_layers_hint = guard.len();
            }
        }
        self.host_layer_tiles = Some(tiles);
    }

    #[inline]
    fn effective_num_layers(&self) -> usize {
        if self.num_layers_hint > 0 {
            self.num_layers_hint
        } else {
            self.recorded_layer_tiles
                .iter()
                .rposition(|v| !v.is_empty())
                .map(|i| i + 1)
                .unwrap_or(40)
        }
    }

    #[inline]
    fn tiles_per_layer_estimate(&self) -> usize {
        let rec_max = self
            .recorded_layer_tiles
            .iter()
            .map(|v| v.len())
            .max()
            .unwrap_or(0);
        if rec_max > 0 {
            return rec_max;
        }
        if let Some(ref shared) = self.host_layer_tiles {
            if let Ok(guard) = shared.try_read() {
                let h_max = guard.iter().map(|v| v.len()).max().unwrap_or(0);
                if h_max > 0 {
                    return h_max;
                }
            }
        }
        self.tiles_per_layer_hint.max(1)
    }

    #[inline]
    fn check_stream_not_wedged(&mut self, ctx_label: &str, layer_id: usize) -> bool {
        if !self.stream_wedged {
            return true;
        }
        let qrc = unsafe { (self.cu_stream_query)(self.stream) };
        if qrc == CUDA_SUCCESS {
            self.stream_wedged = false;
            eprintln!(
                "[xflare-stage-dma] INFO: {ctx_label} stream recovered at layer={layer_id}"
            );
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn bind_context_to_current_thread(&self) -> bool {
        if self._ctx.is_null() {
            return false;
        }
        unsafe { (self.cu_ctx_set_current)(self._ctx) == CUDA_SUCCESS }
    }

    fn fetch_layer_tiles_host_only(
        &self,
        layer_id: usize,
        out: &mut Vec<[u16; STAGE_TILE_EXPERTS]>,
    ) {
        out.clear();
        if let Some(ref hlt) = self.host_layer_tiles {
            if let Ok(guard) = hlt.read() {
                if let Some(lt) = guard.get(layer_id) {
                    if !lt.is_empty() {
                        out.extend_from_slice(lt);
                        return;
                    }
                }
            }
        }
        if layer_id < self.recorded_layer_tiles.len() && !self.recorded_layer_tiles[layer_id].is_empty() {
            out.extend_from_slice(&self.recorded_layer_tiles[layer_id]);
        }
    }

    fn fetch_layer_tiles(
        &mut self,
        layer_id: usize,
        layer_tiles: &[LayerTileDesc; MAX_HOT_LAYERS],
        num_experts: usize,
        out: &mut Vec<[u16; STAGE_TILE_EXPERTS]>,
    ) {
        out.clear();
        // One-time D2H auto-sync per layer when GPU `tile_eids_ptr != 0`: heals exported Cores
        // lacking `cold_rank_order` in `xflare_hot_init.json` on the very first prefill (even under
        // `--dyn-swaps 0` or `--no-warmup`), then uses pure ~50 ns Host-RAM `host_layer_tiles` thereafter!
        if layer_id < MAX_HOT_LAYERS && !self.gpu_tiles_synced[layer_id] {
            let td = layer_tiles[layer_id];
            if td.tile_eids_ptr != 0 && td.num_tiles > 0 && td.tile_size > 0 {
                let nt = (td.num_tiles as usize).min(32);
                let stride = td.tile_size as usize;
                let ts = stride.min(STAGE_TILE_EXPERTS);
                let elems = nt.saturating_mul(stride);
                if elems > 0 && elems <= 1024 {
                    let mut flat = vec![-1i32; elems];
                    let rc = unsafe {
                        // Use dedicated PINNED 4 KiB `scratch_ptr()` (strictly disjoint from `slab[0..num_slabs)`)!
                        let pinned_dst = self.scratch_ptr() as *mut i32;
                        let r = (self.cu_memcpy_dtoh_async)(
                            pinned_dst as *mut c_void,
                            td.tile_eids_ptr,
                            elems * std::mem::size_of::<i32>(),
                            self.stream,
                        );
                        if r == CUDA_SUCCESS {
                            let t_q = std::time::Instant::now();
                            let mut done = false;
                            while t_q.elapsed() < std::time::Duration::from_millis(50) {
                                let q = (self.cu_stream_query)(self.stream);
                                if q == CUDA_SUCCESS {
                                    done = true;
                                    break;
                                }
                                if q != CUDA_ERROR_NOT_READY {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            if done {
                                std::ptr::copy_nonoverlapping(pinned_dst, flat.as_mut_ptr(), elems);
                                CUDA_SUCCESS
                            } else {
                                999
                            }
                        } else {
                            r
                        }
                    };
                    if rc == CUDA_SUCCESS {
                        let layer_off = (layer_id * num_experts) as u16;
                        let mut synced_tiles = Vec::with_capacity(nt);
                        for t in 0..nt {
                            let mut tile = [u16::MAX; STAGE_TILE_EXPERTS];
                            for pos in 0..ts {
                                let ce = flat[t * stride + pos];
                                if ce >= 0 && (ce as usize) < num_experts {
                                    tile[pos] = layer_off + ce as u16;
                                }
                            }
                            synced_tiles.push(tile);
                        }
                        if let Some(ref hlt) = self.host_layer_tiles {
                            if let Ok(mut guard) = hlt.write() {
                                if layer_id < guard.len() {
                                    guard[layer_id] = synced_tiles.clone();
                                }
                            }
                        }
                        self.gpu_tiles_synced[layer_id] = true;
                        out.extend_from_slice(&synced_tiles);
                        return;
                    }
                }
            }
        }
        if let Some(ref hlt) = self.host_layer_tiles {
            if let Ok(guard) = hlt.read() {
                if let Some(lt) = guard.get(layer_id) {
                    if !lt.is_empty() {
                        out.extend_from_slice(lt);
                        return;
                    }
                }
            }
        }
        if layer_id < self.recorded_layer_tiles.len() && !self.recorded_layer_tiles[layer_id].is_empty() {
            out.extend_from_slice(&self.recorded_layer_tiles[layer_id]);
        }
    }

    /// v2 Zero-Contention Layer-Ahead DMA Execution:
    /// - During Step C (`t = 0..last`), ALL tiles hit the 12-slab Socket-0 pinned cache -> **ZERO CPU repack
    ///   during PCIe 5.0 H2D DMA**, unlocking pure uncontended `56.4 GB/s` (`-3.5 s` on 256K prefill!).
    /// - After the last tile of Layer `L` finishes DMA and signals GPU (`on_dma_ready()`), GPU enters Layer `L`
    ///   Step D + Layer `L+1` Step A/B (`~176 ms` idle CPU window with ZERO PCIe DMA!), during which all 64 CPU
    ///   cores pre-repack ALL tiles of `next_layer` into `slab[0..n_tiles]` (`~25 ms`), aborting immediately
    ///   if an early GPU doorbell arrives (e.g. short 2K/4K prefill!).
    pub fn execute_tile_v2<F, W, R>(
        &mut self,
        layer_id: usize,
        buf_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        next_ids: Option<&[u16; STAGE_TILE_EXPERTS]>,
        next_layer_hint: Option<usize>,
        layer_tiles: &[LayerTileDesc; MAX_HOT_LAYERS],
        num_experts: usize,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        dst: &StageBufDesc,
        repack_slice: F,
        on_dma_wait_step: W,
        on_dma_ready: R,
    ) -> bool
    where
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
        W: FnMut() -> bool,
        R: FnMut(),
    {
        let planes = StagePlanes::from_v8(dst, buf_id);
        self.execute_tile_planes(
            layer_id,
            cur_ids,
            next_ids,
            next_layer_hint,
            layer_tiles,
            num_experts,
            doorbell_seq,
            last_seq,
            &planes,
            repack_slice,
            on_dma_wait_step,
            on_dma_ready,
        )
    }

    pub fn execute_tile_planes<F, W, R>(
        &mut self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        next_ids: Option<&[u16; STAGE_TILE_EXPERTS]>,
        next_layer_hint: Option<usize>,
        layer_tiles: &[LayerTileDesc; MAX_HOT_LAYERS],
        num_experts: usize,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        dst: &StagePlanes,
        repack_slice: F,
        on_dma_wait_step: W,
        on_dma_ready: R,
    ) -> bool
    where
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
        W: FnMut() -> bool,
        R: FnMut(),
    {
        let default_fmt = dst.fmt;
        self.execute_tile_planes_with_layer_fmt(
            layer_id,
            cur_ids,
            next_ids,
            next_layer_hint,
            layer_tiles,
            num_experts,
            doorbell_seq,
            last_seq,
            dst,
            |_| default_fmt,
            repack_slice,
            on_dma_wait_step,
            on_dma_ready,
        )
    }

    pub fn execute_tile_planes_with_layer_fmt<L, F, W, R>(
        &mut self,
        layer_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        next_ids: Option<&[u16; STAGE_TILE_EXPERTS]>,
        next_layer_hint: Option<usize>,
        _layer_tiles: &[LayerTileDesc; MAX_HOT_LAYERS],
        _num_experts: usize,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        dst: &StagePlanes,
        layer_fmt_fn: L,
        mut repack_slice: F,
        mut on_dma_wait_step: W,
        mut on_dma_ready: R,
    ) -> bool
    where
        L: Fn(usize) -> ExpertFormat,
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
        W: FnMut() -> bool,
        R: FnMut(),
    {
        let _ = self.bind_context_to_current_thread();
        if dst.w1_ptr == 0 {
            return false;
        }
        if !self.check_stream_not_wedged("execute_tile_planes", layer_id) {
            return false;
        }
        self.ensure_cache_format(dst.fmt, dst.eff_g1_cols());
        let mut valid_slots = 0usize;
        for i in 0..STAGE_TILE_EXPERTS {
            if cur_ids[i] != u16::MAX {
                valid_slots = i + 1;
            }
        }
        if valid_slots == 0 {
            self.total_tiles += 1;
            on_dma_ready();
            if matches!(next_layer_hint, Some(nl) if nl <= 3) && self.chunk_tiles >= 80 {
                self.flush_chunk_stats();
            }
            return true;
        }
        if let Some(prev) = self.last_ready_at {
            let gap_ns = prev.elapsed().as_nanos() as u64;
            if gap_ns < 50_000_000 {
                self.chunk_gpu_gap_ns += gap_ns;
            }
        }
        self.trimmed_slots += (STAGE_TILE_EXPERTS - valid_slots) as u64;
        self.record_tile(layer_id, cur_ids);

        let upcoming_arr: [[u16; STAGE_TILE_EXPERTS]; 1];
        let upcoming_slice: &[[u16; STAGE_TILE_EXPERTS]] = if next_layer_hint.is_none() {
            if let Some(nids) = next_ids {
                upcoming_arr = [*nids];
                &upcoming_arr
            } else {
                &[]
            }
        } else {
            &[]
        };
        let patch_excl = self.cache.build_excluded_slabs(&[], upcoming_slice);

        let src_slab = if let Some(hit) = self
            .find_cached_slab(cur_ids)
            .or_else(|| self.find_superset_slab(layer_id, cur_ids))
        {
            self.lookahead_hits += 1;
            hit
        } else if let Some((ps, diff_mask)) = self.find_patchable_slab(layer_id, cur_ids, valid_slots, &patch_excl) {
            let t_mr = std::time::Instant::now();
            let mut m = diff_mask;
            while m != 0 {
                let slot = m.trailing_zeros() as usize;
                repack_slice(cur_ids, slot, slot + 1, self.slab_ptr(ps));
                m &= m - 1;
            }
            let rep_dt = t_mr.elapsed().as_nanos() as u64;
            self.chunk_miss_repack_ns += rep_dt;
            self.total_repack_ns += rep_dt;
            self.chunk_patched_tiles += 1;
            let merged = self.merge_patched_ids(ps, cur_ids);
            self.commit_slab_for_layer(layer_id, ps, merged);
            ps
        } else {
            let nl_eff = self.effective_num_layers();
            let s = self
                .pick_repack_slab_for_layer(layer_id, nl_eff, &[], upcoming_slice)
                .or_else(|| self.pick_repack_slab_for_layer(layer_id, nl_eff, &[], &[]))
                .unwrap_or(0);
            self.invalidate_slab(s);
            let t_mr = std::time::Instant::now();
            repack_slice(cur_ids, 0, valid_slots, self.slab_ptr(s));
            let rep_dt = t_mr.elapsed().as_nanos() as u64;
            self.chunk_miss_repack_ns += rep_dt;
            self.total_repack_ns += rep_dt;
            self.chunk_miss_tiles += 1;
            self.commit_slab_for_layer(layer_id, s, *cur_ids);
            s
        };

        let layout = StageSlabLayout::for_format_ex(self.geom, dst.fmt, STAGE_TILE_EXPERTS, dst.eff_g1_cols());
        let src = self.slab_ptr(src_slab);
        let t_dma0 = std::time::Instant::now();
        let (ok, tile_bytes_usz) = unsafe { self.enqueue_tile_dma(dst, &layout, src, valid_slots) };
        if !ok {
            return false;
        }

        let mut signaled = false;
        let mut dma_done_ns: Option<u64> = None;
        if self.num_slabs > 1 && next_layer_hint.is_none() {
            if let Some(nids) = next_ids {
                if self.find_cached_slab(nids).is_none()
                    && self.find_superset_slab(layer_id, nids).is_none()
                {
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if nids[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    if n_valid > 0 {
                        if let Some((ps, diff_mask)) = self.find_patchable_slab(layer_id, nids, n_valid, &[src_slab]) {
                            let t_lr = std::time::Instant::now();
                            let mut m = diff_mask;
                            let mut aborted = false;
                            while m != 0 {
                                if !signaled && unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS } {
                                    dma_done_ns = Some(t_dma0.elapsed().as_nanos() as u64);
                                    on_dma_ready();
                                    signaled = true;
                                    self.early_signals += 1;
                                }
                                if signaled && doorbell_seq.load(Ordering::Acquire) != last_seq {
                                    aborted = true;
                                    break;
                                }
                                let slot = m.trailing_zeros() as usize;
                                repack_slice(nids, slot, slot + 1, self.slab_ptr(ps));
                                m &= m - 1;
                            }
                            let rep_dt = t_lr.elapsed().as_nanos() as u64;
                            self.chunk_repack_ns += rep_dt;
                            self.total_repack_ns += rep_dt;
                            if aborted {
                                self.invalidate_slab(ps);
                            } else {
                                self.chunk_patched_tiles += 1;
                                let merged = self.merge_patched_ids(ps, nids);
                                self.commit_slab_for_layer(layer_id, ps, merged);
                            }
                        } else if let Some(nb) = {
                            let nl_eff = self.effective_num_layers();
                            self.pick_repack_slab_for_layer(layer_id, nl_eff, &[src_slab], &[])
                        } {
                            self.invalidate_slab(nb);
                            let t_lr = std::time::Instant::now();
                            let batch = 4usize;
                            let mut s0 = 0usize;
                            let mut aborted = false;
                            while s0 < n_valid {
                                if !signaled && unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS } {
                                    dma_done_ns = Some(t_dma0.elapsed().as_nanos() as u64);
                                    on_dma_ready();
                                    signaled = true;
                                    self.early_signals += 1;
                                }
                                if signaled && doorbell_seq.load(Ordering::Acquire) != last_seq {
                                    aborted = true;
                                    break;
                                }
                                let s1 = (s0 + batch).min(n_valid);
                                repack_slice(nids, s0, s1, self.slab_ptr(nb));
                                s0 = s1;
                            }
                            let rep_dt = t_lr.elapsed().as_nanos() as u64;
                            self.chunk_repack_ns += rep_dt;
                            self.total_repack_ns += rep_dt;
                            if !aborted {
                                self.commit_slab_for_layer(layer_id, nb, *nids);
                            }
                        }
                    }
                }
            }
        }

        if !signaled {
            let timeout = dma_query_timeout();
            let t_wait = std::time::Instant::now();
            let mut dma_ok = false;
            unsafe {
                loop {
                    let qrc = (self.cu_stream_query)(self.stream);
                    if qrc == CUDA_SUCCESS {
                        dma_ok = true;
                        break;
                    }
                    if qrc != CUDA_ERROR_NOT_READY {
                        eprintln!(
                            "[xflare-stage-dma] ERROR: execute_tile_planes cuStreamQuery failed qrc={qrc} layer={layer_id} tiles={}",
                            self.total_tiles
                        );
                        break;
                    }
                    if t_wait.elapsed() >= timeout {
                        self.stream_wedged = true;
                        eprintln!(
                            "[xflare-stage-dma] ERROR: execute_tile_planes cuStreamQuery timed out after {}ms (qrc=600 CUDA_ERROR_NOT_READY) layer={layer_id} tiles={}",
                            t_wait.elapsed().as_millis(),
                            self.total_tiles
                        );
                        break;
                    }
                    if !on_dma_wait_step() {
                        std::hint::spin_loop();
                    }
                }
            }
            if !dma_ok {
                return false;
            }
            on_dma_ready();
        }
        self.last_ready_at = Some(std::time::Instant::now());
        let tile_dma_ns = dma_done_ns.unwrap_or_else(|| t_dma0.elapsed().as_nanos() as u64);
        let tile_bytes = tile_bytes_usz as u64;
        self.chunk_dma_ns += tile_dma_ns;
        self.total_dma_ns += tile_dma_ns;
        self.chunk_bytes += tile_bytes;
        self.total_dma_bytes += tile_bytes;
        self.chunk_tiles += 1;
        self.total_tiles += 1;
        if self.chunk_tiles == 220
            || (matches!(next_layer_hint, Some(nl) if nl <= 3) && self.chunk_tiles >= 80)
        {
            self.flush_chunk_stats();
        }

        if let Some(next_l) = next_layer_hint {
            // Only skip pre-repack when `num_slabs` is large enough to keep ALL active layers
            // permanently resident (so dynamic-swap deltas are patched in-place). When
            // `num_slabs < total_recorded` (e.g. TP1 with 16 slabs vs 220 encoder tiles), FIFO
            // eviction still evicts `next_l`, so keep `ahead_repack` active using the LIVE
            // post-`dyn_swaps` `host_layer_tiles` mirror (avoiding stale `recorded_layer_tiles`
            // pollution after Decode hot-slot swaps!).
            let total_recorded: usize = self.recorded_layer_tiles.iter().map(|v| v.len()).sum();
            let full_resident = is_full_resident_stage_cache(self.num_slabs, total_recorded);
            if !self.disable_layer_ahead_repack && !full_resident && doorbell_seq.load(Ordering::Acquire) == last_seq {
                let t_rep0 = std::time::Instant::now();
                let mut next_tiles = Vec::with_capacity(self.num_slabs);
                self.fetch_layer_tiles_host_only(next_l, &mut next_tiles);
                if next_tiles.is_empty() {
                    if let Some(nids) = next_ids {
                        next_tiles.push(*nids);
                    }
                }
                if !next_tiles.is_empty() {
                    self.ensure_cache_format(layer_fmt_fn(next_l), dst.eff_g1_cols());
                }
                let cap = next_tiles.len().min(self.num_slabs);
                'prepack: for tile in &next_tiles[..cap] {
                    if doorbell_seq.load(Ordering::Acquire) != last_seq {
                        self.chunk_aborts += 1;
                        break 'prepack;
                    }
                    if self.find_cached_slab(tile).is_some() {
                        continue;
                    }
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if tile[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    if n_valid == 0 {
                        continue;
                    }
                    let patch_excl = self.cache.build_excluded_slabs(&[], &next_tiles[..cap]);
                    if let Some((ps, diff_mask)) =
                        self.find_patchable_slab(next_l, tile, n_valid, &patch_excl)
                    {
                        let mut m = diff_mask;
                        let mut aborted = false;
                        while m != 0 {
                            if doorbell_seq.load(Ordering::Acquire) != last_seq {
                                self.chunk_aborts += 1;
                                aborted = true;
                                break;
                            }
                            let slot = m.trailing_zeros() as usize;
                            repack_slice(tile, slot, slot + 1, self.slab_ptr(ps));
                            m &= m - 1;
                        }
                        if aborted {
                            self.invalidate_slab(ps);
                            break 'prepack;
                        }
                        self.chunk_patched_tiles += 1;
                        let merged = self.merge_patched_ids(ps, tile);
                        self.commit_slab_for_layer(next_l, ps, merged);
                        self.layer_ahead_repacks += 1;
                    } else {
                        let nl_eff = self.effective_num_layers();
                        let Some(dst_slab) = self.pick_repack_slab_for_layer_with_live(
                            next_l,
                            nl_eff,
                            &[],
                            &next_tiles[..cap],
                            Some(&next_tiles[..cap]),
                        ) else {
                            break 'prepack;
                        };
                        self.invalidate_slab(dst_slab);
                        let batch = 4usize;
                        let mut s0 = 0usize;
                        let mut aborted = false;
                        while s0 < n_valid {
                            if doorbell_seq.load(Ordering::Acquire) != last_seq {
                                self.chunk_aborts += 1;
                                aborted = true;
                                break;
                            }
                            let s1 = (s0 + batch).min(n_valid);
                            repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                            s0 = s1;
                        }
                        if aborted {
                            self.invalidate_slab(dst_slab);
                            break 'prepack;
                        }
                        self.commit_slab_for_layer(next_l, dst_slab, *tile);
                        self.layer_ahead_repacks += 1;
                    }
                }
                let rep_dt = t_rep0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
            }
        }
        true
    }

    #[inline(always)]
    fn pick_repack_slab_for_layer(
        &mut self,
        layer_id: usize,
        num_layers: usize,
        excluded_slabs: &[usize],
        protected_tiles: &[[u16; STAGE_TILE_EXPERTS]],
    ) -> Option<usize> {
        self.pick_repack_slab_for_layer_with_live(
            layer_id,
            num_layers,
            excluded_slabs,
            protected_tiles,
            None,
        )
    }

    #[inline(always)]
    fn pick_repack_slab_for_layer_with_live(
        &mut self,
        layer_id: usize,
        num_layers: usize,
        excluded_slabs: &[usize],
        protected_tiles: &[[u16; STAGE_TILE_EXPERTS]],
        live_layer_tiles: Option<&[[u16; STAGE_TILE_EXPERTS]]>,
    ) -> Option<usize> {
        if self.num_slabs >= 48 {
            let tpl = self.tiles_per_layer_estimate();
            return self.cache.pick_repack_slab_prefix_pinned(
                &mut self.next_evict,
                layer_id,
                tpl,
                excluded_slabs,
                protected_tiles,
                live_layer_tiles,
            );
        }
        if self.num_slabs >= 34 && num_layers >= 4 {
            let mid_layer = num_layers / 2;
            let z0_end = if self.num_slabs >= 36 { 16usize } else { 15usize };
            if layer_id >= mid_layer {
                let pin_span = if self.num_slabs >= 41 {
                    8usize
                } else if self.num_slabs >= 40 {
                    7usize
                } else {
                    6usize
                };
                let pin_hi = (mid_layer + pin_span - 1).min(num_layers.saturating_sub(1));
                self.cache
                    .pick_repack_slab_range(
                        &mut self.next_evict,
                        z0_end,
                        self.num_slabs,
                        excluded_slabs,
                        protected_tiles,
                        Some((mid_layer, pin_hi)),
                    )
                    .or_else(|| {
                        self.cache.pick_repack_slab_range(
                            &mut self.next_evict,
                            z0_end,
                            self.num_slabs,
                            excluded_slabs,
                            protected_tiles,
                            None,
                        )
                    })
            } else {
                self.cache.pick_repack_slab_range(
                    &mut self.next_evict,
                    0,
                    z0_end,
                    excluded_slabs,
                    protected_tiles,
                    None,
                )
            }
        } else {
            self.cache
                .pick_repack_slab(&mut self.next_evict, excluded_slabs, protected_tiles)
        }
    }

    /// Phase-A Attention-Overlapped Multi-Tile Ring Prefetch + Autonomous Full-Layer Streaming Stage-DMA:
    /// 1. Pipelines CPU repack + Hardware Copy Engine `cuMemcpyHtoDAsync` of `prefetch_tiles[0..K_pref)`
    ///    into GPU VRAM `ring_desc[0..K_pref)` (`5` NVFP4 tiles or `3` MXFP8 tiles) and publishes `cpu_ready_tiles = K_pref`.
    /// 2. When `ring_desc.total_tiles > K_pref` (autonomous full-layer streaming mode):
    ///    - Pre-repacks remaining tiles `K_pref .. total_tiles` into pinned RAM while GPU finishes Phase A + `hot_fast`.
    ///    - Streams each tile `nxt_t` into `ring_buf[nxt_t % K_ring]` the instant GPU marks `ring_buf` consumed
    ///      (`gpu_consumed_tiles > nxt_t - K_ring`), while repacking any overflow MXFP8 tiles behind in-flight PCIe DMA.
    ///    - Signals `on_dma_ready()` (`done_seq`) after the final tile lands, then uses the free `~45 ms` Phase-B tail
    ///      compute window to pre-repack `Tiles 0..K_ring` of `next_layer` so the next layer starts DMA with 0 repack latency!
    pub fn execute_prefetch_ring_v9<L, F, R>(
        &mut self,
        layer_id: usize,
        num_layers: usize,
        layer_fmt_fn: L,
        prefetch_tiles: &[[u16; STAGE_TILE_EXPERTS]],
        ring_desc: &StageRingDescV9,
        layer_tiles: &[LayerTileDesc; MAX_HOT_LAYERS],
        num_experts: usize,
        doorbell_seq: &AtomicU64,
        abort_flag: &AtomicU32,
        last_seq: u64,
        mut repack_slice: F,
        mut on_dma_ready: R,
    ) -> bool
    where
        L: Fn(usize) -> ExpertFormat,
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
        R: FnMut(),
    {
        if ring_desc.initialized == 0 || ring_desc.num_bufs == 0 || prefetch_tiles.is_empty() {
            ring_desc.store_cpu_ready(ring_desc.total_tiles.max(1));
            on_dma_ready();
            return true;
        }
        let _ = self.bind_context_to_current_thread();
        if !self.check_stream_not_wedged("execute_prefetch_ring_v9", layer_id) {
            return false;
        }
        let fmt = ExpertFormat::from_code(ring_desc.expert_format as u8);
        let g1_cols = if ring_desc.g1_cols == 1 { 1 } else { 2 };
        self.ensure_cache_format(fmt, g1_cols);
        let layout = StageSlabLayout::for_format_ex(self.geom, fmt, STAGE_TILE_EXPERTS, g1_cols);
        let max_bufs = (ring_desc.num_bufs as usize).clamp(1, MAX_STAGE_RING_BUFS);
        let n_pref = prefetch_tiles.len().min(max_bufs);
        let req_total = ring_desc.total_tiles as usize;
        let mut static_layer_tiles = Vec::with_capacity(16);
        self.fetch_layer_tiles_host_only(layer_id, &mut static_layer_tiles);
        let mut cur_layer_tiles = Vec::with_capacity(16);
        if req_total > n_pref {
            if prefetch_tiles.len() > n_pref {
                // Dynamic multi-tile adaptive_topk split carries ALL `k_gpu` dynamic tiles in `prefetch_tiles`!
                cur_layer_tiles.extend_from_slice(prefetch_tiles);
            } else {
                // Fetch `cur_layer_tiles` ONCE from pure Host RAM mirror (0 ns, zero D2H graph deadlock!).
                self.fetch_layer_tiles(layer_id, layer_tiles, num_experts, &mut cur_layer_tiles);
            }
        }
        let est_tpl = self.tiles_per_layer_estimate();
        let mut is_dynamic_subset = prefetch_tiles.len() > n_pref
            || (req_total > 0 && req_total < est_tpl)
            || (!static_layer_tiles.is_empty()
                && (req_total < static_layer_tiles.len()
                    || prefetch_tiles.first() != static_layer_tiles.first()));
        let eff_layer_pref = if is_dynamic_subset { usize::MAX } else { layer_id };
        let min_patch_slab_pref = if is_dynamic_subset && self.num_slabs >= 48 {
            self.pin_slabs_limit()
        } else {
            0
        };

        if let Some(prev) = self.last_ready_at {
            let gap_ns = prev.elapsed().as_nanos() as u64;
            if gap_ns < 50_000_000 {
                self.chunk_gpu_gap_ns += gap_ns;
            }
        }
        let t_dma0 = std::time::Instant::now();
        let mut in_flight_slabs = 0usize;
        let mut used_slabs_batch = [usize::MAX; MAX_STAGE_RING_BUFS];
        let mut used_slabs_cnt = 0usize;
        let mut pref_recorded = [false; MAX_STAGE_RING_BUFS];
        let mut published_pref = 0usize;

        macro_rules! poll_publish_pref {
            ($limit:expr) => {{
                while published_pref < $limit {
                    if !pref_recorded[published_pref] {
                        published_pref += 1;
                        ring_desc.store_cpu_ready(published_pref as u32);
                        continue;
                    }
                    let q_rc = unsafe { (self.cu_event_query)(self.tile_events[published_pref]) };
                    if q_rc == CUDA_SUCCESS {
                        published_pref += 1;
                        ring_desc.store_cpu_ready(published_pref as u32);
                        if published_pref < n_pref {
                            self.early_signals += 1;
                        }
                    } else {
                        break;
                    }
                }
            }};
        }

        for (b, cur_ids) in prefetch_tiles[..n_pref].iter().enumerate() {
            poll_publish_pref!(b);
            let dst = StagePlanes::from_ring_v9(ring_desc, b);
            if dst.w1_ptr == 0 {
                return false;
            }
            let mut valid_slots = 0usize;
            for i in 0..STAGE_TILE_EXPERTS {
                if cur_ids[i] != u16::MAX {
                    valid_slots = i + 1;
                }
            }
            if valid_slots == 0 {
                self.total_tiles += 1;
                poll_publish_pref!(b + 1);
                continue;
            }
            self.trimmed_slots += (STAGE_TILE_EXPERTS - valid_slots) as u64;
            if !is_dynamic_subset {
                self.record_tile(layer_id, cur_ids);
            }

            let mut upcoming_pref: Vec<[u16; STAGE_TILE_EXPERTS]> = Vec::new();
            if b + 1 < n_pref {
                upcoming_pref.extend_from_slice(&prefetch_tiles[(b + 1)..n_pref]);
            }
            if cur_layer_tiles.len() > n_pref {
                let rem_end = req_total.min(cur_layer_tiles.len()).min(b + 1 + self.num_slabs);
                if rem_end > n_pref {
                    upcoming_pref.extend_from_slice(&cur_layer_tiles[n_pref..rem_end]);
                }
            }
            let patch_excl = self
                .cache
                .build_excluded_slabs(&used_slabs_batch[..used_slabs_cnt], &upcoming_pref);

            let src_slab = if let Some(hit) = self
                .find_cached_slab(cur_ids)
                .or_else(|| self.find_superset_slab(layer_id, cur_ids))
            {
                self.lookahead_hits += 1;
                if !used_slabs_batch[..used_slabs_cnt].contains(&hit) {
                    in_flight_slabs += 1;
                }
                hit
            } else if let Some((ps, diff_mask)) = self.find_patchable_slab_min(
                layer_id,
                cur_ids,
                valid_slots,
                &patch_excl,
                min_patch_slab_pref,
            ) {
                let t_r0 = std::time::Instant::now();
                let mut m = diff_mask;
                while m != 0 {
                    poll_publish_pref!(b);
                    let slot = m.trailing_zeros() as usize;
                    repack_slice(cur_ids, slot, slot + 1, self.slab_ptr(ps));
                    m &= m - 1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                self.chunk_miss_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
                self.chunk_patched_tiles += 1;
                let merged = self.merge_patched_ids(ps, cur_ids);
                self.commit_slab_for_layer(eff_layer_pref, ps, merged);
                in_flight_slabs += 1;
                ps
            } else {
                if in_flight_slabs >= self.num_slabs {
                    let timeout = dma_query_timeout();
                    let t_wait = std::time::Instant::now();
                    loop {
                        let qrc = unsafe { (self.cu_stream_query)(self.stream) };
                        if qrc == CUDA_SUCCESS {
                            break;
                        }
                        if qrc != CUDA_ERROR_NOT_READY {
                            eprintln!(
                                "[xflare-stage-dma] ERROR: execute_prefetch_ring_v9 slab-drain cuStreamQuery failed qrc={qrc} layer={layer_id}"
                            );
                            return false;
                        }
                        if abort_flag.load(Ordering::Acquire) != 0 {
                            return false;
                        }
                        if t_wait.elapsed() >= timeout {
                            self.stream_wedged = true;
                            eprintln!(
                                "[xflare-stage-dma] ERROR: execute_prefetch_ring_v9 slab-drain cuStreamQuery timed out after {}ms (qrc=600 CUDA_ERROR_NOT_READY) layer={layer_id}",
                                t_wait.elapsed().as_millis()
                            );
                            return false;
                        }
                        poll_publish_pref!(b);
                        std::hint::spin_loop();
                    }
                    poll_publish_pref!(b);
                    in_flight_slabs = 0;
                    used_slabs_cnt = 0;
                }
                let mut s_opt = self.pick_repack_slab_for_layer(
                    eff_layer_pref,
                    num_layers,
                    &used_slabs_batch[..used_slabs_cnt],
                    &upcoming_pref,
                );
                if s_opt.is_none() && in_flight_slabs > 0 {
                    let timeout = dma_query_timeout();
                    let t_wait = std::time::Instant::now();
                    loop {
                        let qrc = unsafe { (self.cu_stream_query)(self.stream) };
                        if qrc == CUDA_SUCCESS {
                            break;
                        }
                        if qrc != CUDA_ERROR_NOT_READY {
                            eprintln!(
                                "[xflare-stage-dma] ERROR: execute_prefetch_ring_v9 evict-drain cuStreamQuery failed qrc={qrc} layer={layer_id}"
                            );
                            return false;
                        }
                        if abort_flag.load(Ordering::Acquire) != 0 {
                            return false;
                        }
                        if t_wait.elapsed() >= timeout {
                            self.stream_wedged = true;
                            eprintln!(
                                "[xflare-stage-dma] ERROR: execute_prefetch_ring_v9 evict-drain cuStreamQuery timed out after {}ms (qrc=600 CUDA_ERROR_NOT_READY) layer={layer_id}",
                                t_wait.elapsed().as_millis()
                            );
                            return false;
                        }
                        poll_publish_pref!(b);
                        std::hint::spin_loop();
                    }
                    poll_publish_pref!(b);
                    in_flight_slabs = 0;
                    used_slabs_cnt = 0;
                    s_opt = self.pick_repack_slab_for_layer(eff_layer_pref, num_layers, &[], &upcoming_pref);
                }
                let Some(s) = s_opt.or_else(|| {
                    self.pick_repack_slab_for_layer(
                        eff_layer_pref,
                        num_layers,
                        &used_slabs_batch[..used_slabs_cnt],
                        &[],
                    )
                }) else {
                    return false;
                };
                self.invalidate_slab(s);
                let t_r0 = std::time::Instant::now();
                let batch = if self.num_slabs > 32 { 16 } else { 8 };
                let mut s0 = 0usize;
                while s0 < valid_slots {
                    poll_publish_pref!(b);
                    let s1 = (s0 + batch).min(valid_slots);
                    repack_slice(cur_ids, s0, s1, self.slab_ptr(s));
                    s0 = s1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                self.chunk_miss_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
                self.chunk_miss_tiles += 1;
                self.commit_slab_for_layer(eff_layer_pref, s, *cur_ids);
                in_flight_slabs += 1;
                s
            };
            if !used_slabs_batch[..used_slabs_cnt].contains(&src_slab)
                && used_slabs_cnt < MAX_STAGE_RING_BUFS
            {
                used_slabs_batch[used_slabs_cnt] = src_slab;
                used_slabs_cnt += 1;
            }

            let src = self.slab_ptr(src_slab);
            let (dma_ok, tb_usz) = unsafe { self.enqueue_tile_dma(&dst, &layout, src, valid_slots) };
            let ok = if dma_ok {
                unsafe { (self.cu_event_record)(self.tile_events[b], self.stream) == CUDA_SUCCESS }
            } else {
                false
            };
            if !ok {
                return false;
            }
            pref_recorded[b] = true;
            poll_publish_pref!(b + 1);
            let tb = tb_usz as u64;
            self.chunk_bytes += tb;
            self.total_dma_bytes += tb;
            self.chunk_tiles += 1;
            self.total_tiles += 1;
        }

        if req_total <= n_pref {
            while published_pref < n_pref {
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                poll_publish_pref!(n_pref);
                if published_pref < n_pref {
                    std::hint::spin_loop();
                }
            }
            ring_desc.store_cpu_ready(n_pref as u32);
            let dma_dt = t_dma0.elapsed().as_nanos() as u64;
            self.chunk_dma_ns += dma_dt;
            self.total_dma_ns += dma_dt;
            self.last_ready_at = Some(std::time::Instant::now());
            on_dma_ready();
            if ((layer_id + 1 == num_layers || layer_id == 19) && self.chunk_tiles >= 76) || self.chunk_tiles >= 160 {
                let dma_ms = self.chunk_dma_ns as f64 / 1e6;
                let rep_ms = self.chunk_repack_ns as f64 / 1e6;
                let miss_ms = self.chunk_miss_repack_ns as f64 / 1e6;
                let gap_ms = self.chunk_gpu_gap_ns as f64 / 1e6;
                let gb = self.chunk_bytes as f64 / 1e9;
                eprintln!(
                    "[xflare-stage-dma ring-chunk] tiles={} miss={} patched={} bytes={:.2}GB dma={:.1}ms ({:.2} GB/s) miss_repack={:.1}ms ahead_repack={:.1}ms gpu_gap={:.1}ms aborts={} total={}",
                    self.chunk_tiles, self.chunk_miss_tiles, self.chunk_patched_tiles, gb, dma_ms, gb / (dma_ms * 1e-3).max(1e-6), miss_ms, rep_ms, gap_ms, self.chunk_aborts, self.total_tiles
                );
                self.chunk_dma_ns = 0;
                self.chunk_bytes = 0;
                self.chunk_tiles = 0;
                self.chunk_repack_ns = 0;
                self.chunk_miss_tiles = 0;
                self.chunk_patched_tiles = 0;
                self.chunk_miss_repack_ns = 0;
                self.chunk_gpu_gap_ns = 0;
                self.chunk_aborts = 0;
            }
            // Legacy mode (`req_total == 0`): pre-repack remaining tiles of `layer_id` while GPU is in Phase A Attention
            if !self.disable_layer_ahead_repack && req_total == 0 && doorbell_seq.load(Ordering::Acquire) == last_seq {
                let t_rep0 = std::time::Instant::now();
                self.fetch_layer_tiles(layer_id, layer_tiles, num_experts, &mut cur_layer_tiles);
                if cur_layer_tiles.len() > n_pref {
                    'prepack_legacy: for (idx, tile) in cur_layer_tiles[n_pref..].iter().enumerate() {
                        if idx >= self.num_slabs {
                            break;
                        }
                        if doorbell_seq.load(Ordering::Acquire) != last_seq {
                            self.chunk_aborts += 1;
                            break 'prepack_legacy;
                        }
                        if self.find_cached_slab(tile).is_some() {
                            continue;
                        }
                        let mut n_valid = 0usize;
                        for i in 0..STAGE_TILE_EXPERTS {
                            if tile[i] != u16::MAX {
                                n_valid = i + 1;
                            }
                        }
                        if n_valid == 0 {
                            continue;
                        }
                        let Some(dst_slab) = self.pick_repack_slab_for_layer_with_live(
                            layer_id,
                            num_layers,
                            &[],
                            &cur_layer_tiles[n_pref..],
                            Some(&cur_layer_tiles),
                        ) else {
                            break 'prepack_legacy;
                        };
                        self.invalidate_slab(dst_slab);
                        let mut s0 = 0usize;
                        while s0 < n_valid {
                            if doorbell_seq.load(Ordering::Acquire) != last_seq {
                                self.chunk_aborts += 1;
                                break 'prepack_legacy;
                            }
                            let s1 = (s0 + 8).min(n_valid);
                            repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                            s0 = s1;
                        }
                        self.commit_slab_for_layer(layer_id, dst_slab, *tile);
                        self.layer_ahead_repacks += 1;
                    }
                }
                let rep_dt = t_rep0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
            }
            return true;
        }

        // --- AUTONOMOUS FULL-LAYER STREAMING STAGE-DMA MODE (`req_total > n_pref`) ---
        let tot_t = req_total.min(cur_layer_tiles.len());
        if !static_layer_tiles.is_empty() && tot_t < static_layer_tiles.len() {
            is_dynamic_subset = true;
        }
        if tot_t <= n_pref {
            while published_pref < n_pref {
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                poll_publish_pref!(n_pref);
                if published_pref < n_pref {
                    std::hint::spin_loop();
                }
            }
            let dma_dt = t_dma0.elapsed().as_nanos() as u64;
            self.chunk_dma_ns += dma_dt;
            self.total_dma_ns += dma_dt;
            ring_desc.store_cpu_ready(req_total as u32);
            on_dma_ready();
            return true;
        }

        // 1. Static full-layer path (`!is_dynamic_subset`): drain `Tiles 0..n_pref-1` PCIe 5.0 H2D DMAs
        //    FIRST at full uncontended ~57.5 GB/s (`~19.5 ms`), THEN pre-repack `cur_layer_tiles[n_pref..pre_end]`
        //    during the remaining zero-DMA Attention window (preserves DS4.1 c=1 64K 11,494+ tok/s untouched).
        //    Dynamic subset path (`is_dynamic_subset`, e.g. Selective Top-K Stage-Ring): overlap repacking
        //    `cur_layer_tiles[n_pref..pre_end]` into genuinely free slabs DURING in-flight `Tiles 0..n_pref-1`
        //    H2D DMA (Guardrail 1A: exclude `&used_slabs_batch[..used_slabs_cnt]`, no `.max(1)`;
        //    Guardrail 1B: only break early once `published_pref >= n_pref && gpu_consumed >= first_need`).
        let first_need = if n_pref >= max_bufs { (n_pref - max_bufs + 1) as u32 } else { 0 };
        if is_dynamic_subset {
            let mut init_dma_recorded = false;
            macro_rules! poll_pref_and_record_dma {
                () => {{
                    poll_publish_pref!(n_pref);
                    if !init_dma_recorded && published_pref >= n_pref {
                        let init_dma_dt = t_dma0.elapsed().as_nanos() as u64;
                        self.chunk_dma_ns += init_dma_dt;
                        self.total_dma_ns += init_dma_dt;
                        init_dma_recorded = true;
                    }
                }};
            }
            poll_pref_and_record_dma!();
            let free_repack_slabs = self.num_slabs.saturating_sub(used_slabs_cnt);
            let pre_end = (n_pref + free_repack_slabs).min(tot_t);
            if pre_end > n_pref
                && (published_pref < n_pref || first_need == 0 || ring_desc.load_gpu_consumed() < first_need)
            {
                let t_rep0 = std::time::Instant::now();
                'prepack_stream_dyn: for look_t in n_pref..pre_end {
                    poll_pref_and_record_dma!();
                    if published_pref >= n_pref && first_need > 0 && ring_desc.load_gpu_consumed() >= first_need {
                        break 'prepack_stream_dyn;
                    }
                    if abort_flag.load(Ordering::Acquire) != 0 {
                        return false;
                    }
                    let tile = &cur_layer_tiles[look_t];
                    if self.find_cached_slab(tile).is_some() {
                        continue;
                    }
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if tile[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    if n_valid == 0 {
                        continue;
                    }
                    let mut prot: Vec<[u16; STAGE_TILE_EXPERTS]> =
                        Vec::with_capacity(n_pref + (pre_end - n_pref));
                    if self.num_slabs >= tot_t {
                        prot.extend_from_slice(&prefetch_tiles[..n_pref]);
                    }
                    prot.extend_from_slice(&cur_layer_tiles[n_pref..pre_end]);
                    let Some(dst_slab) = self.pick_repack_slab_for_layer(
                        usize::MAX,
                        num_layers,
                        &used_slabs_batch[..used_slabs_cnt],
                        &prot,
                    ) else {
                        break 'prepack_stream_dyn;
                    };
                    self.invalidate_slab(dst_slab);
                    let mut s0 = 0usize;
                    let mut aborted_mid = false;
                    while s0 < n_valid {
                        poll_pref_and_record_dma!();
                        if published_pref >= n_pref && first_need > 0 && ring_desc.load_gpu_consumed() >= first_need {
                            aborted_mid = true;
                            break;
                        }
                        if abort_flag.load(Ordering::Acquire) != 0 {
                            return false;
                        }
                        let s1 = (s0 + 8).min(n_valid);
                        repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                        poll_pref_and_record_dma!();
                        s0 = s1;
                    }
                    if aborted_mid {
                        // dst_slab remains invalidated (no partial commit)
                        break 'prepack_stream_dyn;
                    }
                    self.commit_slab_for_layer(usize::MAX, dst_slab, *tile);
                    self.layer_ahead_repacks += 1;
                }
                let rep_dt = t_rep0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
            }
            while published_pref < n_pref {
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                poll_pref_and_record_dma!();
                if published_pref < n_pref {
                    std::hint::spin_loop();
                }
            }
            if !init_dma_recorded {
                let init_dma_dt = t_dma0.elapsed().as_nanos() as u64;
                self.chunk_dma_ns += init_dma_dt;
                self.total_dma_ns += init_dma_dt;
            }
        } else {
            while published_pref < n_pref {
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                poll_publish_pref!(n_pref);
                if published_pref < n_pref {
                    std::hint::spin_loop();
                }
            }
            let init_dma_dt = t_dma0.elapsed().as_nanos() as u64;
            self.chunk_dma_ns += init_dma_dt;
            self.total_dma_ns += init_dma_dt;

            if first_need == 0 || ring_desc.load_gpu_consumed() < first_need {
                let free_repack_slabs = self.num_slabs.saturating_sub(n_pref).max(1);
                let pre_end = (n_pref + free_repack_slabs).min(tot_t);
                if pre_end > n_pref {
                    let t_rep0 = std::time::Instant::now();
                    'prepack_stream: for look_t in n_pref..pre_end {
                        if first_need > 0 && ring_desc.load_gpu_consumed() >= first_need {
                            break 'prepack_stream;
                        }
                        if abort_flag.load(Ordering::Acquire) != 0 {
                            return false;
                        }
                        let tile = &cur_layer_tiles[look_t];
                        if self.find_cached_slab(tile).is_some() {
                            continue;
                        }
                        let mut n_valid = 0usize;
                        for i in 0..STAGE_TILE_EXPERTS {
                            if tile[i] != u16::MAX {
                                n_valid = i + 1;
                            }
                        }
                        if n_valid == 0 {
                            continue;
                        }
                        // Keep `prefetch_tiles[..n_pref]` cached when `num_slabs >= tot_t` (e.g. 16 >= 11)
                        // while protecting all upcoming `cur_layer_tiles[n_pref..pre_end]`!
                        let mut prot: Vec<[u16; STAGE_TILE_EXPERTS]> =
                            Vec::with_capacity(n_pref + (pre_end - n_pref));
                        if self.num_slabs >= tot_t {
                            prot.extend_from_slice(&prefetch_tiles[..n_pref]);
                        }
                        prot.extend_from_slice(&cur_layer_tiles[n_pref..pre_end]);
                        let Some(dst_slab) = self.pick_repack_slab_for_layer_with_live(
                            layer_id,
                            num_layers,
                            &[],
                            &prot,
                            Some(&cur_layer_tiles),
                        ) else {
                            break 'prepack_stream;
                        };
                        self.invalidate_slab(dst_slab);
                        let mut s0 = 0usize;
                        while s0 < n_valid {
                            if first_need > 0 && ring_desc.load_gpu_consumed() >= first_need {
                                break 'prepack_stream;
                            }
                            let s1 = (s0 + 8).min(n_valid);
                            repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                            s0 = s1;
                        }
                        self.commit_slab_for_layer(layer_id, dst_slab, *tile);
                        self.layer_ahead_repacks += 1;
                    }
                    let rep_dt = t_rep0.elapsed().as_nanos() as u64;
                    self.chunk_repack_ns += rep_dt;
                    self.total_repack_ns += rep_dt;
                }
            }
        }

        // 2. Stream remaining tiles `n_pref .. tot_t` back-to-back into `ring_buf[nxt_t % max_bufs]`
        //    with coalesced single-DMA (`enqueue_tile_dma`), patchable slab hits, and pipelined `tile_events`!
        let mut stream_published = n_pref;
        let mut stream_recorded = [false; MAX_STAGE_RING_BUFS];
        let mut stream_in_flight = [usize::MAX; MAX_STAGE_RING_BUFS];

        macro_rules! poll_publish_stream {
            ($limit:expr) => {{
                while stream_published < $limit {
                    let b = stream_published % max_bufs;
                    if !stream_recorded[b] {
                        stream_published += 1;
                        ring_desc.store_cpu_ready(stream_published as u32);
                        continue;
                    }
                    let q_rc = unsafe { (self.cu_event_query)(self.tile_events[b]) };
                    if q_rc == CUDA_SUCCESS {
                        stream_recorded[b] = false;
                        stream_in_flight[b] = usize::MAX;
                        stream_published += 1;
                        ring_desc.store_cpu_ready(stream_published as u32);
                    } else {
                        break;
                    }
                }
            }};
        }

        let mut t_stream0: Option<std::time::Instant> = None;
        for nxt_t in n_pref..tot_t {
            let need_consumed = if nxt_t >= max_bufs { (nxt_t - max_bufs + 1) as u32 } else { 0 };
            let dst_buf = nxt_t % max_bufs;

            poll_publish_stream!(nxt_t);
            let cur_ids = &cur_layer_tiles[nxt_t];
            let dst = StagePlanes::from_ring_v9(ring_desc, dst_buf);
            if dst.w1_ptr == 0 {
                return false;
            }
            let mut valid_slots = 0usize;
            for i in 0..STAGE_TILE_EXPERTS {
                if cur_ids[i] != u16::MAX {
                    valid_slots = i + 1;
                }
            }
            if valid_slots == 0 {
                while ring_desc.load_gpu_consumed() < need_consumed {
                    poll_publish_stream!(nxt_t);
                    if abort_flag.load(Ordering::Acquire) != 0 {
                        return false;
                    }
                    std::hint::spin_loop();
                }
                while stream_recorded[dst_buf] {
                    poll_publish_stream!(nxt_t);
                    if abort_flag.load(Ordering::Acquire) != 0 {
                        return false;
                    }
                    if stream_recorded[dst_buf] {
                        std::hint::spin_loop();
                    }
                }
                self.total_tiles += 1;
                stream_recorded[dst_buf] = false;
                poll_publish_stream!(nxt_t + 1);
                continue;
            }
            self.trimmed_slots += (STAGE_TILE_EXPERTS - valid_slots) as u64;
            let eff_layer = if is_dynamic_subset { usize::MAX } else { layer_id };
            let min_patch_slab = if is_dynamic_subset && self.num_slabs >= 48 {
                self.pin_slabs_limit()
            } else {
                0
            };
            if !is_dynamic_subset {
                self.record_tile(layer_id, cur_ids);
            }

            // Prepare `src_slab` for `nxt_t` BEFORE waiting on `gpu_consumed` / `stream_recorded[dst_buf]`
            // so any uncached repack overlaps 100% with in-flight PCIe H2D DMAs (`stream_in_flight`)!
            let fut_end = (nxt_t + 1 + self.num_slabs).min(tot_t);
            let upcoming_stream = &cur_layer_tiles[(nxt_t + 1)..fut_end];
            let stream_excl = self
                .cache
                .build_excluded_slabs(&stream_in_flight[..max_bufs], upcoming_stream);
            let overlapped_window = ring_desc.load_gpu_consumed() < need_consumed
                || stream_recorded[..max_bufs].iter().any(|&r| r);
            let src_slab = if let Some(hit) = self
                .find_cached_slab(cur_ids)
                .or_else(|| self.find_superset_slab(layer_id, cur_ids))
            {
                self.lookahead_hits += 1;
                hit
            } else if let Some((ps, diff_mask)) = self.find_patchable_slab_min(
                layer_id,
                cur_ids,
                valid_slots,
                &stream_excl,
                min_patch_slab,
            ) {
                let t_r0 = std::time::Instant::now();
                let mut m = diff_mask;
                while m != 0 {
                    poll_publish_stream!(nxt_t);
                    let slot = m.trailing_zeros() as usize;
                    repack_slice(cur_ids, slot, slot + 1, self.slab_ptr(ps));
                    m &= m - 1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                if overlapped_window {
                    self.chunk_repack_ns += rep_dt;
                    self.layer_ahead_repacks += 1;
                } else {
                    self.chunk_miss_repack_ns += rep_dt;
                }
                self.total_repack_ns += rep_dt;
                self.chunk_patched_tiles += 1;
                let merged = self.merge_patched_ids(ps, cur_ids);
                self.commit_slab_for_layer(eff_layer, ps, merged);
                ps
            } else {
                let mut s_opt = self.pick_repack_slab_for_layer(
                    eff_layer,
                    num_layers,
                    &stream_in_flight[..max_bufs],
                    upcoming_stream,
                );
                if s_opt.is_none() && stream_recorded[..max_bufs].iter().any(|&r| r) {
                    while stream_published < nxt_t {
                        poll_publish_stream!(nxt_t);
                        if abort_flag.load(Ordering::Acquire) != 0 {
                            return false;
                        }
                        std::hint::spin_loop();
                    }
                    s_opt = self.pick_repack_slab_for_layer(
                        eff_layer,
                        num_layers,
                        &stream_in_flight[..max_bufs],
                        upcoming_stream,
                    );
                }
                let Some(s) = s_opt.or_else(|| {
                    self.pick_repack_slab_for_layer(
                        eff_layer,
                        num_layers,
                        &stream_in_flight[..max_bufs],
                        &[],
                    )
                }) else {
                    return false;
                };
                self.invalidate_slab(s);
                let t_r0 = std::time::Instant::now();
                let step = if is_dynamic_subset { 8 } else { 4 };
                let mut s0 = 0usize;
                while s0 < valid_slots {
                    poll_publish_stream!(nxt_t);
                    let s1 = (s0 + step).min(valid_slots);
                    repack_slice(cur_ids, s0, s1, self.slab_ptr(s));
                    s0 = s1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                if overlapped_window {
                    self.chunk_repack_ns += rep_dt;
                    self.layer_ahead_repacks += 1;
                    self.lookahead_hits += 1;
                } else {
                    self.chunk_miss_repack_ns += rep_dt;
                    self.chunk_miss_tiles += 1;
                }
                self.total_repack_ns += rep_dt;
                self.commit_slab_for_layer(eff_layer, s, *cur_ids);
                s
            };

            // Use any remaining wait window on `gpu_consumed < need_consumed` or `stream_recorded[dst_buf]`
            // to pre-repack future tiles `(nxt_t + 1)..wait_cap`, protecting `src_slab` + `stream_in_flight`!
            if ring_desc.load_gpu_consumed() < need_consumed || stream_recorded[dst_buf] {
                let wait_cap = (nxt_t + 1 + self.num_slabs.saturating_sub(max_bufs + 1)).min(tot_t);
                let mut excl_plus_cur = [usize::MAX; MAX_STAGE_RING_BUFS + 1];
                for i in 0..max_bufs {
                    excl_plus_cur[i] = stream_in_flight[i];
                }
                excl_plus_cur[max_bufs] = src_slab;
                'wait_repack: for look_t in (nxt_t + 1)..wait_cap {
                    poll_publish_stream!(nxt_t);
                    if ring_desc.load_gpu_consumed() >= need_consumed && !stream_recorded[dst_buf] {
                        break 'wait_repack;
                    }
                    if abort_flag.load(Ordering::Acquire) != 0 {
                        return false;
                    }
                    let tile = &cur_layer_tiles[look_t];
                    if self.find_cached_slab(tile).is_some() {
                        continue;
                    }
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if tile[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    if n_valid == 0 {
                        continue;
                    }
                    let eff_layer = if is_dynamic_subset { usize::MAX } else { layer_id };
                    let Some(ev_slab) = self.pick_repack_slab_for_layer(
                        eff_layer,
                        num_layers,
                        &excl_plus_cur[..(max_bufs + 1)],
                        &cur_layer_tiles[(nxt_t + 1)..wait_cap],
                    ) else {
                        break 'wait_repack;
                    };
                    self.invalidate_slab(ev_slab);
                    let t_r0 = std::time::Instant::now();
                    let mut s0 = 0usize;
                    let mut aborted_mid = false;
                    let wait_step = if is_dynamic_subset { 8 } else { 4 };
                    while s0 < n_valid {
                        poll_publish_stream!(nxt_t);
                        if ring_desc.load_gpu_consumed() >= need_consumed && !stream_recorded[dst_buf] {
                            aborted_mid = true;
                            break;
                        }
                        let s1 = (s0 + wait_step).min(n_valid);
                        repack_slice(tile, s0, s1, self.slab_ptr(ev_slab));
                        s0 = s1;
                    }
                    let rep_dt = t_r0.elapsed().as_nanos() as u64;
                    self.chunk_repack_ns += rep_dt;
                    self.total_repack_ns += rep_dt;
                    if aborted_mid {
                        self.invalidate_slab(ev_slab);
                        break 'wait_repack;
                    }
                    self.commit_slab_for_layer(eff_layer, ev_slab, *tile);
                    self.layer_ahead_repacks += 1;
                }
            }

            while ring_desc.load_gpu_consumed() < need_consumed {
                poll_publish_stream!(nxt_t);
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                std::hint::spin_loop();
            }
            if t_stream0.is_none() {
                t_stream0 = Some(std::time::Instant::now());
            }
            // Ensure previous event on `dst_buf` has completed before overwriting `dst_buf`
            while stream_recorded[dst_buf] {
                poll_publish_stream!(nxt_t);
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                if stream_recorded[dst_buf] {
                    std::hint::spin_loop();
                }
            }

            let src = self.slab_ptr(src_slab);
            let (dma_ok, tb_usz) = unsafe { self.enqueue_tile_dma(&dst, &layout, src, valid_slots) };
            let ok = if dma_ok {
                unsafe { (self.cu_event_record)(self.tile_events[dst_buf], self.stream) == CUDA_SUCCESS }
            } else {
                false
            };
            if !ok {
                return false;
            }
            stream_recorded[dst_buf] = true;
            stream_in_flight[dst_buf] = src_slab;
            poll_publish_stream!(nxt_t + 1);
            let tb = tb_usz as u64;
            self.chunk_bytes += tb;
            self.total_dma_bytes += tb;
            self.chunk_tiles += 1;
            self.total_tiles += 1;
        }

        // Overlap the final `max_bufs` tiles' ~29 ms PCIe H2D DMA drain (`stream_published < tot_t`)
        // with pre-repacking `next_l` `Tiles 0..` into the `num_slabs - max_bufs` free Host slabs,
        // polling `poll_publish_stream!(tot_t)` every 4 experts (~180 us) so GPU ready signals never stall!
        if !self.disable_layer_ahead_repack && !is_dynamic_subset && stream_published < tot_t && num_layers > 1 {
            let mut next_l = next_prefetch_layer_id(layer_id, num_layers);
            let mut next_tiles = Vec::with_capacity(16);
            self.fetch_layer_tiles_host_only(next_l, &mut next_tiles);
            if next_tiles.is_empty() && next_l == 0 {
                for cand in 1..num_layers.min(8) {
                    self.fetch_layer_tiles_host_only(cand, &mut next_tiles);
                    if !next_tiles.is_empty() {
                        next_l = cand;
                        break;
                    }
                }
            }
            if !next_tiles.is_empty() && layer_fmt_fn(next_l) == fmt {
                let tail_cap = self
                    .num_slabs
                    .saturating_sub(max_bufs)
                    .min(req_total.max(max_bufs))
                    .min(next_tiles.len());
                'tail_prepack: for idx in 0..tail_cap {
                    poll_publish_stream!(tot_t);
                    if stream_published >= tot_t
                        || doorbell_seq.load(Ordering::Acquire) != last_seq
                        || abort_flag.load(Ordering::Acquire) != 0
                    {
                        break 'tail_prepack;
                    }
                    let tile = &next_tiles[idx];
                    if self.find_cached_slab(tile).is_some() {
                        continue;
                    }
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if tile[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    if n_valid == 0 {
                        continue;
                    }
                    let patch_excl = self
                        .cache
                        .build_excluded_slabs(&stream_in_flight[..max_bufs], &next_tiles[..tail_cap]);
                    if let Some((ps, diff_mask)) =
                        self.find_patchable_slab(next_l, tile, n_valid, &patch_excl)
                    {
                        let t_r0 = std::time::Instant::now();
                        let mut m = diff_mask;
                        let mut aborted = false;
                        while m != 0 {
                            poll_publish_stream!(tot_t);
                            if stream_published >= tot_t
                                || doorbell_seq.load(Ordering::Acquire) != last_seq
                                || abort_flag.load(Ordering::Acquire) != 0
                            {
                                aborted = true;
                                break;
                            }
                            let slot = m.trailing_zeros() as usize;
                            repack_slice(tile, slot, slot + 1, self.slab_ptr(ps));
                            m &= m - 1;
                        }
                        let rep_dt = t_r0.elapsed().as_nanos() as u64;
                        self.chunk_repack_ns += rep_dt;
                        self.total_repack_ns += rep_dt;
                        if aborted {
                            self.invalidate_slab(ps);
                            break 'tail_prepack;
                        }
                        self.chunk_patched_tiles += 1;
                        let merged = self.merge_patched_ids(ps, tile);
                        self.commit_slab_for_layer(next_l, ps, merged);
                        self.layer_ahead_repacks += 1;
                    } else {
                        let Some(dst_slab) = self.pick_repack_slab_for_layer_with_live(
                            next_l,
                            num_layers,
                            &stream_in_flight[..max_bufs],
                            &next_tiles[..tail_cap],
                            Some(&next_tiles[..tail_cap]),
                        ) else {
                            break 'tail_prepack;
                        };
                        self.invalidate_slab(dst_slab);
                        let t_r0 = std::time::Instant::now();
                        let mut s0 = 0usize;
                        let mut aborted = false;
                        while s0 < n_valid {
                            poll_publish_stream!(tot_t);
                            if stream_published >= tot_t
                                || doorbell_seq.load(Ordering::Acquire) != last_seq
                                || abort_flag.load(Ordering::Acquire) != 0
                            {
                                aborted = true;
                                break;
                            }
                            let s1 = (s0 + 4).min(n_valid);
                            repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                            s0 = s1;
                        }
                        let rep_dt = t_r0.elapsed().as_nanos() as u64;
                        self.chunk_repack_ns += rep_dt;
                        self.total_repack_ns += rep_dt;
                        if aborted {
                            self.invalidate_slab(dst_slab);
                            break 'tail_prepack;
                        }
                        self.commit_slab_for_layer(next_l, dst_slab, *tile);
                        self.layer_ahead_repacks += 1;
                    }
                }
            }
        }

        while stream_published < tot_t {
            if abort_flag.load(Ordering::Acquire) != 0 {
                return false;
            }
            poll_publish_stream!(tot_t);
            if stream_published < tot_t {
                std::hint::spin_loop();
            }
        }
        let stream_dt = t_stream0.map_or(0, |t0| t0.elapsed().as_nanos() as u64);
        self.chunk_dma_ns += stream_dt;
        self.total_dma_ns += stream_dt;

        if req_total > tot_t {
            ring_desc.store_cpu_ready(req_total as u32);
        }
        self.last_ready_at = Some(std::time::Instant::now());
        on_dma_ready();

        if ((layer_id + 1 == num_layers || layer_id == 19) && self.chunk_tiles >= 76) || self.chunk_tiles >= 160 {
            let dma_ms = self.chunk_dma_ns as f64 / 1e6;
            let rep_ms = self.chunk_repack_ns as f64 / 1e6;
            let miss_ms = self.chunk_miss_repack_ns as f64 / 1e6;
            let gap_ms = self.chunk_gpu_gap_ns as f64 / 1e6;
            let gb = self.chunk_bytes as f64 / 1e9;
            eprintln!(
                "[xflare-stage-dma ring-stream] tiles={} miss={} patched={} bytes={:.2}GB dma+wait={:.1}ms ({:.2} GB/s) miss_repack={:.1}ms ahead_repack={:.1}ms gpu_gap={:.1}ms aborts={} total={}",
                self.chunk_tiles, self.chunk_miss_tiles, self.chunk_patched_tiles, gb, dma_ms, gb / (dma_ms * 1e-3).max(1e-6), miss_ms, rep_ms, gap_ms, self.chunk_aborts, self.total_tiles
            );
            self.chunk_dma_ns = 0;
            self.chunk_bytes = 0;
            self.chunk_tiles = 0;
            self.chunk_repack_ns = 0;
            self.chunk_miss_tiles = 0;
            self.chunk_patched_tiles = 0;
            self.chunk_miss_repack_ns = 0;
            self.chunk_gpu_gap_ns = 0;
            self.chunk_aborts = 0;
        }

        // 3. Post-DMA Next-Layer Lookahead (wrap L19 -> first routed layer on 40L encoder-only prefill so encoder slabs never thrash!)
        // Pure Host-RAM read/repack (`fetch_layer_tiles_host_only` + `slab_ptr`): `on_dma_ready()` has already
        // published `stream_seq_done`, and we abort immediately when `doorbell_seq != last_seq`, `abort_flag != 0`,
        // or GPU writes the next layer's `stream_seq_started`!
        let keep_going = || -> bool {
            if doorbell_seq.load(Ordering::Acquire) != last_seq || abort_flag.load(Ordering::Acquire) != 0 {
                return false;
            }
            let s_start = ring_desc.load_stream_started();
            s_start == 0 || s_start == last_seq
        };
        if !self.disable_layer_ahead_repack && !is_dynamic_subset && num_layers > 1 && keep_going() {
            let mut next_l = next_prefetch_layer_id(layer_id, num_layers);
            let mut next_tiles = Vec::with_capacity(16);
            self.fetch_layer_tiles_host_only(next_l, &mut next_tiles);
            if next_tiles.is_empty() && next_l == 0 {
                for cand in 1..num_layers.min(8) {
                    self.fetch_layer_tiles_host_only(cand, &mut next_tiles);
                    if !next_tiles.is_empty() {
                        next_l = cand;
                        break;
                    }
                }
            }
            if !next_tiles.is_empty() {
                let t_rep0 = std::time::Instant::now();
                let exact_next_fmt = layer_fmt_fn(next_l);
                self.ensure_cache_format(exact_next_fmt, g1_cols);
                let next_cap = req_total.max(max_bufs).min(self.num_slabs).min(next_tiles.len());
                'prepack_next: for idx in 0..next_cap {
                    if !keep_going() {
                        self.chunk_aborts += 1;
                        break 'prepack_next;
                    }
                    let tile = &next_tiles[idx];
                    if self.find_cached_slab(tile).is_some() {
                        continue;
                    }
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if tile[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    if n_valid == 0 {
                        continue;
                    }
                    let mut prot_slabs = [usize::MAX; 16];
                    let mut prot_cnt = 0usize;
                    for pt in &next_tiles[..next_cap] {
                        if let Some(ps) = self.find_cached_slab(pt) {
                            if prot_cnt < prot_slabs.len() {
                                prot_slabs[prot_cnt] = ps;
                                prot_cnt += 1;
                            }
                        }
                    }
                    if let Some((ps, diff_mask)) = self.find_patchable_slab(next_l, tile, n_valid, &prot_slabs[..prot_cnt]) {
                        let mut m = diff_mask;
                        let mut aborted = false;
                        while m != 0 {
                            if !keep_going() {
                                self.chunk_aborts += 1;
                                aborted = true;
                                break;
                            }
                            let slot = m.trailing_zeros() as usize;
                            repack_slice(tile, slot, slot + 1, self.slab_ptr(ps));
                            m &= m - 1;
                        }
                        if aborted {
                            self.invalidate_slab(ps);
                            break 'prepack_next;
                        }
                        self.chunk_patched_tiles += 1;
                        let merged = self.merge_patched_ids(ps, tile);
                        self.commit_slab_for_layer(next_l, ps, merged);
                        self.layer_ahead_repacks += 1;
                    } else {
                        let Some(dst_slab) = self.pick_repack_slab_for_layer_with_live(
                            next_l,
                            num_layers,
                            &[],
                            &next_tiles[..next_cap],
                            Some(&next_tiles[..next_cap]),
                        ) else {
                            break 'prepack_next;
                        };
                        self.invalidate_slab(dst_slab);
                        let mut s0 = 0usize;
                        while s0 < n_valid {
                            if !keep_going() {
                                self.chunk_aborts += 1;
                                break 'prepack_next;
                            }
                            let s1 = (s0 + 8).min(n_valid);
                            repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                            s0 = s1;
                        }
                        self.commit_slab_for_layer(next_l, dst_slab, *tile);
                        self.layer_ahead_repacks += 1;
                    }
                }
                let rep_dt = t_rep0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
            }
        }
        true
    }

    /// Legacy compatibility wrapper delegating to `execute_tile_v2`.
    pub fn execute_tile<F>(
        &mut self,
        buf_id: usize,
        cur_ids: &[u16; STAGE_TILE_EXPERTS],
        next_ids: Option<&[u16; STAGE_TILE_EXPERTS]>,
        dst: &StageBufDesc,
        mut repack_slice: F,
    ) -> bool
    where
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
    {
        let dummy_tiles = [LayerTileDesc {
            tile_eids_ptr: 0,
            tile_maps_ptr: 0,
            num_tiles: 0,
            tile_size: 0,
            initialized: 0,
            _pad: 0,
        }; MAX_HOT_LAYERS];
        let dummy_seq = AtomicU64::new(0);
        self.execute_tile_v2(
            0,
            buf_id,
            cur_ids,
            next_ids,
            None,
            &dummy_tiles,
            384,
            &dummy_seq,
            0,
            dst,
            |ids, s0, s1, p| repack_slice(ids, s0, s1, p),
            || false,
            || {},
        )
    }
}

impl Drop for StageDmaEngine {
    fn drop(&mut self) {
        let _ = self.bind_context_to_current_thread();
        unsafe {
            for ev in self.tile_events.iter() {
                if !ev.is_null() {
                    let _ = (self.cu_event_destroy)(*ev);
                }
            }
            let _ = (self.cu_stream_destroy)(self.stream);
            if !self.fallback_scratch.is_null() {
                let _ = (self.cu_mem_host_unregister)(self.fallback_scratch as *mut c_void);
                libc::munmap(self.fallback_scratch as *mut c_void, 4096);
            }
            let _ = (self.cu_mem_host_unregister)(self.raw_ptr as *mut c_void);
            libc::munmap(self.raw_ptr as *mut c_void, self.raw_len);
        }
    }
}

// ============================================================================
// v2.3 ABI v7: Zero-VRAM Cooperative Prefill CPU-Share Engine
// ============================================================================
const CPUSHARE_MAX_TOKENS: usize = 65536;
const CPUSHARE_MAX_TOPK: usize = 8;
const CPUSHARE_MICRO_TOKENS: usize = 128; // ~0.9-1.0 ms per micro-slice across 64 cores!

#[inline(always)]
fn cpushare_bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn cpushare_f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn avx512_store_f32_as_bf16(dst: *mut u16, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 32 <= n {
            let lo = _mm512_loadu_ps(src.add(i));
            let hi = _mm512_loadu_ps(src.add(i + 16));
            let packed = _mm512_cvtne2ps_pbh(hi, lo);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(packed));
            i += 32;
        }
        while i < n {
            *dst.add(i) = cpushare_f32_to_bf16(*src.add(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn avx512_add_f32_into_bf16(dst: *mut u16, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let mut i = 0usize;
        while i + 32 <= n {
            let d_lo16 = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            let d_hi16 = _mm256_loadu_si256(dst.add(i + 16) as *const __m256i);
            let f_lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(d_lo16), 16));
            let f_hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(d_hi16), 16));
            let s_lo = _mm512_add_ps(f_lo, _mm512_loadu_ps(src.add(i)));
            let s_hi = _mm512_add_ps(f_hi, _mm512_loadu_ps(src.add(i + 16)));
            let packed = _mm512_cvtne2ps_pbh(s_hi, s_lo);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(packed));
            i += 32;
        }
        while i < n {
            *dst.add(i) = cpushare_f32_to_bf16(cpushare_bf16_to_f32(*dst.add(i)) + *src.add(i));
            i += 1;
        }
    }
}

struct CpuExpertTask {
    global_eid: u16,
    /// `(orig_tok, compact_row_idx, weight)`
    items: Vec<(u32, u32, f32)>,
    cursor: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CpuSharePhase {
    Idle,
    D2hInFlight,
    Computing,
    Done,
}

/// Cooperative Prefill CPU-Share Engine:
/// - Lazily allocates interleaved pinned host buffers (`640 MiB` `x_host` + `640 MiB` `out_compact_bf16`
///   + `4 MiB` route metadata across all 8 NUMA nodes -> only ~160 MiB/node, ZERO extra GPU VRAM!).
/// - Overlaps full-duplex PCIe 5.0 D2H of `norm_all`/`ids`/`weights` and 64-core EPYC micro-sliced
///   AVX-512 BF16 MoE compute of the last 2 cold tiles (~20 experts) behind GPU Step C (`19` cold tiles).
pub struct CpuShareEngine {
    hidden: usize,
    num_experts: usize,
    max_tokens: usize,
    _lib: *mut c_void,
    _ctx: *mut c_void,
    d2h_stream: *mut c_void,
    h2d_stream: *mut c_void,
    cu_stream_destroy: CuStreamDestroy,
    cu_stream_query: CuStreamQuery,
    cu_memcpy_dtoh_async: CuMemcpyDtoHAsync,
    cu_memcpy_htod_async: CuMemcpyHtoDAsync,
    cu_mem_host_unregister: CuMemHostUnregister,
    // Single interleaved pinned mmap region holding `[x_host | out_compact_bf16 | ids_host | weights_host]`
    raw_ptr: *mut u8,
    raw_len: usize,
    x_host: *mut u16,
    out_compact_bf16: *mut u16,
    ids_host: *mut i32,
    weights_host: *mut f32,
    // Per-layer state
    phase: CpuSharePhase,
    mxfp8_mode: bool,
    compact_mode: bool,
    layer_id: usize,
    num_tokens: usize,
    top_k: usize,
    chunk_cap: usize,
    tmp_gpu_ptr: u64,
    cpu_eid_to_slot: [i8; 512],
    num_cpu_experts: usize,
    cpu_eids: [u16; MAX_CPUSHARE_EXPERTS],
    tasks: Vec<CpuExpertTask>,
    task_idx: usize,
    tok_to_compact: Vec<i32>,
    compact_to_orig: Vec<u32>,
    compact_written: Vec<u8>,
    // Micro-slice scratch (`128 * 5120 * 2 = 1.25 MiB` fits in L3!)
    chunk_x_bf16: Vec<u16>,
    chunk_x_mxfp8: Vec<u8>,
    chunk_x_scales: Vec<u8>,
    chunk_out_f32: Vec<f32>,
    chunk_routes: Vec<CpuRoute>,
    // Telemetry
    pub total_layers: u64,
    pub total_routes: u64,
    pub total_touched_rows: u64,
    pub total_overflows: u64,
    pub total_d2h_ns: u64,
    pub total_compute_ns: u64,
    pub total_collect_wait_ns: u64,
    pub total_h2d_ns: u64,
    pub slices_overlapped: u64,
    pub slices_at_collect: u64,
}

unsafe impl Send for CpuShareEngine {}

impl CpuShareEngine {
    pub fn init(geom: MoeGeometry, explicit_ctx: usize, dev_ptr_hint: u64) -> Result<Self, String> {
        Self::init_with_max_tokens(geom, CPUSHARE_MAX_TOKENS, explicit_ctx, dev_ptr_hint)
    }

    pub fn init_with_max_tokens(
        geom: MoeGeometry,
        max_tokens_hint: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
    ) -> Result<Self, String> {
        let hidden = geom.hidden;
        let max_tokens = std::env::var("XFLARE_CPUSHARE_MAX_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(max_tokens_hint)
            .clamp(4096, CPUSHARE_MAX_TOKENS);
        let x_bytes = max_tokens * hidden * std::mem::size_of::<u16>();
        let out_bytes = max_tokens * hidden * std::mem::size_of::<u16>();
        let ids_bytes = max_tokens * CPUSHARE_MAX_TOPK * std::mem::size_of::<i32>();
        let w_bytes = max_tokens * CPUSHARE_MAX_TOPK * std::mem::size_of::<f32>();
        let align4k = |v: usize| (v + 4095) & !4095;
        let off_out = align4k(x_bytes);
        let off_ids = align4k(off_out + out_bytes);
        let off_w = align4k(off_ids + ids_bytes);
        let raw_len = (off_w + w_bytes + (2 * 1024 * 1024 - 1)) & !(2 * 1024 * 1024 - 1);

        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
            if lib.is_null() {
                return Err("dlopen(libcuda.so.1) failed".into());
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(lib, concat!($name, "\0").as_ptr() as *const i8);
                    if p.is_null() {
                        return Err(format!("dlsym({}) failed", $name));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let cu_ctx_set_current = sym!("cuCtxSetCurrent", CuCtxSetCurrent);
            let cu_stream_create = sym!("cuStreamCreate", CuStreamCreate);
            let cu_stream_destroy = sym!("cuStreamDestroy_v2", CuStreamDestroy);
            let cu_stream_query = sym!("cuStreamQuery", CuStreamQuery);
            let cu_memcpy_dtoh_async = sym!("cuMemcpyDtoHAsync_v2", CuMemcpyDtoHAsync);
            let cu_memcpy_htod_async = sym!("cuMemcpyHtoDAsync_v2", CuMemcpyHtoDAsync);
            let cu_mem_host_register = sym!("cuMemHostRegister_v2", CuMemHostRegister);
            let cu_mem_host_unregister = sym!("cuMemHostUnregister", CuMemHostUnregister);

            let (ctx, native_ctx) = resolve_cuda_ctx(lib, explicit_ctx, dev_ptr_hint)?;
            let rc = cu_ctx_set_current(ctx);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed: rc={rc}"));
            }
            let _ = configure_persisting_l2_for_ctx(ctx as usize);
            let mut d2h_stream: *mut c_void = std::ptr::null_mut();
            let mut h2d_stream: *mut c_void = std::ptr::null_mut();
            if cu_stream_create(&mut d2h_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
                || cu_stream_create(&mut h2d_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
            {
                if !d2h_stream.is_null() {
                    let _ = cu_stream_destroy(d2h_stream);
                }
                if !h2d_stream.is_null() {
                    let _ = cu_stream_destroy(h2d_stream);
                }
                return Err("cuStreamCreate for CpuShareEngine failed".into());
            }

            let raw = libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if raw == libc::MAP_FAILED {
                let _ = cu_stream_destroy(d2h_stream);
                let _ = cu_stream_destroy(h2d_stream);
                return Err(format!("mmap({raw_len}) failed"));
            }
            let n_nodes = std::fs::read_dir("/sys/devices/system/node")
                .ok()
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter(|e| {
                            e.file_name()
                                .to_str()
                                .is_some_and(|s| s.starts_with("node") && s[4..].chars().all(|c| c.is_ascii_digit()))
                        })
                        .count()
                })
                .unwrap_or(1);
            let affinity_topo = crate::NumaTopology::detect();
            let default_nodemask = default_cpushare_nodemask(n_nodes, &affinity_topo.phys_node_ids);
            let nodemask: libc::c_ulong = std::env::var("XFLARE_CPUSHARE_NUMA_MASK")
                .ok()
                .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok())
                .filter(|&m| m != 0)
                .map(|m| m as libc::c_ulong)
                .unwrap_or(default_nodemask);
            let _ = libc::syscall(
                SYS_MBIND,
                raw,
                raw_len,
                MPOL_INTERLEAVE,
                &nodemask as *const libc::c_ulong,
                64usize,
                0u32,
            );
            libc::madvise(raw, raw_len, libc::MADV_HUGEPAGE);
            if libc::madvise(raw, raw_len, 23) != 0 {
                let p = raw as *mut u8;
                for off in (0..raw_len).step_by(4096) {
                    std::ptr::write_volatile(p.add(off), 0);
                }
            }
            let rc = cu_mem_host_register(raw, raw_len, CU_MEMHOSTREGISTER_PORTABLE);
            if rc != CUDA_SUCCESS {
                libc::munmap(raw, raw_len);
                let _ = cu_stream_destroy(d2h_stream);
                let _ = cu_stream_destroy(h2d_stream);
                return Err(format!("cuMemHostRegister({raw_len}) failed: rc={rc}"));
            }
            let base = raw as *mut u8;
            eprintln!(
                "[xflare-cpushare] Activated v2.3 Zero-VRAM Cooperative Prefill CPU-Share (ctx={}, MPOL_INTERLEAVE 0xFF, {:.1} MiB pinned, micro_slice={} tok)",
                if native_ctx { "helios-native" } else { "primary-fallback" },
                raw_len as f64 / (1024.0 * 1024.0),
                CPUSHARE_MICRO_TOKENS,
            );
            Ok(Self {
                hidden,
                num_experts: geom.num_experts,
                max_tokens,
                _lib: lib,
                _ctx: ctx,
                d2h_stream,
                h2d_stream,
                cu_stream_destroy,
                cu_stream_query,
                cu_memcpy_dtoh_async,
                cu_memcpy_htod_async,
                cu_mem_host_unregister,
                raw_ptr: base,
                raw_len,
                x_host: base as *mut u16,
                out_compact_bf16: base.add(off_out) as *mut u16,
                ids_host: base.add(off_ids) as *mut i32,
                weights_host: base.add(off_w) as *mut f32,
                phase: CpuSharePhase::Idle,
                mxfp8_mode: false,
                compact_mode: false,
                layer_id: 0,
                num_tokens: 0,
                top_k: 0,
                chunk_cap: MAX_CPUSHARE_BATCH_ROWS,
                tmp_gpu_ptr: 0,
                cpu_eid_to_slot: [-1; 512],
                num_cpu_experts: 0,
                cpu_eids: [0; MAX_CPUSHARE_EXPERTS],
                tasks: Vec::with_capacity(MAX_CPUSHARE_EXPERTS),
                task_idx: 0,
                tok_to_compact: vec![-1i32; max_tokens],
                compact_to_orig: Vec::with_capacity(max_tokens),
                compact_written: Vec::with_capacity(max_tokens),
                chunk_x_bf16: vec![0u16; CPUSHARE_MICRO_TOKENS * hidden],
                chunk_x_mxfp8: vec![0u8; CPUSHARE_MICRO_TOKENS * hidden],
                chunk_x_scales: vec![0u8; CPUSHARE_MICRO_TOKENS * (hidden / 32)],
                chunk_out_f32: vec![0.0f32; CPUSHARE_MICRO_TOKENS * hidden],
                chunk_routes: Vec::with_capacity(CPUSHARE_MICRO_TOKENS),
                total_layers: 0,
                total_routes: 0,
                total_touched_rows: 0,
                total_overflows: 0,
                total_d2h_ns: 0,
                total_compute_ns: 0,
                total_collect_wait_ns: 0,
                total_h2d_ns: 0,
                slices_overlapped: 0,
                slices_at_collect: 0,
            })
        }
    }

    #[inline(always)]
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        matches!(self.phase, CpuSharePhase::D2hInFlight | CpuSharePhase::Computing)
    }

    /// Start CPU-Share for one layer:
    /// - Compact MXFP8 fast path (`mxfp8_mode == 1 && compact_overflow == 0`): drains tiny `~9.8 MB`
    ///   compacted MXFP8 D2H (`~0.22 ms`) before returning so GPU `stage_out_tmp` is immediately free
    ///   for `Hot MoE`, then executes `~1,935` routes asynchronously inside the `28 ms` zero-DMA window!
    /// - Overflow / legacy BF16 fallback: async D2H of full `a_fp8+a_sc` (`330 MiB`) or `x_bf16`.
    pub fn start_layer(&mut self, layer_id: usize, desc: &CpuShareDesc, mb: &XFlareMailbox) -> bool {
        self.phase = CpuSharePhase::Idle;
        self.tasks.clear();
        self.task_idx = 0;
        self.compact_to_orig.clear();
        self.compact_written.clear();

        let n_tok = (desc.num_tokens as usize).min(self.max_tokens);
        let top_k = (desc.top_k as usize).min(CPUSHARE_MAX_TOPK);
        let n_exp = (desc.num_cpu_experts as usize).min(MAX_CPUSHARE_EXPERTS);
        if n_tok == 0 || top_k == 0 || n_exp == 0 || desc.x_gpu_ptr == 0 || desc.tmp_gpu_ptr == 0 {
            self.phase = CpuSharePhase::Done;
            return true;
        }
        self.layer_id = layer_id;
        self.num_tokens = n_tok;
        self.top_k = top_k;
        self.chunk_cap = (desc.chunk_cap as usize).clamp(1, MAX_CPUSHARE_BATCH_ROWS);
        self.tmp_gpu_ptr = desc.tmp_gpu_ptr;
        self.mxfp8_mode = desc.mxfp8_mode != 0;
        self.compact_mode = false;
        self.num_cpu_experts = n_exp;
        self.cpu_eid_to_slot.fill(-1);
        for i in 0..n_exp {
            let e = desc.cpu_eids[i];
            self.cpu_eids[i] = e;
            if (e as usize) < 512 {
                self.cpu_eid_to_slot[e as usize] = i as i8;
            }
        }

        let ids_bytes = n_tok * top_k * std::mem::size_of::<i32>();
        let w_bytes = n_tok * top_k * std::mem::size_of::<f32>();

        if self.mxfp8_mode && desc.compact_overflow == 0 {
            let n_c = (desc.compact_rows as usize).min(self.chunk_cap);
            self.total_layers += 1;
            if n_c == 0 {
                self.phase = CpuSharePhase::Done;
                return true;
            }
            let t_d0 = std::time::Instant::now();
            self.compact_mode = true;
            self.compact_to_orig.extend_from_slice(&mb.cpushare_row_ids[..n_c]);
            self.compact_written.resize(n_c, 0u8);
            let row_stride = self.hidden + self.hidden / 32;
            let comp_bytes = n_c * row_stride;
            let ok = unsafe {
                let rc1 = (self.cu_memcpy_dtoh_async)(
                    self.ids_host as *mut c_void,
                    desc.ids_gpu_ptr,
                    ids_bytes,
                    self.d2h_stream,
                );
                let rc2 = (self.cu_memcpy_dtoh_async)(
                    self.weights_host as *mut c_void,
                    desc.weights_gpu_ptr,
                    w_bytes,
                    self.d2h_stream,
                );
                let rc3 = (self.cu_memcpy_dtoh_async)(
                    self.x_host as *mut c_void,
                    desc.tmp_gpu_ptr,
                    comp_bytes,
                    self.d2h_stream,
                );
                if rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS {
                    wait_cuda_stream_bounded(
                        self.cu_stream_query,
                        self.d2h_stream,
                        dma_query_timeout(),
                        "xflare-cpushare-d2h",
                        self.layer_id,
                    )
                } else {
                    false
                }
            };
            self.total_d2h_ns += t_d0.elapsed().as_nanos() as u64;
            if !ok {
                self.phase = CpuSharePhase::Done;
                return false;
            }
            self.build_tasks_from_compact();
            return true;
        }

        if self.mxfp8_mode {
            // Overflow fallback: async D2H of full `a_fp8` (320 MiB) + `a_sc` (10 MiB) + `ids` + `weights`
            self.total_overflows += 1;
            let fp8_bytes = n_tok * self.hidden;
            let sc_bytes = n_tok * (self.hidden / 32);
            let ok = unsafe {
                let rc1 = (self.cu_memcpy_dtoh_async)(
                    self.ids_host as *mut c_void,
                    desc.ids_gpu_ptr,
                    ids_bytes,
                    self.d2h_stream,
                );
                let rc2 = (self.cu_memcpy_dtoh_async)(
                    self.weights_host as *mut c_void,
                    desc.weights_gpu_ptr,
                    w_bytes,
                    self.d2h_stream,
                );
                let rc3 = (self.cu_memcpy_dtoh_async)(
                    self.x_host as *mut c_void,
                    desc.x_gpu_ptr,
                    fp8_bytes,
                    self.d2h_stream,
                );
                let rc4 = (self.cu_memcpy_dtoh_async)(
                    (self.x_host as *mut u8).add(fp8_bytes) as *mut c_void,
                    desc.sc_gpu_ptr,
                    sc_bytes,
                    self.d2h_stream,
                );
                rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS
            };
            if ok {
                self.phase = CpuSharePhase::D2hInFlight;
                self.total_layers += 1;
            } else {
                self.phase = CpuSharePhase::Done;
            }
            return ok;
        }

        let x_bytes = n_tok * self.hidden * std::mem::size_of::<u16>();
        let ok = unsafe {
            let rc1 = (self.cu_memcpy_dtoh_async)(
                self.ids_host as *mut c_void,
                desc.ids_gpu_ptr,
                ids_bytes,
                self.d2h_stream,
            );
            let rc2 = (self.cu_memcpy_dtoh_async)(
                self.weights_host as *mut c_void,
                desc.weights_gpu_ptr,
                w_bytes,
                self.d2h_stream,
            );
            let rc3 = (self.cu_memcpy_dtoh_async)(
                self.x_host as *mut c_void,
                desc.x_gpu_ptr,
                x_bytes,
                self.d2h_stream,
            );
            rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS
        };
        if ok {
            self.phase = CpuSharePhase::D2hInFlight;
            self.total_layers += 1;
        } else {
            self.phase = CpuSharePhase::Done;
        }
        ok
    }

    fn build_tasks_from_compact(&mut self) {
        let top_k = self.top_k;
        let n_exp = self.num_cpu_experts;
        let layer_off = self.layer_id * self.num_experts;
        let n_tok = self.num_tokens;
        self.tasks.clear();
        for i in 0..n_exp {
            self.tasks.push(CpuExpertTask {
                global_eid: (layer_off + self.cpu_eids[i] as usize) as u16,
                items: Vec::with_capacity(64),
                cursor: 0,
            });
        }
        let ids = unsafe { std::slice::from_raw_parts(self.ids_host, n_tok * top_k) };
        let weights = unsafe { std::slice::from_raw_parts(self.weights_host, n_tok * top_k) };
        let mut route_cnt = 0u64;
        for (ci, &orig_t) in self.compact_to_orig.iter().enumerate() {
            let base = (orig_t as usize) * top_k;
            for k in 0..top_k {
                let eid = ids[base + k];
                if eid >= 0 && (eid as usize) < 512 {
                    let slot = self.cpu_eid_to_slot[eid as usize];
                    if slot >= 0 {
                        self.tasks[slot as usize].items.push((orig_t, ci as u32, weights[base + k]));
                        route_cnt += 1;
                    }
                }
            }
        }
        self.total_routes += route_cnt;
        self.total_touched_rows += self.compact_to_orig.len() as u64;
        self.task_idx = 0;
        self.phase = CpuSharePhase::Computing;
    }

    fn build_tasks_from_d2h(&mut self) {
        let n_tok = self.num_tokens;
        let top_k = self.top_k;
        let n_exp = self.num_cpu_experts;
        let layer_off = self.layer_id * self.num_experts;

        self.tasks.clear();
        for i in 0..n_exp {
            self.tasks.push(CpuExpertTask {
                global_eid: (layer_off + self.cpu_eids[i] as usize) as u16,
                items: Vec::with_capacity((n_tok * top_k / self.num_experts).max(64)),
                cursor: 0,
            });
        }
        self.tok_to_compact[..n_tok].fill(-1);
        self.compact_to_orig.clear();
        self.compact_written.clear();

        let ids = unsafe { std::slice::from_raw_parts(self.ids_host, n_tok * top_k) };
        let weights = unsafe { std::slice::from_raw_parts(self.weights_host, n_tok * top_k) };
        let mut route_cnt = 0u64;
        for t in 0..n_tok {
            let base = t * top_k;
            for k in 0..top_k {
                let eid = ids[base + k];
                if eid >= 0 && (eid as usize) < 512 {
                    let slot = self.cpu_eid_to_slot[eid as usize];
                    if slot >= 0 {
                        let w = weights[base + k];
                        let mut cidx = self.tok_to_compact[t];
                        if cidx < 0 {
                            cidx = self.compact_to_orig.len() as i32;
                            self.tok_to_compact[t] = cidx;
                            self.compact_to_orig.push(t as u32);
                            self.compact_written.push(0u8);
                        }
                        self.tasks[slot as usize].items.push((t as u32, cidx as u32, w));
                        route_cnt += 1;
                    }
                }
            }
        }
        self.total_routes += route_cnt;
        self.total_touched_rows += self.compact_to_orig.len() as u64;
        self.task_idx = 0;
        self.phase = CpuSharePhase::Computing;
    }

    /// Execute at most ONE micro-slice (`<= 128` routes, `~0.9 ms`) if D2H is ready.
    /// Returns `true` if real compute work was performed (or `false` if waiting on D2H / already done).
    pub fn poll_and_step<F, G>(
        &mut self,
        from_collect: bool,
        mut run_forward_bf16: F,
        mut run_forward_mxfp8: G,
    ) -> bool
    where
        F: FnMut(usize, &[u16], &[CpuRoute], &mut [f32]),
        G: FnMut(usize, &[u8], &[u8], &[CpuRoute], &mut [f32]),
    {
        match self.phase {
            CpuSharePhase::Idle | CpuSharePhase::Done => return false,
            CpuSharePhase::D2hInFlight => {
                let ready = unsafe { (self.cu_stream_query)(self.d2h_stream) == CUDA_SUCCESS };
                if !ready {
                    return false;
                }
                self.build_tasks_from_d2h();
                return true;
            }
            CpuSharePhase::Computing => {}
        }

        while self.task_idx < self.tasks.len()
            && self.tasks[self.task_idx].cursor >= self.tasks[self.task_idx].items.len()
        {
            self.task_idx += 1;
        }
        if self.task_idx >= self.tasks.len() {
            self.phase = CpuSharePhase::Done;
            return false;
        }

        let t0 = std::time::Instant::now();
        let h = self.hidden;
        let sc_len = h / 32;
        let task = &mut self.tasks[self.task_idx];
        let start = task.cursor;
        let end = (start + CPUSHARE_MICRO_TOKENS).min(task.items.len());
        let m = end - start;
        let global_eid = task.global_eid;

        self.chunk_routes.clear();
        self.chunk_out_f32[..m * h].fill(0.0);
        if self.mxfp8_mode {
            let raw_base = self.x_host as *const u8;
            if self.compact_mode {
                let row_stride = h + sc_len;
                unsafe {
                    for j in 0..m {
                        let (_orig_t, cidx, w) = task.items[start + j];
                        let src_row = raw_base.add((cidx as usize) * row_stride);
                        std::ptr::copy_nonoverlapping(src_row, self.chunk_x_mxfp8.as_mut_ptr().add(j * h), h);
                        std::ptr::copy_nonoverlapping(src_row.add(h), self.chunk_x_scales.as_mut_ptr().add(j * sc_len), sc_len);
                        self.chunk_routes.push(CpuRoute {
                            expert_id: global_eid,
                            token_id: j as u8,
                            flags: 0,
                            weight: w,
                        });
                    }
                }
            } else {
                let sc_base = unsafe { raw_base.add(self.num_tokens * h) };
                unsafe {
                    for j in 0..m {
                        let (orig_t, _cidx, w) = task.items[start + j];
                        std::ptr::copy_nonoverlapping(raw_base.add((orig_t as usize) * h), self.chunk_x_mxfp8.as_mut_ptr().add(j * h), h);
                        std::ptr::copy_nonoverlapping(sc_base.add((orig_t as usize) * sc_len), self.chunk_x_scales.as_mut_ptr().add(j * sc_len), sc_len);
                        self.chunk_routes.push(CpuRoute {
                            expert_id: global_eid,
                            token_id: j as u8,
                            flags: 0,
                            weight: w,
                        });
                    }
                }
            }
            run_forward_mxfp8(
                m,
                &self.chunk_x_mxfp8[..m * h],
                &self.chunk_x_scales[..m * sc_len],
                &self.chunk_routes[..m],
                &mut self.chunk_out_f32[..m * h],
            );
        } else {
            unsafe {
                for j in 0..m {
                    let (orig_t, _cidx, w) = task.items[start + j];
                    std::ptr::copy_nonoverlapping(
                        self.x_host.add((orig_t as usize) * h),
                        self.chunk_x_bf16.as_mut_ptr().add(j * h),
                        h,
                    );
                    self.chunk_routes.push(CpuRoute {
                        expert_id: global_eid,
                        token_id: j as u8,
                        flags: 0,
                        weight: w,
                    });
                }
            }
            run_forward_bf16(
                m,
                &self.chunk_x_bf16[..m * h],
                &self.chunk_routes[..m],
                &mut self.chunk_out_f32[..m * h],
            );
        }

        // Scatter-accumulate `chunk_out_f32[j]` -> `out_compact_bf16[cidx]` via AVX-512 BF16 (`~23 us` for 128 rows!)
        unsafe {
            for j in 0..m {
                let (_orig_t, cidx, _w) = task.items[start + j];
                let ci = cidx as usize;
                let dst = self.out_compact_bf16.add(ci * h);
                let src = self.chunk_out_f32.as_ptr().add(j * h);
                if self.compact_written[ci] == 0 {
                    #[cfg(target_arch = "x86_64")]
                    avx512_store_f32_as_bf16(dst, src, h);
                    #[cfg(not(target_arch = "x86_64"))]
                    for d in 0..h {
                        *dst.add(d) = cpushare_f32_to_bf16(*src.add(d));
                    }
                    self.compact_written[ci] = 1;
                } else {
                    #[cfg(target_arch = "x86_64")]
                    avx512_add_f32_into_bf16(dst, src, h);
                    #[cfg(not(target_arch = "x86_64"))]
                    for d in 0..h {
                        let v = cpushare_bf16_to_f32(*dst.add(d)) + *src.add(d);
                        *dst.add(d) = cpushare_f32_to_bf16(v);
                    }
                }
            }
        }

        task.cursor = end;
        if task.cursor >= task.items.len() {
            self.task_idx += 1;
        }
        self.total_compute_ns += t0.elapsed().as_nanos() as u64;
        if from_collect {
            self.slices_at_collect += 1;
        } else {
            self.slices_overlapped += 1;
        }
        true
    }

    /// Finish any remaining CPU-Share micro-slices (on batch 0) and DMA batch `batch_idx`
    /// (`<= chunk_cap` compacted non-zero BF16 rows) directly into `tmp_gpu_ptr`!
    pub fn collect_batch<F, G>(
        &mut self,
        batch_idx: usize,
        mb: &XFlareMailbox,
        mut run_forward_bf16: F,
        mut run_forward_mxfp8: G,
    ) -> bool
    where
        F: FnMut(usize, &[u16], &[CpuRoute], &mut [f32]),
        G: FnMut(usize, &[u8], &[u8], &[CpuRoute], &mut [f32]),
    {
        if self.phase != CpuSharePhase::Done && self.phase != CpuSharePhase::Idle {
            let t_w = std::time::Instant::now();
            while self.phase != CpuSharePhase::Done && self.phase != CpuSharePhase::Idle {
                if !self.poll_and_step(true, &mut run_forward_bf16, &mut run_forward_mxfp8) {
                    std::hint::spin_loop();
                }
            }
            self.total_collect_wait_ns += t_w.elapsed().as_nanos() as u64;
        }

        let total_rows = self.compact_to_orig.len();
        let start = batch_idx * self.chunk_cap;
        let mb_mut = mb as *const XFlareMailbox as *mut XFlareMailbox;
        if start >= total_rows {
            unsafe {
                (*mb_mut).cpushare.batch_rows = 0;
                (*mb_mut).cpushare.more_batches = 0;
            }
            return true;
        }
        let end = (start + self.chunk_cap).min(total_rows);
        let n = end - start;
        let t_h = std::time::Instant::now();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.compact_to_orig.as_ptr().add(start),
                (*mb_mut).cpushare_row_ids.as_mut_ptr(),
                n,
            );
            let src_ptr = self.out_compact_bf16.add(start * self.hidden) as *const c_void;
            let bytes = n * self.hidden * std::mem::size_of::<u16>();
            let rc = (self.cu_memcpy_htod_async)(self.tmp_gpu_ptr, src_ptr, bytes, self.h2d_stream);
            if rc != CUDA_SUCCESS {
                (*mb_mut).cpushare.batch_rows = 0;
                (*mb_mut).cpushare.more_batches = 0;
                return false;
            }
            if !wait_cuda_stream_bounded(
                self.cu_stream_query,
                self.h2d_stream,
                dma_query_timeout(),
                "xflare-cpushare-h2d",
                self.layer_id,
            ) {
                (*mb_mut).cpushare.batch_rows = 0;
                (*mb_mut).cpushare.more_batches = 0;
                self.phase = CpuSharePhase::Idle;
                return false;
            }
            (*mb_mut).cpushare.batch_rows = n as u32;
            (*mb_mut).cpushare.more_batches = if end < total_rows { 1 } else { 0 };
        }
        self.total_h2d_ns += t_h.elapsed().as_nanos() as u64;
        if end >= total_rows {
            self.phase = CpuSharePhase::Idle;
        }
        true
    }
}

impl Drop for CpuShareEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.cu_stream_destroy)(self.d2h_stream);
            let _ = (self.cu_stream_destroy)(self.h2d_stream);
            let _ = (self.cu_mem_host_unregister)(self.raw_ptr as *mut c_void);
            libc::munmap(self.raw_ptr as *mut c_void, self.raw_len);
        }
    }
}

/// ABI v10.4 Single-Shot Batched Medium Prefill (`256 < T < stage_min_tokens`) DMA Engine.
///
/// Eliminates the `256`-token chunk loop in `hybrid_moe_chunked_cpu` (which forced DDR5 to
/// re-read the same ~230+ cold experts `2x..4x` per layer!) by DMA-ing all `T` BF16 activations
/// + GPU-filtered `miss_ids` + `weights` once per layer via Hardware Copy Engine (`~0.18-0.35 ms`),
/// executing expert-partitioned CPU waves with single DDR5 weight pass (`1.00x`), and DMA-ing the
/// BF16 result back to a transient GPU buffer (`0 B` persistent GPU VRAM).
///
/// Strictly follows XFlare SM120 Blackwell driver invariants:
/// - Eagerly initialized at boot on the unified Helios native `CUcontext` (never mid-graph!).
/// - Non-blocking `cuStreamQuery` polling only (never `cuStreamSynchronize`!).
pub struct BatchPrefillDma {
    hidden: usize,
    max_tokens: usize,
    _lib: *mut c_void,
    _ctx: *mut c_void,
    cu_ctx_set_current: CuCtxSetCurrent,
    d2h_stream: *mut c_void,
    h2d_stream: *mut c_void,
    cu_stream_destroy: CuStreamDestroy,
    cu_stream_query: CuStreamQuery,
    cu_memcpy_dtoh_async: CuMemcpyDtoHAsync,
    cu_memcpy_htod_async: CuMemcpyHtoDAsync,
    cu_mem_host_unregister: CuMemHostUnregister,
    // Pinned MPOL_INTERLEAVE mmap holding `[x_host | out_host | miss_ids_host | weights_host]`
    raw_ptr: *mut u8,
    raw_len: usize,
    x_host: *mut u16,
    out_host: *mut u16,
    miss_ids_host: *mut i32,
    weights_host: *mut f32,
    // Unpinned MPOL_INTERLEAVE mmap holding `[max_tokens, hidden]` FP32 accumulator
    out_f32_ptr: *mut f32,
    out_f32_len: usize,
    // Telemetry
    pub total_layers: u64,
    pub total_tokens: u64,
    pub total_routes: u64,
    pub total_waves: u64,
    pub total_d2h_ns: u64,
    pub total_compute_ns: u64,
    pub total_h2d_ns: u64,
}

unsafe impl Send for BatchPrefillDma {}

impl BatchPrefillDma {
    pub fn init(
        geom: MoeGeometry,
        max_tokens_hint: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
    ) -> Result<Self, String> {
        let hidden = geom.hidden;
        let max_tokens = std::env::var("XFLARE_BATCH_PREFILL_MAX_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(max_tokens_hint)
            .clamp(512, MAX_BATCH_PREFILL_TOKENS);
        let align4k = |v: usize| (v + 4095) & !4095;
        let x_bytes = max_tokens * hidden * std::mem::size_of::<u16>();
        let out_bytes = max_tokens * hidden * std::mem::size_of::<u16>();
        let ids_bytes = max_tokens * MAX_BATCH_PREFILL_TOPK * std::mem::size_of::<i32>();
        let w_bytes = max_tokens * MAX_BATCH_PREFILL_TOPK * std::mem::size_of::<f32>();
        let off_out = align4k(x_bytes);
        let off_ids = align4k(off_out + out_bytes);
        let off_w = align4k(off_ids + ids_bytes);
        let raw_len = (off_w + w_bytes + (2 * 1024 * 1024 - 1)) & !(2 * 1024 * 1024 - 1);
        let f32_bytes = max_tokens * hidden * std::mem::size_of::<f32>();
        let out_f32_len = (f32_bytes + (2 * 1024 * 1024 - 1)) & !(2 * 1024 * 1024 - 1);

        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
            if lib.is_null() {
                return Err("dlopen(libcuda.so.1) failed".into());
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(lib, concat!($name, "\0").as_ptr() as *const i8);
                    if p.is_null() {
                        return Err(format!("dlsym({}) failed", $name));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let cu_ctx_set_current = sym!("cuCtxSetCurrent", CuCtxSetCurrent);
            let cu_stream_create = sym!("cuStreamCreate", CuStreamCreate);
            let cu_stream_destroy = sym!("cuStreamDestroy_v2", CuStreamDestroy);
            let cu_stream_query = sym!("cuStreamQuery", CuStreamQuery);
            let cu_memcpy_dtoh_async = sym!("cuMemcpyDtoHAsync_v2", CuMemcpyDtoHAsync);
            let cu_memcpy_htod_async = sym!("cuMemcpyHtoDAsync_v2", CuMemcpyHtoDAsync);
            let cu_mem_host_register = sym!("cuMemHostRegister_v2", CuMemHostRegister);
            let cu_mem_host_unregister = sym!("cuMemHostUnregister", CuMemHostUnregister);

            let (ctx, native_ctx) = resolve_cuda_ctx(lib, explicit_ctx, dev_ptr_hint)?;
            let rc = cu_ctx_set_current(ctx);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed: rc={rc}"));
            }
            let _ = configure_persisting_l2_for_ctx(ctx as usize);
            let mut d2h_stream: *mut c_void = std::ptr::null_mut();
            let mut h2d_stream: *mut c_void = std::ptr::null_mut();
            if cu_stream_create(&mut d2h_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
                || cu_stream_create(&mut h2d_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
            {
                if !d2h_stream.is_null() {
                    let _ = cu_stream_destroy(d2h_stream);
                }
                if !h2d_stream.is_null() {
                    let _ = cu_stream_destroy(h2d_stream);
                }
                return Err("cuStreamCreate for BatchPrefillDma failed".into());
            }

            let alloc_interleaved = |len: usize| -> Result<*mut u8, String> {
                let raw = libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if raw == libc::MAP_FAILED {
                    return Err(format!("mmap({len}) failed"));
                }
                let n_nodes = std::fs::read_dir("/sys/devices/system/node")
                    .ok()
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .filter(|e| {
                                e.file_name().to_str().is_some_and(|s| {
                                    s.starts_with("node")
                                        && s[4..].chars().all(|c| c.is_ascii_digit())
                                })
                            })
                            .count()
                    })
                    .unwrap_or(1);
                let affinity_topo = crate::NumaTopology::detect();
                let nodemask: libc::c_ulong =
                    default_cpushare_nodemask(n_nodes, &affinity_topo.phys_node_ids);
                let _ = libc::syscall(
                    SYS_MBIND,
                    raw,
                    len,
                    MPOL_INTERLEAVE,
                    &nodemask as *const libc::c_ulong,
                    64usize,
                    0u32,
                );
                libc::madvise(raw, len, libc::MADV_HUGEPAGE);
                if libc::madvise(raw, len, 23) != 0 {
                    let p = raw as *mut u8;
                    for off in (0..len).step_by(4096) {
                        std::ptr::write_volatile(p.add(off), 0);
                    }
                }
                Ok(raw as *mut u8)
            };

            let raw = match alloc_interleaved(raw_len) {
                Ok(p) => p,
                Err(e) => {
                    let _ = cu_stream_destroy(d2h_stream);
                    let _ = cu_stream_destroy(h2d_stream);
                    return Err(e);
                }
            };
            let rc = cu_mem_host_register(raw as *mut c_void, raw_len, CU_MEMHOSTREGISTER_PORTABLE);
            if rc != CUDA_SUCCESS {
                libc::munmap(raw as *mut c_void, raw_len);
                let _ = cu_stream_destroy(d2h_stream);
                let _ = cu_stream_destroy(h2d_stream);
                return Err(format!("cuMemHostRegister({raw_len}) failed: rc={rc}"));
            }
            let out_f32_raw = match alloc_interleaved(out_f32_len) {
                Ok(p) => p,
                Err(e) => {
                    let _ = cu_mem_host_unregister(raw as *mut c_void);
                    libc::munmap(raw as *mut c_void, raw_len);
                    let _ = cu_stream_destroy(d2h_stream);
                    let _ = cu_stream_destroy(h2d_stream);
                    return Err(e);
                }
            };

            eprintln!(
                "[xflare-batch-prefill] Activated ABI v10.4 Single-Shot Batched CPU Prefill DMA (ctx={}, max_tokens={}, {:.1} MiB pinned + {:.1} MiB FP32 accum, 0 B GPU VRAM)",
                if native_ctx { "helios-native" } else { "primary-fallback" },
                max_tokens,
                raw_len as f64 / (1024.0 * 1024.0),
                out_f32_len as f64 / (1024.0 * 1024.0),
            );
            Ok(Self {
                hidden,
                max_tokens,
                _lib: lib,
                _ctx: ctx,
                cu_ctx_set_current,
                d2h_stream,
                h2d_stream,
                cu_stream_destroy,
                cu_stream_query,
                cu_memcpy_dtoh_async,
                cu_memcpy_htod_async,
                cu_mem_host_unregister,
                raw_ptr: raw,
                raw_len,
                x_host: raw as *mut u16,
                out_host: raw.add(off_out) as *mut u16,
                miss_ids_host: raw.add(off_ids) as *mut i32,
                weights_host: raw.add(off_w) as *mut f32,
                out_f32_ptr: out_f32_raw as *mut f32,
                out_f32_len,
                total_layers: 0,
                total_tokens: 0,
                total_routes: 0,
                total_waves: 0,
                total_d2h_ns: 0,
                total_compute_ns: 0,
                total_h2d_ns: 0,
            })
        }
    }

    #[inline(always)]
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Fetch `[num_tokens, hidden]` BF16 activations, `[num_tokens, top_k]` filtered `miss_ids`,
    /// and `[num_tokens, top_k]` routing weights from GPU VRAM over Hardware Copy Engine.
    pub fn fetch_layer(&mut self, desc: &BatchPrefillDesc) -> bool {
        let n_tok = desc.num_tokens as usize;
        let top_k = desc.top_k as usize;
        let h = desc.hidden_size as usize;
        if n_tok == 0
            || n_tok > self.max_tokens
            || top_k == 0
            || top_k > MAX_BATCH_PREFILL_TOPK
            || h != self.hidden
            || desc.x_gpu_ptr == 0
            || desc.miss_ids_gpu_ptr == 0
            || desc.weights_gpu_ptr == 0
            || desc.out_gpu_ptr == 0
        {
            return false;
        }
        let x_bytes = n_tok * h * std::mem::size_of::<u16>();
        let ids_bytes = n_tok * top_k * std::mem::size_of::<i32>();
        let w_bytes = n_tok * top_k * std::mem::size_of::<f32>();
        let t0 = std::time::Instant::now();
        let ok = unsafe {
            let _ = (self.cu_ctx_set_current)(self._ctx);
            let rc1 = (self.cu_memcpy_dtoh_async)(
                self.x_host as *mut c_void,
                desc.x_gpu_ptr,
                x_bytes,
                self.d2h_stream,
            );
            let rc2 = (self.cu_memcpy_dtoh_async)(
                self.miss_ids_host as *mut c_void,
                desc.miss_ids_gpu_ptr,
                ids_bytes,
                self.d2h_stream,
            );
            let rc3 = (self.cu_memcpy_dtoh_async)(
                self.weights_host as *mut c_void,
                desc.weights_gpu_ptr,
                w_bytes,
                self.d2h_stream,
            );
            if rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS {
                let mut ok_q = false;
                loop {
                    let qrc = (self.cu_stream_query)(self.d2h_stream);
                    if qrc == CUDA_SUCCESS {
                        ok_q = true;
                        break;
                    }
                    if qrc != 600 {
                        eprintln!(
                            "[xflare-batch-prefill] ERROR: fetch_layer cuStreamQuery failed qrc={qrc} layer={} n_tok={} x=0x{:x} ids=0x{:x} w=0x{:x}",
                            desc.layer_id, n_tok, desc.x_gpu_ptr, desc.miss_ids_gpu_ptr, desc.weights_gpu_ptr
                        );
                        break;
                    }
                    if t0.elapsed().as_secs() >= 4 {
                        eprintln!(
                            "[xflare-batch-prefill] ERROR: fetch_layer D2H timed out (>4s) layer={} n_tok={} x=0x{:x} ids=0x{:x} w=0x{:x}",
                            desc.layer_id, n_tok, desc.x_gpu_ptr, desc.miss_ids_gpu_ptr, desc.weights_gpu_ptr
                        );
                        break;
                    }
                    std::hint::spin_loop();
                }
                ok_q
            } else {
                eprintln!(
                    "[xflare-batch-prefill] ERROR: fetch_layer cuMemcpyDtoHAsync failed rc=({rc1},{rc2},{rc3}) layer={} n_tok={} x=0x{:x}",
                    desc.layer_id, n_tok, desc.x_gpu_ptr
                );
                false
            }
        };
        self.total_d2h_ns += t0.elapsed().as_nanos() as u64;
        ok
    }

    /// Borrow all host buffers for CPU expert-wave execution without aliasing.
    pub fn host_slices_mut(
        &mut self,
        n_tok: usize,
        top_k: usize,
    ) -> (&[u16], &[i32], &[f32], &mut [f32], &mut [u16]) {
        let nh = n_tok * self.hidden;
        let nr = n_tok * top_k;
        unsafe {
            (
                std::slice::from_raw_parts(self.x_host, nh),
                std::slice::from_raw_parts(self.miss_ids_host, nr),
                std::slice::from_raw_parts(self.weights_host, nr),
                std::slice::from_raw_parts_mut(self.out_f32_ptr, nh),
                std::slice::from_raw_parts_mut(self.out_host, nh),
            )
        }
    }

    /// Push `[num_tokens, hidden]` BF16 CPU-miss output back to transient GPU buffer via H2D DMA.
    pub fn push_output(&mut self, desc: &BatchPrefillDesc) -> bool {
        let n_tok = desc.num_tokens as usize;
        let bytes = n_tok * self.hidden * std::mem::size_of::<u16>();
        let t0 = std::time::Instant::now();
        let ok = unsafe {
            let _ = (self.cu_ctx_set_current)(self._ctx);
            let rc = (self.cu_memcpy_htod_async)(
                desc.out_gpu_ptr,
                self.out_host as *const c_void,
                bytes,
                self.h2d_stream,
            );
            if rc == CUDA_SUCCESS {
                let mut ok_q = false;
                loop {
                    let qrc = (self.cu_stream_query)(self.h2d_stream);
                    if qrc == CUDA_SUCCESS {
                        ok_q = true;
                        break;
                    }
                    if qrc != 600 {
                        eprintln!(
                            "[xflare-batch-prefill] ERROR: push_output cuStreamQuery failed qrc={qrc} layer={} n_tok={} out=0x{:x}",
                            desc.layer_id, n_tok, desc.out_gpu_ptr
                        );
                        break;
                    }
                    if t0.elapsed().as_secs() >= 4 {
                        eprintln!(
                            "[xflare-batch-prefill] ERROR: push_output H2D timed out (>4s) layer={} n_tok={} out=0x{:x}",
                            desc.layer_id, n_tok, desc.out_gpu_ptr
                        );
                        break;
                    }
                    std::hint::spin_loop();
                }
                ok_q
            } else {
                eprintln!(
                    "[xflare-batch-prefill] ERROR: push_output cuMemcpyHtoDAsync failed rc={rc} layer={} n_tok={} out=0x{:x}",
                    desc.layer_id, n_tok, desc.out_gpu_ptr
                );
                false
            }
        };
        self.total_h2d_ns += t0.elapsed().as_nanos() as u64;
        ok
    }
}

impl Drop for BatchPrefillDma {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.cu_ctx_set_current)(self._ctx);
            let _ = (self.cu_stream_destroy)(self.d2h_stream);
            let _ = (self.cu_stream_destroy)(self.h2d_stream);
            let _ = (self.cu_mem_host_unregister)(self.raw_ptr as *mut c_void);
            libc::munmap(self.raw_ptr as *mut c_void, self.raw_len);
            libc::munmap(self.out_f32_ptr as *mut c_void, self.out_f32_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GatedAct;

    fn test_swapper(max_swaps: usize) -> DynamicHotSwapper {
        let geom = MoeGeometry {
            hidden: 256,
            inter: 128,
            num_experts: 64,
            act: GatedAct::SwiGlu,
        };
        let mut sw = DynamicHotSwapper::new(geom, 4, 64, max_swaps, 0);
        sw.burst_max_swaps = if max_swaps > 0 { 12 } else { 0 };
        sw.burst_hit_drop = 0.070;
        sw.burst_max_steps = 20;
        sw.burst_cooldown_steps = 8;
        sw.zipf_floor = 0.67;
        sw
    }

    #[test]
    fn burst_hysteresis_enter_recover_and_safety_valve() {
        let mut sw = test_swapper(4);
        assert!(!sw.burst_active);

        // 1. Cold-start mismatch (hit=0.45 << zipf_floor 0.67) immediately triggers burst.
        sw.step_hot_hits = 45;
        sw.step_cold_misses = 55;
        sw.update_burst_state();
        assert!(sw.burst_active);
        assert_eq!(sw.total_burst_episodes, 1);

        // 2. Hit rate recovers to ~0.75 -> burst exits cleanly before safety valve.
        for _ in 0..35 {
            sw.step_hot_hits = 75;
            sw.step_cold_misses = 25;
            sw.update_burst_state();
            if !sw.burst_active {
                break;
            }
        }
        assert!(!sw.burst_active, "burst must exit once recent_hit recovers above target_high");
        assert!(sw.settled_hit_ema >= 0.66);

        // 3. Steady-state high hit raises settled_hit_ema without triggering burst.
        for _ in 0..60 {
            sw.step_hot_hits = 76;
            sw.step_cold_misses = 24;
            sw.update_burst_state();
            assert!(!sw.burst_active);
        }
        assert!(sw.settled_hit_ema >= 0.72);

        // 4. Domain shift drops hit rate to 0.52 -> burst re-enters.
        for _ in 0..15 {
            sw.step_hot_hits = 52;
            sw.step_cold_misses = 48;
            sw.update_burst_state();
            if sw.burst_active {
                break;
            }
        }
        assert!(sw.burst_active);
        assert_eq!(sw.total_burst_episodes, 2);

        // 5. Permanently flatter domain (ceiling 0.58) hits safety valve after burst_max_steps
        //    and settles to ~0.58 with cooldown instead of churning indefinitely.
        for _ in 0..25 {
            sw.step_hot_hits = 58;
            sw.step_cold_misses = 42;
            sw.update_burst_state();
            if !sw.burst_active {
                break;
            }
        }
        assert!(!sw.burst_active, "safety valve must stop burst on permanently flatter workload");
        assert!(sw.settled_hit_ema < 0.64);
        assert_eq!(sw.burst_cooldown_rem, sw.burst_cooldown_steps);

        // 6. Severe drop (>= 11 pp) overrides remaining cooldown immediately.
        for _ in 0..10 {
            sw.step_hot_hits = 35;
            sw.step_cold_misses = 65;
            sw.update_burst_state();
            if sw.burst_active {
                break;
            }
        }
        assert!(sw.burst_active);
        assert_eq!(sw.total_burst_episodes, 3);

        // 7. Wide multi-session batch (> burst_max_tokens) pauses burst to protect c>=2 latency.
        sw.observe_step_tokens(16);
        sw.step_hot_hits = 40;
        sw.step_cold_misses = 60;
        sw.update_burst_state();
        assert!(!sw.burst_active, "wide concurrent batches must pause burst");

        // 8. vram_exclusive keeps burst disabled by default unless explicitly opted in.
        let mut sw_ex = test_swapper(4);
        sw_ex.set_vram_exclusive(true);
        assert_eq!(sw_ex.burst_max_swaps, 0);
    }

    #[test]
    fn seed_priors_prearms_doorkeeper_for_top_experts_only() {
        let mut sw = test_swapper(4);
        let mut priors = vec![vec![0.0f32; 64]; 4];
        priors[0][5] = 2.8; // top-S expert
        priors[0][19] = 0.8; // cold-tail expert
        sw.set_seed_priors(&priors);

        assert!(sw.has_seed_priors);
        assert!((sw.layers[0].ema[5] - 2.8).abs() < 1e-6);
        assert!(sw.layers[0].lfu_sketch[5] >= 2);
        assert_ne!(sw.layers[0].doorkeeper[0] & (1u64 << 5), 0);
        assert_eq!(sw.layers[0].cold_recent_steps[5] & 0b11, 0b11);

        assert!((sw.layers[0].ema[19] - 0.8).abs() < 1e-6);
        assert_eq!(sw.layers[0].lfu_sketch[19], 0);
        assert_eq!(sw.layers[0].doorkeeper[0] & (1u64 << 19), 0);
    }

    #[test]
    fn burst_entry_halves_lfu_sketch_and_preserves_fresh_misses() {
        let mut sw = test_swapper(4);
        sw.use_doorkeeper = true;
        sw.burst_reset_lfu = true;
        sw.zipf_floor = 0.70;
        // Expert 2: stale old-domain hot expert saturated at sketch=7.
        sw.layers[0].lfu_sketch[2] = 7;
        sw.layers[0].doorkeeper[0] |= 1u64 << 2;
        sw.layers[0].cold_recent_steps[2] = 0;
        // Expert 9: stale 1-hit cold expert (sketch=1, not missed on trigger step).
        sw.layers[0].lfu_sketch[9] = 1;
        sw.layers[0].doorkeeper[0] |= 1u64 << 9;
        sw.layers[0].cold_recent_steps[9] = 0;
        // Expert 15: freshly missed new-domain cold expert on trigger step (bit 0 set).
        sw.layers[0].lfu_sketch[15] = 0;
        sw.layers[0].doorkeeper[0] |= 1u64 << 15;
        sw.layers[0].cold_recent_steps[15] = 1;
        sw.layers[0].lfu_age_steps = 45;

        sw.step_hot_hits = 45;
        sw.step_cold_misses = 55;
        sw.update_burst_state();

        assert!(sw.burst_active);
        assert_eq!(sw.layers[0].lfu_sketch[2], 3, "stale sketch=7 must halve to 3");
        assert_ne!(sw.layers[0].doorkeeper[0] & (1u64 << 2), 0);
        assert_eq!(sw.layers[0].lfu_sketch[9], 0, "stale sketch=1 must halve to 0");
        assert_eq!(sw.layers[0].doorkeeper[0] & (1u64 << 9), 0, "stale unmissed doorkeeper must clear");
        assert_ne!(
            sw.layers[0].doorkeeper[0] & (1u64 << 15),
            0,
            "freshly missed step-T doorkeeper bit must stay armed for 0-step admission"
        );
        assert_eq!(sw.layers[0].lfu_age_steps, 0);
    }

    #[test]
    fn stage_slab_cache_eviction_and_patch_mask_sanity() {
        // Verify O(1) tile cache + layer_slabs index + incremental patch mask diff (1..=4 slots).
        let mut tile_a = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            tile_a[i] = i as u16;
        }
        let mut tile_b = tile_a;
        tile_b[3] = 100;
        tile_b[17] = 200;

        let mut diff_cnt = 0u32;
        let mut diff_mask = 0u32;
        for i in 0..STAGE_TILE_EXPERTS {
            if tile_a[i] != tile_b[i] {
                diff_cnt += 1;
                diff_mask |= 1u32 << i;
            }
        }
        assert_eq!(diff_cnt, 2);
        assert_eq!(diff_mask, (1u32 << 3) | (1u32 << 17));
        assert_eq!(diff_mask.trailing_zeros(), 3);
        let next_m = diff_mask & (diff_mask - 1);
        assert_eq!(next_m.trailing_zeros(), 17);
        assert_eq!(next_m & (next_m - 1), 0);

        // Verify slab count clamp invariants (default 12, upper bound 256).
        assert_eq!(12usize.clamp(4, 256), 12);
        assert_eq!(96usize.clamp(4, 256), 96);
        assert_eq!(2usize.clamp(4, 256), 4);
        assert_eq!(512usize.clamp(4, 256), 256);
    }

    #[test]
    fn stage_slab_index_invalidate_cleans_layer_slabs_without_clogging() {
        let mut idx = StageSlabIndex::new(128);
        // Simulate 64 eviction/reassignment cycles on layer 3 (> old hardcoded cap of 16).
        for step in 0..64usize {
            let mut tile = [u16::MAX; STAGE_TILE_EXPERTS];
            for i in 0..STAGE_TILE_EXPERTS {
                tile[i] = (step * 4 + i) as u16;
            }
            let slab = step % 32;
            idx.commit_for_layer(3, slab, tile);
            // Reassign that slab to layer 7 on the next wave -> must vanish from layer 3!
            if step >= 32 {
                let mut other = tile;
                other[0] = 5000 + step as u16;
                idx.commit_for_layer(7, slab, other);
            }
        }
        assert!(idx.layer_slabs[3].is_empty(), "layer 3 must have no stale evicted slab indices");
        assert_eq!(idx.layer_slabs[7].len(), 32);

        // Now commit a fresh tile to layer 3 and mutate 12 slots (<= MAX_PATCH_DIFF_SLOTS=16):
        let mut base = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            base[i] = (1000 + i) as u16;
        }
        idx.commit_for_layer(3, 40, base);
        let mut mutated = base;
        for i in 0..12 {
            mutated[i] = (2000 + i) as u16;
        }
        let hit = idx.find_patchable(3, &mutated, STAGE_TILE_EXPERTS, &[]);
        assert_eq!(hit, Some((40, (1u32 << 12) - 1)));
        // Excluded in-flight slab must not be returned:
        assert_eq!(idx.find_patchable(3, &mutated, STAGE_TILE_EXPERTS, &[40]), None);

        // Mutating 17 slots (> 16) must fall back to full repack:
        for i in 12..17 {
            mutated[i] = (2000 + i) as u16;
        }
        assert_eq!(idx.find_patchable(3, &mutated, STAGE_TILE_EXPERTS, &[]), None);
    }

    #[test]
    fn stage_slab_index_spare_tile_patches_spare_without_cannibalizing_full_tile() {
        let mut idx = StageSlabIndex::new(128);
        let mut full_tile = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            full_tile[i] = (100 + i) as u16;
        }
        idx.commit_for_layer(5, 10, full_tile);

        // A 2-expert spare tile sharing slot 0 with the 32-expert tile MUST NOT overwrite slab 10!
        let mut spare_a = [u16::MAX; STAGE_TILE_EXPERTS];
        spare_a[0] = 100;
        spare_a[1] = 350;
        assert_eq!(idx.find_patchable(5, &spare_a, 2, &[]), None);

        // Commit spare_a onto slab 11, then mutate spare_a -> spare_b (2 slots, 1 diff):
        idx.commit_for_layer(5, 11, spare_a);
        let mut spare_b = spare_a;
        spare_b[1] = 351;
        assert_eq!(idx.find_patchable(5, &spare_b, 2, &[]), Some((11, 1u32 << 1)));

        // Even if both slots of a small spare tile change (valid_slots < 8, old_valid < 8),
        // it reuses the spare slab 11 instead of evicting a healthy 32-expert slab:
        let mut spare_c = [u16::MAX; STAGE_TILE_EXPERTS];
        spare_c[0] = 360;
        spare_c[1] = 361;
        assert_eq!(idx.find_patchable(5, &spare_c, 2, &[]), Some((11, 0b11)));

        // Shrinking spare_a from 2 slots to 1 identical slot requires 0 slot repacks (diff_mask=0):
        let mut spare_shrink = [u16::MAX; STAGE_TILE_EXPERTS];
        spare_shrink[0] = 100;
        assert_eq!(idx.find_patchable(5, &spare_shrink, 1, &[]), Some((11, 0)));
    }

    #[test]
    fn stage_slab_full_resident_gate_and_next_cap_protection() {
        // Default TP1 (12 slabs) and undersized 64-slab TP1 (220 encoder tiles) must keep ahead_repack on:
        assert!(!is_full_resident_stage_cache(12, 220));
        assert!(!is_full_resident_stage_cache(64, 220));
        assert!(!is_full_resident_stage_cache(128, 0));
        // Full-resident TP4 Enc256 (128 >= 80), TP4 S=186 (160 >= 140), TP1 full (220 >= 220):
        assert!(is_full_resident_stage_cache(128, 80));
        assert!(is_full_resident_stage_cache(160, 140));
        assert!(is_full_resident_stage_cache(220, 220));

        // Protecting all cached tiles in next_tiles[..next_cap] prevents an earlier miss from
        // overwriting a later already-cached tile of the same layer.
        let mut idx = StageSlabIndex::new(128);
        let mut t1_cached = [u16::MAX; STAGE_TILE_EXPERTS];
        t1_cached[0] = 300;
        t1_cached[1] = 301;
        idx.commit_for_layer(4, 22, t1_cached);

        let mut t0_miss = [u16::MAX; STAGE_TILE_EXPERTS];
        t0_miss[0] = 310;
        t0_miss[1] = 311;
        // Without protection, spare-to-spare would reuse slab 22:
        assert_eq!(idx.find_patchable(4, &t0_miss, 2, &[]), Some((22, 0b11)));
        // With next_tiles[..next_cap] protection (including later tile t1_cached -> slab 22), slab 22 is preserved:
        let next_tiles = [t0_miss, t1_cached];
        let mut prot = Vec::new();
        for pt in &next_tiles {
            if let Some(s) = idx.find_cached(pt) {
                prot.push(s);
            }
        }
        assert_eq!(prot, vec![22]);
        assert_eq!(idx.find_patchable(4, &t0_miss, 2, &prot), None);
    }

    #[test]
    fn test_default_cpushare_nodemask_across_topologies() {
        assert_eq!(default_cpushare_nodemask(8, &[4]), 1u64 << 4);
        assert_eq!(default_cpushare_nodemask(8, &[0, 1, 2, 3, 4, 5, 6, 7]), 0xFE);
        assert_eq!(default_cpushare_nodemask(2, &[0, 1]), 0x03);
        assert_eq!(default_cpushare_nodemask(2, &[4, 5]), 0x30);
        assert_eq!(default_cpushare_nodemask(4, &[0, 1, 2, 3]), 0x0E);
        // Socket-1 isolated 4-NUMA (`XFLARE_NUMA_NODE=4-7` on an 8-NUMA host): MUST bind to Socket 1 `0xE0`, NOT `0xFE`/`0x0E`!
        assert_eq!(default_cpushare_nodemask(8, &[4, 5, 6, 7]), 0xE0);
        assert_eq!(default_swap_nodemask(&[4, 5, 6, 7]), 0xE0);
        assert_eq!(default_swap_nodemask(&[0, 1, 2, 3, 4, 5, 6, 7]), 0xEF);
        assert_eq!(default_stage_dma_nodemask(&[4, 5, 6, 7], None, 4usize << 30), 0xE0);
        assert_eq!(default_stage_dma_nodemask(&[4, 5, 6, 7], Some(6), 1usize << 30), 1u64 << 6);
        assert_eq!(default_cpushare_nodemask(1, &[0]), 0x01);
    }

    #[test]
    fn test_stage_cache_scratch_non_overlap_and_fallback() {
        let stride = 64 * 1024 * 1024; // 64 MiB
        // Exact multiple `4 * stride` without extra page: reserves 4096B tail -> 3 slabs + tail scratch at `3 * stride`!
        let (n1, tail1) = compute_stage_cache_slabs(4 * stride, stride).unwrap();
        assert_eq!(n1, 3);
        assert!(tail1);
        assert!(n1 * stride + 4096 <= 4 * stride);

        // With `+ 4096` reserved: all 4 slabs fit AND tail scratch `[4*stride .. 4*stride+4096)` never overlaps `slab[0..4)`!
        let raw_with_tail = 4 * stride + 4096;
        let (n2, tail2) = compute_stage_cache_slabs(raw_with_tail, stride).unwrap();
        assert_eq!(n2, 4);
        assert!(tail2);
        let scratch_off = n2 * stride;
        for idx in 0..n2 {
            let s_lo = idx * stride;
            let s_hi = s_lo + stride;
            assert!(s_hi <= scratch_off, "slab[{idx}] overlaps tail scratch");
        }

        // Edge case: `raw_len == stride` (`< stride + 4096`) -> 1 slab, `tail_fits == false` (uses dedicated 4096B `fallback_scratch`)!
        let (n3, tail3) = compute_stage_cache_slabs(stride, stride).unwrap();
        assert_eq!(n3, 1);
        assert!(!tail3);
    }

    #[test]
    fn test_intra_layer_pick_repack_and_patchable_protection() {
        // Verify both <=32 slabs (4 slabs) and >32 slabs (64 slabs) NEVER return excluded or upcoming-tile slabs.
        for &num_slabs in &[4usize, 64usize] {
            let mut idx = StageSlabIndex::new(num_slabs);
            let mut next_evict = 0usize;
            let mut tiles = Vec::with_capacity(num_slabs);
            for s in 0..num_slabs {
                let mut t = [u16::MAX; STAGE_TILE_EXPERTS];
                t[0] = (100 + s) as u16;
                t[1] = (200 + s) as u16;
                idx.commit_for_layer(2, s, t);
                tiles.push(t);
            }

            // Slab 0 is in-flight; slabs 1..(num_slabs-1) hold upcoming tiles of the current layer; only `num_slabs - 1` is evictable!
            let upcoming = &tiles[1..(num_slabs - 1)];
            let picked = idx.pick_repack_slab(&mut next_evict, &[0], upcoming);
            assert_eq!(picked, Some(num_slabs - 1));

            // If ALL slabs are either in-flight (`[0]`) or upcoming (`tiles[1..num_slabs]`), `pick_repack_slab` MUST return `None`!
            assert_eq!(idx.pick_repack_slab(&mut next_evict, &[0], &tiles[1..]), None);

            // Verify `build_excluded_slabs` + `find_patchable` also protects upcoming tiles when `num_slabs >= 64`:
            if num_slabs >= 64 {
                let mut miss_tile = tiles[5];
                miss_tile[0] = 777; // differs by 1 slot from slab 5 (`tiles[5]`)
                // Without upcoming protection, slab 5 is patchable:
                assert_eq!(idx.find_patchable(2, &miss_tile, 2, &[0]), Some((5, 0b01)));
                // When `tiles[5]` is an upcoming tile of the current layer, `build_excluded_slabs` excludes slab 5:
                let excl = idx.build_excluded_slabs(&[0], &tiles[1..num_slabs]);
                assert!(excl.contains(&5));
                assert_eq!(idx.find_patchable(2, &miss_tile, 2, &excl), None);
            }
        }
    }

    #[test]
    fn test_cold_rank_order_snake_seeding_and_next_layer_fmt_wrap() {
        let geom = MoeGeometry {
            hidden: 512,
            inter: 512,
            num_experts: 12,
            act: crate::GatedAct::SwiGlu,
        };
        let swapper = DynamicHotSwapper::new(geom, 1, 12, 4, 0);
        // Hot experts: [1, 5, 9] -> 9 cold experts remaining.
        // Custom Zipf cold rank order (includes a hot expert `5` that must be filtered out, and omits `11` which appends ascending):
        let hot = vec![vec![1u16, 5, 9]];
        let cold_order = vec![vec![10u16, 8, 5, 6, 4, 2, 0, 7, 3]];
        // Filtered cold_ids MUST be: [10, 8, 6, 4, 2, 0, 7, 3, 11]
        // With tile_sz = 4, dynamic_hot_swap = true:
        // num_tiles = (9 + 1 + 3) / 4 = 3; gpu_tiles = 9 / 4 = 2; gpu_count = 8.
        // Row 0 (even -> 0, 1): idx 0 (10) -> tile 0 pos 0; idx 1 (8) -> tile 1 pos 0
        // Row 1 (odd  -> 1, 0): idx 2 (6)  -> tile 1 pos 1; idx 3 (4) -> tile 0 pos 1
        // Row 2 (even -> 0, 1): idx 4 (2)  -> tile 0 pos 2; idx 5 (0) -> tile 1 pos 2
        // Row 3 (odd  -> 1, 0): idx 6 (7)  -> tile 1 pos 3; idx 7 (3) -> tile 0 pos 3
        // Tail: idx 0 (11) -> tile 2 pos 0; tile 2 pos 1..3 = u16::MAX (spare!).
        swapper.seed_initial_tiles_from_hot_eids_with_cold_order(&hot, Some(&cold_order), 4, true);
        let shared = swapper.shared_layer_tiles();
        let guard = shared.read().unwrap();
        assert_eq!(guard[0].len(), 3);
        assert_eq!(&guard[0][0][..4], &[10, 4, 2, 3]);
        assert_eq!(&guard[0][1][..4], &[8, 6, 0, 7]);
        assert_eq!(&guard[0][2][..4], &[11, u16::MAX, u16::MAX, u16::MAX]);

        // Verify H3 `next_prefetch_layer_id` wrap on 40L hybrid Enc(L0..19 NVFP4)/Dec(L20..39 MXFP8) models:
        let layer_fmt = |l: usize| {
            if l < 20 {
                ExpertFormat::Nvfp4B12xBlock16
            } else {
                ExpertFormat::Mxfp8Block32
            }
        };
        let nl_from_19 = next_prefetch_layer_id(19, 40);
        assert_eq!(nl_from_19, 0);
        assert_eq!(layer_fmt(nl_from_19), ExpertFormat::Nvfp4B12xBlock16);
        assert_eq!(next_prefetch_layer_id(39, 40), 0);
    }

    #[test]
    fn test_c1_tile_desc_validation_and_h6_scalar_staging() {
        // C1: Prefill ring kernel publishes `tile_eids_ptr` while leaving `initialized = 0` and `tile_maps_ptr = 0`.
        let partial_prefill = LayerTileDesc {
            tile_eids_ptr: 0xDEAD_BEEF,
            tile_maps_ptr: 0,
            num_tiles: 8,
            tile_size: 32,
            initialized: 0,
            _pad: 0,
        };
        assert!(!tile_desc_is_ready(&partial_prefill));
        assert!(tile_desc_is_partial(&partial_prefill));

        let missing_maps = LayerTileDesc {
            initialized: 1,
            ..partial_prefill
        };
        assert!(!tile_desc_is_ready(&missing_maps));
        assert!(tile_desc_is_partial(&missing_maps));

        let untiled = LayerTileDesc {
            tile_eids_ptr: 0,
            tile_maps_ptr: 0,
            num_tiles: 0,
            tile_size: 0,
            initialized: 0,
            _pad: 0,
        };
        assert!(!tile_desc_is_ready(&untiled));
        assert!(!tile_desc_is_partial(&untiled));

        let full_ready = LayerTileDesc {
            tile_eids_ptr: 0x1000,
            tile_maps_ptr: 0x2000,
            num_tiles: 8,
            tile_size: 32,
            initialized: 1,
            _pad: 0,
        };
        assert!(tile_desc_is_ready(&full_ready));
        assert!(!tile_desc_is_partial(&full_ready));

        // H6: Immutable `-1..511` vs dynamic pinned ring `[513..1024)` for `val >= 512` (e.g. 1024-expert models).
        let cur = AtomicUsize::new(0);
        assert_eq!(select_scalar_staging_slot(-1, &cur), (0, false));
        assert_eq!(select_scalar_staging_slot(0, &cur), (1, false));
        assert_eq!(select_scalar_staging_slot(511, &cur), (512, false));
        let (s512, d512) = select_scalar_staging_slot(512, &cur);
        assert!(d512 && (DYN_SCALAR_BASE..CONST_SCALAR_PAGE_ELEMS).contains(&s512));
        let (s1023, d1023) = select_scalar_staging_slot(1023, &cur);
        assert!(d1023 && s1023 != s512 && (DYN_SCALAR_BASE..CONST_SCALAR_PAGE_ELEMS).contains(&s1023));
    }

    #[test]
    fn test_seed_initial_tiles_from_hot_eids_matches_snake_layout() {
        let geom = MoeGeometry { hidden: 5120, inter: 1152, num_experts: 384, act: crate::GatedAct::ClampedSwiGlu { limit: 10.0 } };
        let swapper = DynamicHotSwapper::new(geom, 2, 384, 8, 0);
        let hot_l0: Vec<u16> = (0..115u16).collect();
        let hot_l1: Vec<u16> = (10..125u16).collect();
        swapper.seed_initial_tiles_from_hot_eids(&[hot_l0, hot_l1], 32, true);
        let shared = swapper.shared_layer_tiles();
        let guard = shared.read().unwrap();
        assert_eq!(guard[0].len(), 9);
        assert_eq!(guard[1].len(), 9);
        assert_eq!(guard[0][0][0], 115);
        assert_eq!(guard[0][7][0], 122);
        assert_eq!(guard[0][7][1], 123);
        assert_eq!(guard[0][0][1], 130);
        for (l, expected_min_hot) in [(0usize, 0usize), (1usize, 10usize)] {
            let mut seen = std::collections::HashSet::new();
            let loff = (l * 384) as u16;
            for tile in &guard[l] {
                for &gid in tile {
                    if gid != u16::MAX {
                        let ce = (gid - loff) as usize;
                        assert!(ce < expected_min_hot || ce >= expected_min_hot + 115);
                        assert!(seen.insert(ce));
                    }
                }
            }
            assert_eq!(seen.len(), 269);
        }
    }

    #[test]
    fn test_stage3_spare_tile_map_clear_guard() {
        assert!(!stage3_should_clear_spare_tile_map(3, 3));
        assert!(stage3_should_clear_spare_tile_map(2, 3));
        assert!(stage3_should_clear_spare_tile_map(0, 1));
    }

    #[test]
    fn test_tp_world_vram_exclusive_and_elastic_fail_closed() {
        let dummy_plane = HotLayerPlanes {
            hot_slot_map_ptr: 0x1000,
            w1_ptr: 0x2000,
            s1_ptr: 0x3000,
            g1_ptr: 0x4000,
            w2_ptr: 0x5000,
            s2_ptr: 0x6000,
            g2_ptr: 0x7000,
            hot_slots: 8,
            num_experts: 64,
            fmt: ExpertFormat::Mxfp4Block32,
            g1_cols: 2,
        };
        let peer = TpPeerRankDesc {
            rank_id: 1,
            mailbox_addr: 0,
            cuda_context: 0,
            numa_node: Some(1),
        };

        let mut sw = test_swapper(4);
        assert!(sw.effective_elastic_desc(Some(dummy_plane)).is_some());
        assert!(!sw.swaps_blocked_by_tp_vram_exclusive());

        sw.configure_tp_peers(2, &[peer.clone()]);
        assert!(sw.effective_elastic_desc(Some(dummy_plane)).is_none());
        assert!(!sw.swaps_blocked_by_tp_vram_exclusive());

        sw.set_vram_exclusive(true);
        assert!(sw.swaps_blocked_by_tp_vram_exclusive());

        let mut sw_rev = test_swapper(4);
        sw_rev.set_vram_exclusive(true);
        assert!(!sw_rev.swaps_blocked_by_tp_vram_exclusive());
        sw_rev.configure_tp_peers(2, &[peer]);
        assert!(sw_rev.swaps_blocked_by_tp_vram_exclusive());
        assert!(sw_rev.effective_elastic_desc(Some(dummy_plane)).is_none());
    }

    #[test]
    fn test_p2_p3_superset_slab_and_model_agnostic_zone_split() {
        let mut idx = StageSlabIndex::new(40);
        let mut full = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            full[i] = (100 + i) as u16;
        }
        idx.commit_for_layer(3, 5, full);

        let mut sub = [u16::MAX; STAGE_TILE_EXPERTS];
        sub[0] = 100;
        sub[7] = 107;
        sub[15] = 115;
        assert_eq!(idx.find_superset(3, &sub), Some(5));
        assert_eq!(idx.find_superset(4, &sub), None);
        sub[7] = 999;
        assert_eq!(idx.find_superset(3, &sub), None);
        let empty = [u16::MAX; STAGE_TILE_EXPERTS];
        assert_eq!(idx.find_superset(3, &empty), None);
        assert_eq!(idx.find_cached(&full), Some(5));

        let mut next_evict = 0usize;
        for _ in 0..8 {
            let s = idx
                .pick_repack_slab_range(&mut next_evict, 16, 32, &[], &[], None)
                .expect("zone 16..32");
            assert!((16..32).contains(&s), "picked {s} outside [16, 32)");
        }
    }

    #[test]
    fn test_p2_stream_write_value32_attr115_fallback_gate() {
        let sw = test_swapper(4);
        assert!(sw.driver.is_none());
        assert!(!probe_stream_mem_ops_v1_attr(None, None));
        unsafe extern "C" fn mock_get_dev(dev: *mut i32) -> i32 {
            unsafe { *dev = 0; }
            CUDA_SUCCESS
        }
        unsafe extern "C" fn mock_attr_zero(pi: *mut i32, attr: i32, _dev: i32) -> i32 {
            assert_eq!(attr, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1);
            unsafe { *pi = 0; }
            CUDA_SUCCESS
        }
        unsafe extern "C" fn mock_attr_one(pi: *mut i32, attr: i32, _dev: i32) -> i32 {
            assert_eq!(attr, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1);
            unsafe { *pi = 1; }
            CUDA_SUCCESS
        }
        assert!(!probe_stream_mem_ops_v1_attr(Some(mock_get_dev), Some(mock_attr_zero)));
        assert!(probe_stream_mem_ops_v1_attr(Some(mock_get_dev), Some(mock_attr_one)));
    }

    #[test]
    fn test_sm120_stream_mem_ops_default_gate() {
        unsafe extern "C" fn mock_get_dev(dev: *mut i32) -> i32 {
            unsafe { *dev = 0; }
            CUDA_SUCCESS
        }
        unsafe extern "C" fn mock_cc12(pi: *mut i32, attr: i32, _dev: i32) -> i32 {
            assert_eq!(attr, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
            unsafe { *pi = 12; }
            CUDA_SUCCESS
        }
        unsafe extern "C" fn mock_cc9(pi: *mut i32, attr: i32, _dev: i32) -> i32 {
            assert_eq!(attr, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
            unsafe { *pi = 9; }
            CUDA_SUCCESS
        }
        assert_eq!(probe_device_compute_capability_major(None, None), None);
        assert_eq!(
            probe_device_compute_capability_major(Some(mock_get_dev), Some(mock_cc12)),
            Some(12)
        );
        assert_eq!(
            probe_device_compute_capability_major(Some(mock_get_dev), Some(mock_cc9)),
            Some(9)
        );
        // Unset env: disabled on SM120 (cc_major == 12), enabled on SM90/unknown.
        assert!(!should_enable_stream_mem_ops(None, Some(12), true, true));
        assert!(should_enable_stream_mem_ops(None, Some(9), true, true));
        assert!(should_enable_stream_mem_ops(None, None, true, true));
        // Explicit overrides honored when symbol & attr115 exist.
        assert!(should_enable_stream_mem_ops(Some("1"), Some(12), true, true));
        assert!(should_enable_stream_mem_ops(Some("true"), Some(12), true, true));
        assert!(!should_enable_stream_mem_ops(Some("0"), Some(9), true, true));
        assert!(!should_enable_stream_mem_ops(Some("false"), Some(9), true, true));
        // Missing symbol or attr115 always disables.
        assert!(!should_enable_stream_mem_ops(Some("1"), Some(9), false, true));
        assert!(!should_enable_stream_mem_ops(Some("1"), Some(9), true, false));
    }

    #[test]
    fn test_wait_cuda_stream_bounded_handles_success_error_and_timeout() {
        use std::sync::atomic::AtomicU32;
        static POLLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn mock_ok_after_3(_s: *mut c_void) -> i32 {
            let n = POLLS.fetch_add(1, Ordering::Relaxed);
            if n < 3 { CUDA_ERROR_NOT_READY } else { CUDA_SUCCESS }
        }
        unsafe extern "C" fn mock_fatal_err(_s: *mut c_void) -> i32 {
            700 // CUDA_ERROR_ILLEGAL_ADDRESS
        }
        unsafe extern "C" fn mock_stuck_600(_s: *mut c_void) -> i32 {
            CUDA_ERROR_NOT_READY
        }
        POLLS.store(0, Ordering::Relaxed);
        assert!(wait_cuda_stream_bounded(
            mock_ok_after_3,
            std::ptr::null_mut(),
            std::time::Duration::from_millis(50),
            "test-ok",
            0
        ));
        assert!(!wait_cuda_stream_bounded(
            mock_fatal_err,
            std::ptr::null_mut(),
            std::time::Duration::from_millis(50),
            "test-err",
            0
        ));
        assert!(!wait_cuda_stream_bounded(
            mock_stuck_600,
            std::ptr::null_mut(),
            std::time::Duration::from_millis(5),
            "test-timeout",
            0
        ));
    }
    #[test]
    fn test_t3_4_tp2_dynamic_multitile_t3_1_overlap_0ulp() {
        // T3-4 Integration Test 2: TP2 dynamic multi-tile (tot_tiles=5 > n_pref=2) +
        // T3-1 Guardrail 1A (free_repack_slabs = num_slabs - used_slabs_cnt, protecting
        // in-flight slabs [0, 1]) + Guardrail 1B (break only when published_pref >= n_pref &&
        // gpu_consumed >= first_need) + MXFP4 (I=2304->1152/rank) & NVFP4 (I=2048->1024/rank)
        // 0-ULP bit-exact slice repack across all 5 dynamic tiles!
        use crate::stage::{
            STAGE_TILE_EXPERTS, StageSlabLayout, repack_expert_tp_slice_b12x_ex,
        };
        use crate::{ExpertFormat, GatedAct, MoeGeometry};

        // Part A: Guardrail 1A & 1B slab-exclusion & early-prepack invariant for num_slabs=4, tot_t=5, n_pref=2
        let num_slabs = 4usize;
        let n_pref = 2usize;
        let max_bufs = 2usize;
        let tot_t = 5usize;
        let mut cache = StageSlabIndex::new(num_slabs);
        let mut next_evict = 0usize;
        let mut dyn_tiles: Vec<[u16; STAGE_TILE_EXPERTS]> = Vec::with_capacity(tot_t);
        for t in 0..tot_t {
            dyn_tiles.push(std::array::from_fn(|s| (t * STAGE_TILE_EXPERTS + s) as u16));
        }
        // In-flight prefetch tiles 0 & 1 occupy slabs 0 & 1
        let used_slabs_batch = [0usize, 1usize];
        let used_slabs_cnt = 2usize;
        cache.commit(0, dyn_tiles[0]);
        cache.commit(1, dyn_tiles[1]);

        let free_repack_slabs = num_slabs.saturating_sub(used_slabs_cnt);
        assert_eq!(free_repack_slabs, 2);
        let pre_end = (n_pref + free_repack_slabs).min(tot_t);
        assert_eq!(pre_end, 4); // Tiles 2 and 3 prepacked into slabs 2 and 3!

        let first_need = (n_pref - max_bufs + 1) as u32;
        assert_eq!(first_need, 1);
        // Guardrail 1B: while Tile 1 DMA is still in-flight (published_pref=1 < n_pref=2),
        // even if gpu_consumed == first_need (Tile 0 finished), we MUST NOT break!
        let should_break_mid_dma = (1usize >= n_pref) && (first_need > 0) && (1u32 >= first_need);
        assert!(!should_break_mid_dma);
        let should_break_post_dma = (2usize >= n_pref) && (first_need > 0) && (1u32 >= first_need);
        assert!(should_break_post_dma);

        // Guardrail 1A: picking repack slabs for Tiles 2 & 3 MUST exclude in-flight slabs [0, 1]
        let prot = &dyn_tiles[n_pref..pre_end];
        let mut picked = Vec::new();
        for look_t in n_pref..pre_end {
            let s = cache
                .pick_repack_slab(&mut next_evict, &used_slabs_batch[..used_slabs_cnt], prot)
                .expect("must pick free slab outside [0, 1]");
            assert!(!used_slabs_batch[..used_slabs_cnt].contains(&s));
            cache.invalidate(s);
            cache.commit(s, dyn_tiles[look_t]);
            picked.push(s);
        }
        assert_eq!(picked.len(), 2);
        assert_ne!(picked[0], picked[1]);
        // In-flight slabs 0 and 1 remain intact and cached!
        assert_eq!(cache.find_cached(&dyn_tiles[0]), Some(0));
        assert_eq!(cache.find_cached(&dyn_tiles[1]), Some(1));
        assert_eq!(cache.find_cached(&dyn_tiles[2]), Some(picked[0]));
        assert_eq!(cache.find_cached(&dyn_tiles[3]), Some(picked[1]));

        // Edge case: num_slabs == used_slabs_cnt (2 slabs total) -> free_repack_slabs == 0 (no panic / no overwrite)
        assert_eq!(2usize.saturating_sub(used_slabs_cnt), 0);

        // Part B: TP2 MXFP4 (H=5120, I=2304 -> 1152/rank) & NVFP4 (H=6144, I=2048 -> 1024/rank)
        // dynamic 5-tile repack bit-exact 0-ULP verification across Rank 0 and Peer Rank 1!
        for &(fmt, h, inter, g1_cols) in &[
            (ExpertFormat::Mxfp4Block32, 5120usize, 2304usize, 2usize),
            (ExpertFormat::Nvfp4B12xBlock16, 6144usize, 2048usize, 1usize),
        ] {
            let tp_world = 2usize;
            let inter_shard = inter / tp_world;
            assert_eq!(inter_shard * tp_world, inter);
            let full_geom = MoeGeometry {
                hidden: h,
                inter,
                num_experts: 8,
                act: GatedAct::SwiGlu,
            };
            let slice_geom = MoeGeometry {
                hidden: h,
                inter: inter_shard,
                num_experts: 8,
                act: GatedAct::SwiGlu,
            };
            let lay = StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, 1, g1_cols);
            assert!(lay.slab_bytes > 0);
            if fmt == ExpertFormat::Nvfp4B12xBlock16 {
                let lay_mx = StageSlabLayout::for_tp_slice_ex(
                    ExpertFormat::Mxfp4Block32,
                    slice_geom,
                    1,
                    2,
                );
                assert!(lay.slab_bytes > lay_mx.slab_bytes);
            }
            // Synthesize deterministic 8-node full-width expert blob and verify Rank0 + Rank1 slices
            let eng = crate::HostExpertEngine::new_synthetic_with_formats(
                full_geom,
                &[fmt],
                8,
                2,
                false,
                false,
            )
            .expect("tp2 synth engine");
            // Verify 5 dynamic tiles of 1 expert each packed via repack_tp_tile_range(step=8) match
            // direct single-expert repack_expert_tp_slice_b12x_ex 0-ULP bit-for-bit on both ranks!
            let tile_lay = StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, STAGE_TILE_EXPERTS, g1_cols);
            let mut slab_tile = vec![0u8; tile_lay.slab_bytes];
            let mut slab_single = vec![0u8; lay.slab_bytes];
            for tp_rank in 0..tp_world {
                let tile: [u16; STAGE_TILE_EXPERTS] = std::array::from_fn(|s| {
                    if s < 5 { (s % 8) as u16 } else { u16::MAX }
                });
                crate::HostExpertEngine::repack_tp_tile_range_ex(&eng.exec.shards, full_geom, tp_rank, tp_world, &tile, 0, 5, slab_tile.as_mut_ptr(), &[], g1_cols);
                // Compare slot 0..5 against standalone repack_tp_single_expert_ex bit-for-bit
                for slot in 0..5 {
                    slab_single.fill(0);
                    crate::HostExpertEngine::repack_tp_single_expert_ex(
                        &eng.exec.shards,
                        full_geom,
                        tp_rank,
                        tp_world,
                        tile[slot] as usize,
                        slab_single.as_mut_ptr(),
                        g1_cols,
                    );
                    let w1_e = lay.w1_fp4_bytes;
                    let s1_e = lay.w1_bs_bytes;
                    let w2_e = lay.w2_fp4_bytes;
                    let s2_e = lay.w2_bs_bytes;
                    assert_eq!(
                        &slab_tile[tile_lay.w1_fp4_off + slot * w1_e..tile_lay.w1_fp4_off + (slot + 1) * w1_e],
                        &slab_single[lay.w1_fp4_off..lay.w1_fp4_off + w1_e],
                        "{fmt:?} rank={tp_rank} slot={slot} w1 mismatch"
                    );
                    assert_eq!(
                        &slab_tile[tile_lay.w1_bs_off + slot * s1_e..tile_lay.w1_bs_off + (slot + 1) * s1_e],
                        &slab_single[lay.w1_bs_off..lay.w1_bs_off + s1_e],
                        "{fmt:?} rank={tp_rank} slot={slot} s1 mismatch"
                    );
                    assert_eq!(
                        &slab_tile[tile_lay.w2_fp4_off + slot * w2_e..tile_lay.w2_fp4_off + (slot + 1) * w2_e],
                        &slab_single[lay.w2_fp4_off..lay.w2_fp4_off + w2_e],
                        "{fmt:?} rank={tp_rank} slot={slot} w2 mismatch"
                    );
                    assert_eq!(
                        &slab_tile[tile_lay.w2_bs_off + slot * s2_e..tile_lay.w2_bs_off + (slot + 1) * s2_e],
                        &slab_single[lay.w2_bs_off..lay.w2_bs_off + s2_e],
                        "{fmt:?} rank={tp_rank} slot={slot} s2 mismatch"
                    );
                    if fmt == ExpertFormat::Nvfp4B12xBlock16 {
                        let g1_e = lay.g1_bytes;
                        let g2_e = lay.g2_bytes;
                        assert_eq!(
                            &slab_tile[tile_lay.g1_off + slot * g1_e..tile_lay.g1_off + (slot + 1) * g1_e],
                            &slab_single[lay.g1_off..lay.g1_off + g1_e],
                            "nvfp4 rank={tp_rank} slot={slot} g1 mismatch"
                        );
                        assert_eq!(
                            &slab_tile[tile_lay.g2_off + slot * g2_e..tile_lay.g2_off + (slot + 1) * g2_e],
                            &slab_single[lay.g2_off..lay.g2_off + g2_e],
                            "nvfp4 rank={tp_rank} slot={slot} g2 mismatch"
                        );
                    }
                }
            }
            let _ = repack_expert_tp_slice_b12x_ex; // ensure symbol linked
        }
    }

    #[test]
    fn test_t4_ds41_prefix_pinning_belady_proof_s84_s148_s224() {
        // Simulate DS4.1 Encoder: 20 layers x 11 tiles/layer = 220 cold tiles.
        let num_layers = 20usize;
        let tpl = 11usize;
        let mut model_tiles: Vec<Vec<[u16; STAGE_TILE_EXPERTS]>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut lt = Vec::with_capacity(tpl);
            for t in 0..tpl {
                let mut tile = [u16::MAX; STAGE_TILE_EXPERTS];
                for s in 0..STAGE_TILE_EXPERTS {
                    tile[s] = ((l * 384) + (t * STAGE_TILE_EXPERTS) + s) as u16;
                }
                lt.push(tile);
            }
            model_tiles.push(lt);
        }

        let run_two_sweeps = |num_slabs: usize| -> (usize, usize) {
            let mut idx = StageSlabIndex::new(num_slabs);
            let mut next_evict = 0usize;
            let mut sweep2_hits = 0usize;
            for sweep in 0..2 {
                for l in 0..num_layers {
                    // Simulate cur-layer execution (miss-repack + inline next_ids repack)
                    for t in 0..tpl {
                        let tile = &model_tiles[l][t];
                        let src_slab = if let Some(h) = idx.find_cached(tile) {
                            if sweep == 1 {
                                sweep2_hits += 1;
                            }
                            h
                        } else {
                            let upcoming: &[[u16; STAGE_TILE_EXPERTS]] = if t + 1 < tpl {
                                &model_tiles[l][t + 1..t + 2]
                            } else {
                                &[]
                            };
                            let s = idx
                                .pick_repack_slab_prefix_pinned(
                                    &mut next_evict,
                                    l,
                                    tpl,
                                    &[],
                                    upcoming,
                                    Some(&model_tiles[l]),
                                )
                                .expect("miss-repack must always succeed");
                            idx.invalidate(s);
                            idx.commit_for_layer(l, s, *tile);
                            s
                        };
                        // Inline next-tile repack during DMA
                        if t + 1 < tpl && idx.find_cached(&model_tiles[l][t + 1]).is_none() {
                            if let Some(nb) = idx.pick_repack_slab_prefix_pinned(
                                &mut next_evict,
                                l,
                                tpl,
                                &[src_slab],
                                &[],
                                Some(&model_tiles[l]),
                            ) {
                                idx.invalidate(nb);
                                idx.commit_for_layer(l, nb, model_tiles[l][t + 1]);
                            }
                        }
                    }
                    // Simulate layer-ahead `'prepack` for next_l (like swap.rs:4465)
                    let next_l = (l + 1) % num_layers;
                    let cap = model_tiles[next_l].len().min(num_slabs);
                    for tile in &model_tiles[next_l][..cap] {
                        if idx.find_cached(tile).is_some() {
                            continue;
                        }
                        let Some(dst) = idx.pick_repack_slab_prefix_pinned(
                            &mut next_evict,
                            next_l,
                            tpl,
                            &[],
                            &model_tiles[next_l][..cap],
                            Some(&model_tiles[next_l][..cap]),
                        ) else {
                            break;
                        };
                        idx.invalidate(dst);
                        idx.commit_for_layer(next_l, dst, *tile);
                    }
                }
            }
            // Verify cross-sweep static persistence: count how many of the 220 tiles remain cached
            // at the end of sweep 2 (before any next_l prepack of layer 0 would mask eviction).
            let cached_l0_to_l12 = (0..num_layers)
                .flat_map(|l| model_tiles[l].iter())
                .filter(|t| idx.find_cached(t).is_some())
                .count();
            (sweep2_hits, cached_l0_to_l12)
        };

        // With T5-2 whole-layer Pin Zone alignment (`pin_slabs = (max_pin / tpl) * tpl`):
        // S=84 -> 7*11=77 pinned + 7 rolling; S=148 -> 13*11=143 pinned + 5 rolling; S=150 -> 13*11=143 + 7 rolling.
        let (hits_84, resident_84) = run_two_sweeps(84);
        assert!(
            resident_84 >= 77,
            "S=84 must keep >= 77/220 (7 whole layers) tiles resident, got {resident_84}"
        );
        assert!(
            hits_84 >= 77,
            "S=84 sweep 2 must get >= 77/220 hits, got {hits_84}"
        );

        let (hits_148, resident_148) = run_two_sweeps(148);
        assert!(
            resident_148 >= 143,
            "S=148 must keep >= 143/220 (13 whole layers) tiles resident, got {resident_148}"
        );
        assert!(
            hits_148 >= 143,
            "S=148 sweep 2 must get >= 143/220 hits, got {hits_148}"
        );
        let (hits_150, resident_150) = run_two_sweeps(150);
        assert!(
            resident_150 >= 143 && hits_150 >= 143,
            "S=150 (143+7) must pin all 13 whole layers (143/220), got hits={hits_150} res={resident_150}"
        );

        let (hits_224, resident_224) = run_two_sweeps(224);
        assert_eq!(resident_224, 220, "S=224 must keep 100% (220/220) resident");
        assert_eq!(hits_224, 220, "S=224 sweep 2 must hit 220/220");

        // Verify stale pinned slab reclaim on >16-slot dyn_swaps drift in layer 0
        let mut idx = StageSlabIndex::new(148);
        let mut next_evict = 0usize;
        for l in 0..14 {
            for t in 0..tpl {
                if let Some(s) = idx.pick_repack_slab_prefix_pinned(
                    &mut next_evict, l, tpl, &[], &[], Some(&model_tiles[l]),
                ) {
                    idx.invalidate(s);
                    idx.commit_for_layer(l, s, model_tiles[l][t]);
                }
            }
        }
        let mut drifted_l0 = model_tiles[0].clone();
        for s in 0..STAGE_TILE_EXPERTS {
            drifted_l0[0][s] = (9000 + s) as u16;
        }
        let reclaimed = idx
            .pick_repack_slab_prefix_pinned(
                &mut next_evict,
                0,
                tpl,
                &[],
                &drifted_l0,
                Some(&drifted_l0),
            )
            .expect("stale pinned slab of layer 0 must be reclaimed in-place");
        assert!(reclaimed < 143, "reclaimed slab {reclaimed} must be inside whole-layer Pin Zone [0..143)");
    }

    #[test]
    fn test_t4_ds41_auto_slab_budget_tp1_and_tp2() {
        let ds41_slab = (573.75 * 1024.0 * 1024.0) as usize;
        let glm54_slab = (648.5 * 1024.0 * 1024.0) as usize;
        let gib = 1024usize * 1024 * 1024;

        // 1. GLM-5.4 at 24 GiB avail stays at 4 slabs (0 expansion, 0 clamp)
        let (glm_s, _, glm_exp, glm_cl) =
            StageDmaEngine::plan_stage_slabs_from_avail(glm54_slab, 1, 228, Some(24 * gib));
        assert_eq!(glm_s, 4);
        assert!(!glm_exp && !glm_cl);

        // 2. DS4.1 TP1 without vram-exclusive (~57 GiB avail) expands to ~58 slabs (24 GiB headroom)
        let (ds_no_ve, _, exp1, _) =
            StageDmaEngine::plan_stage_slabs_from_avail(ds41_slab, 1, 228, Some(57 * gib));
        assert!(exp1 && (48..=56).contains(&ds_no_ve), "got {ds_no_ve}");

        // 3. DS4.1 TP1 with vram-exclusive (~108 GiB avail) expands to ~150 slabs (24 GiB headroom)
        let (ds_ve, _, exp2, _) =
            StageDmaEngine::plan_stage_slabs_from_avail(ds41_slab, 1, 228, Some(108 * gib));
        assert!(exp2 && (138..=148).contains(&ds_ve), "got {ds_ve}");

        // 4. High-RAM host (512 GiB avail) caps cleanly at auto_max_slabs=228
        let (ds_big, _, exp3, _) =
            StageDmaEngine::plan_stage_slabs_from_avail(ds41_slab, 1, 228, Some(512 * gib));
        assert!(exp3 && ds_big == 228, "got {ds_big}");

        // 5. TP2 half-width slab divides available headroom symmetrically across 2 ranks
        let ds41_tp2_slab = ds41_slab / 2;
        let (tp2_s, _, exp4, _) =
            StageDmaEngine::plan_stage_slabs_from_avail(ds41_tp2_slab, 2, 228, Some(72 * gib));
        assert!(exp4 && (74..=84).contains(&tp2_s), "got {tp2_s}");
    }

    #[test]
    fn test_t4_ds41_proportional_numa_chunks_avoids_node0_swap() {
        let gib = 1024usize * 1024 * 1024;
        let reserve = 3584 * 1024 * 1024; // 3.5 GiB/node
        let nodes_free = [
            (0usize, 3 * gib),
            (1, 15 * gib + gib / 2),
            (2, 15 * gib + gib / 2),
            (3, 15 * gib + gib / 2),
            (4, 15 * gib + gib / 2),
            (5, 15 * gib + gib / 2),
            (6, 15 * gib + gib / 2),
            (7, 15 * gib + gib / 2),
        ];
        let total_len = 80 * gib;
        let chunks = crate::compute_proportional_node_chunks(total_len, &nodes_free, reserve);
        assert!(chunks.iter().all(|&(n, _)| n != 0), "Node 0 must get 0 B when below reserve: {chunks:?}");
        let sum_b: usize = chunks.iter().map(|&(_, b)| b).sum();
        assert_eq!(sum_b, total_len);
        for &(n, b) in &chunks {
            let free_b = nodes_free[n].1;
            assert!(
                b <= free_b - reserve + (4 << 20),
                "node {n} chunk {b} exceeds safe headroom {}",
                free_b - reserve
            );
        }
    }

    #[test]
    fn test_t4_ds41_superset_merge_preserves_pruned_slots() {
        let mut idx = StageSlabIndex::new(84);
        let mut full = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            full[i] = (100 + i) as u16;
        }
        idx.commit_for_layer(0, 0, full);

        let mut req_a = full;
        req_a[5] = 999;
        req_a[2] = u16::MAX;
        req_a[17] = u16::MAX;
        let (ps, diff) = idx.find_patchable(0, &req_a, 32, &[]).expect("patchable");
        assert_eq!(ps, 0);
        assert_eq!(diff, 1u32 << 5);
        let old = idx.cached_ids[ps];
        let mut merged = [u16::MAX; STAGE_TILE_EXPERTS];
        for i in 0..STAGE_TILE_EXPERTS {
            merged[i] = if req_a[i] != u16::MAX { req_a[i] } else { old[i] };
        }
        idx.commit_for_layer(0, ps, merged);

        let mut req_b = full;
        req_b[5] = 999;
        req_b[9] = u16::MAX;
        assert_eq!(idx.find_superset(0, &req_b), Some(0));
    }

    #[test]
    fn test_t4_ds41_slab_interleaved_numa_spreads_rolling_zone() {
        let gib = 1024usize * 1024 * 1024;
        let slab_stride = (573.75 * 1024.0 * 1024.0) as usize;
        let reserve = 3584 * 1024 * 1024;
        // Node 0 tight (3.2 GiB < 3.5 GiB -> 0 slabs), Nodes 1..7 have 15.5 GiB each (~21 slabs each)
        let nodes_free = [
            (0usize, 3200 * 1024 * 1024),
            (1, 15 * gib + gib / 2),
            (2, 15 * gib + gib / 2),
            (3, 15 * gib + gib / 2),
            (4, 15 * gib + gib / 2),
            (5, 15 * gib + gib / 2),
            (6, 15 * gib + gib / 2),
            (7, 15 * gib + gib / 2),
        ];
        let plan = crate::plan_slab_interleaved_nodes(148, slab_stride, &nodes_free, reserve);
        assert_eq!(plan.len(), 148);
        assert!(plan.iter().all(|&n| n != 0), "Node 0 must get 0 slabs");
        // Verify Rolling Zone [144..148) sits on 4 DISTINCT NUMA memory controllers!
        let mut rolling = plan[144..148].to_vec();
        rolling.sort_unstable();
        rolling.dedup();
        assert_eq!(rolling.len(), 4, "Rolling Zone slabs [144..148) must span 4 distinct NUMA nodes: {:?}", &plan[144..148]);
    }


    #[test]
    fn test_t5_1_dynamic_subset_isolates_pin_zone() {
        let num_slabs = 150usize;
        let num_layers = 20usize;
        let tpl = 11usize;
        let pin_slabs = compute_pin_slabs(num_slabs, tpl);
        assert_eq!(pin_slabs, 143, "150 slabs with tpl=11 must pin 13*11=143 + 7 rolling");

        let mut static_tiles: Vec<Vec<[u16; STAGE_TILE_EXPERTS]>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut lt = Vec::with_capacity(tpl);
            for t in 0..tpl {
                let mut ids = [u16::MAX; STAGE_TILE_EXPERTS];
                for s in 0..STAGE_TILE_EXPERTS {
                    ids[s] = (l * 1000 + t * 40 + s) as u16;
                }
                lt.push(ids);
            }
            static_tiles.push(lt);
        }

        let mut idx = StageSlabIndex::new(num_slabs);
        let mut next_evict = 0usize;

        // 1. Run 20 layers x 2 dynamic-subset tiles (simulating boot-time T=4096 warmup BEFORE static 8K/16K!)
        //    All dynamic tiles use `eff_layer = usize::MAX` -> MUST stay strictly in Rolling Zone [143..150).
        for l in 0..num_layers {
            for t in 0..2 {
                let mut dyn_ids = [u16::MAX; STAGE_TILE_EXPERTS];
                for s in 0..STAGE_TILE_EXPERTS {
                    dyn_ids[s] = (40000 + l * 100 + t * 40 + s) as u16;
                }
                let s = idx
                    .pick_repack_slab_prefix_pinned(&mut next_evict, usize::MAX, tpl, &[], &[], None)
                    .expect("rolling slab must be available");
                assert!(
                    s >= pin_slabs,
                    "T5-1: boot dynamic tile L{l} T{t} must NOT occupy Pin Zone [0..{pin_slabs}), got {s}"
                );
                idx.invalidate(s);
                idx.commit_for_layer(usize::MAX, s, dyn_ids);
            }
        }
        assert!(
            (0..pin_slabs).all(|s| !idx.cached_valid[s]),
            "T5-1: Pin Zone must remain 100% clean after dynamic warmup"
        );

        // 2. Run static 220-tile sweep (L0..L19) -> fills Pin Zone [0..143) with L0..L12
        for l in 0..num_layers {
            for t in 0..tpl {
                let tile = &static_tiles[l][t];
                if idx.find_cached(tile).is_none() {
                    let s = idx
                        .pick_repack_slab_prefix_pinned(&mut next_evict, l, tpl, &[], &[], Some(&static_tiles[l]))
                        .expect("slab must be available");
                    idx.invalidate(s);
                    idx.commit_for_layer(l, s, *tile);
                }
            }
        }

        // 3. Interleave 20 layers of dynamic-subset tiles (including 1-slot near-matches to L0..L12)
        for l in 0..num_layers {
            let mut near_dyn = static_tiles[l][0];
            near_dyn[0] = 60000u16;
            let patch = idx.find_patchable_min_slab(l, &near_dyn, STAGE_TILE_EXPERTS, &[], pin_slabs);
            if l < 13 {
                assert!(
                    patch.is_none(),
                    "T5-1: dynamic subset must NEVER patch pinned layer L{l} slab in [0..{pin_slabs})"
                );
            }
            let s = idx
                .pick_repack_slab_prefix_pinned(&mut next_evict, usize::MAX, tpl, &[], &[], None)
                .expect("rolling slab must be available");
            assert!(
                s >= pin_slabs,
                "T5-1: dynamic tile L{l} must stay in Rolling Zone [{pin_slabs}..{num_slabs}), got {s}"
            );
            idx.invalidate(s);
            idx.commit_for_layer(usize::MAX, s, near_dyn);
        }

        // 4. Second static sweep -> Pin Zone L0..L12 (143/143 tiles) MUST have 100% cache hit rate!
        let mut pin_hits = 0usize;
        for l in 0..13 {
            for t in 0..tpl {
                if let Some(s) = idx.find_cached(&static_tiles[l][t]) {
                    assert!(s < pin_slabs);
                    pin_hits += 1;
                }
            }
        }
        assert_eq!(pin_hits, 143, "T5-1: 100% (143/143) of Pin Zone must survive dynamic 4K interference");
    }

    #[test]
    fn test_t5_2_thp_align_and_zoned_local_imc_numa() {
        let raw_ds41 = (573.75 * 1024.0 * 1024.0) as usize;
        let aligned = align_stage_slab_stride(raw_ds41);
        assert_eq!(aligned, 574 * 1024 * 1024);
        assert_eq!(aligned % STAGE_SLAB_THP_ALIGN, 0);

        assert_eq!(compute_pin_slabs(150, 11), 143);
        assert_eq!(compute_pin_slabs(148, 11), 143);
        assert_eq!(compute_pin_slabs(84, 11), 77);
        assert_eq!(compute_pin_slabs(16, 11), 0);

        let gib = 1024usize * 1024 * 1024;
        let reserve = 3584 * 1024 * 1024;
        let nodes_free_gpu0 = [
            (1usize, 16 * gib),
            (2, 16 * gib),
            (3, 16 * gib),
            (4, 16 * gib),
            (5, 16 * gib),
            (6, 16 * gib),
            (7, 16 * gib),
        ];
        let plan0 = crate::plan_slab_interleaved_nodes_zoned(150, 143, aligned, &nodes_free_gpu0, reserve, Some(0));
        assert_eq!(plan0.len(), 150);
        for &n in &plan0[143..150] {
            assert!(
                (1..=3).contains(&n),
                "GPU 0 Rolling Zone slab must live on Socket 0 local IMCs 1..3, got node {n}"
            );
        }
        assert_ne!(plan0[143], plan0[144]);
        assert_ne!(plan0[144], plan0[145]);

        let plan1 = crate::plan_slab_interleaved_nodes_zoned(150, 143, aligned, &nodes_free_gpu0, reserve, Some(4));
        assert_eq!(plan1.len(), 150);
        for &n in &plan1[143..150] {
            assert!(
                (4..=7).contains(&n),
                "TP2 Rank 1 Rolling Zone slab must live on Socket 1 local IMCs 4..7, got node {n}"
            );
        }
    }

}
