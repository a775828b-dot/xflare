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
    CpuShareDesc, ElasticCtrlLine, LayerHotDesc, LayerHotDescV9, LayerTileDesc, StageBufDesc,
    StageBufDescV9, StageRingDescV9, XFlareMailbox, MAX_CPUSHARE_BATCH_ROWS, MAX_CPUSHARE_EXPERTS,
    MAX_HOT_LAYERS, MAX_HOT_SLOTS_TRACKED, MAX_STAGE_RING_BUFS,
};
use crate::stage::{StageSlabLayout, STAGE_TILE_EXPERTS};
use crate::lockstep_swap::LockstepSwapCmd;
use crate::{CpuRoute, ExpertFormat, MoeGeometry};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_NOT_READY: i32 = 600;
const PINNED_READ_SCRATCH_ELEMS: usize = 4096;
const PINNED_READ_SCRATCH_BYTES: usize = PINNED_READ_SCRATCH_ELEMS * std::mem::size_of::<i32>();
const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DISABLE_TIMING: u32 = 2;
const CU_MEMHOSTREGISTER_PORTABLE: u32 = 1;
const CU_POINTER_ATTRIBUTE_CONTEXT: u32 = 1;
const MPOL_INTERLEAVE: i32 = 3;
const SYS_MBIND: libc::c_long = 237;
pub const MAX_SWAPS_PER_STEP: usize = 48;
const MAX_STAGE_CACHE_SLABS: usize = 12; // up to 12 slabs (dynamically capped to <= 4 GiB when slab_bytes > 640 MiB!)
const MAX_CONST_SCALARS: usize = 512; // covers -1 and 0..511 (all expert IDs & slot IDs!)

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
}

impl HotLayerPlanes {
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
}

impl StagePlanes {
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
    _ctx: *mut c_void,
    native_ctx: bool,
    stream: *mut c_void,
    cu_stream_destroy: CuStreamDestroy,
    cu_stream_synchronize: CuStreamSynchronize,
    cu_stream_query: CuStreamQuery,
    cu_memcpy_htod_async: CuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: CuMemcpyDtoHAsync,
    cu_mem_host_unregister: CuMemHostUnregister,
    host_buf: *mut u8,
    raw_len: usize,
    slot_stride: usize,
    /// Pinned int32 scratch: `[0..16)` holds `-1` and `[16..16+128)` holds `0..127` immutable constants!
    /// Using immutable pinned constants guarantees zero host-overwrite races across async `cuMemcpyHtoDAsync`!
    const_scalars: *mut i32,
    /// Pinned 16 KiB host staging buffer for `cuMemcpyDtoHAsync` (avoids CUDA pageable-D2H context sync deadlock).
    read_scratch: *mut i32,
}

unsafe impl Send for CudaDriver {}

impl CudaDriver {
    fn load_on_nodes(
        max_single_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        numa_nodes: Option<&[usize]>,
    ) -> Result<Self, String> {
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
            let cu_memcpy_dtoh_async = sym!("cuMemcpyDtoHAsync_v2", CuMemcpyDtoHAsync);
            let cu_mem_host_register = sym!("cuMemHostRegister_v2", CuMemHostRegister);
            let cu_mem_host_unregister = sym!("cuMemHostUnregister", CuMemHostUnregister);

            let (ctx, native_ctx) = resolve_cuda_ctx(lib, explicit_ctx, dev_ptr_hint)?;
            // Bind ONCE on the pinned CPU dispatcher thread (never again during serving!)
            let rc = cu_ctx_set_current(ctx);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed: rc={rc}"));
            }
            let mut stream: *mut c_void = std::ptr::null_mut();
            let rc = cu_stream_create(&mut stream, CU_STREAM_NON_BLOCKING);
            if rc != CUDA_SUCCESS || stream.is_null() {
                return Err(format!("cuStreamCreate failed: rc={rc}"));
            }
            let slot_stride = (max_single_slab_bytes + 4095) & !4095;
            let raw_len = (slot_stride * MAX_SWAPS_PER_STEP
                + 4096
                + PINNED_READ_SCRATCH_BYTES
                + (2 * 1024 * 1024 - 1))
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
            // Bind decode hot-swap DMA slabs to Socket-0 Nodes 1..3 (mask 0x0E: 9 DDR5 channels local to
            // the GPU PCIe 5.0 Root Complex -> zero cross-socket xGMI hops, while keeping Node 0 free for
            // CUDA driver pinned pages!). Overrideable via `XFLARE_SWAP_NUMA_MASK`.
            let n_nodes = crate::numa::detect_numa_nodes_count();
            let nodemask: libc::c_ulong = crate::numa::resolve_interleave_mask(
                crate::numa::InterleavePurpose::HotSwapSlab,
                n_nodes,
                numa_nodes,
            ) as libc::c_ulong;
            let _ = libc::syscall(
                SYS_MBIND,
                raw_host,
                raw_len,
                MPOL_INTERLEAVE,
                &nodemask as *const libc::c_ulong,
                64usize,
                0u32,
            );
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
            let const_scalars = host_buf.add(slot_stride * MAX_SWAPS_PER_STEP) as *mut i32;
            let read_scratch = host_buf.add(slot_stride * MAX_SWAPS_PER_STEP + 4096) as *mut i32;
            // Populate immutable pinned constants: [0] = -1, [1 + v] = v for v in 0..512
            *const_scalars = -1;
            for v in 0..MAX_CONST_SCALARS {
                *const_scalars.add(1 + v) = v as i32;
            }
            Ok(Self {
                _lib: lib,
                _ctx: ctx,
                native_ctx,
                stream,
                cu_stream_destroy,
                cu_stream_synchronize,
                cu_stream_query,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_mem_host_unregister,
                host_buf,
                raw_len,
                slot_stride,
                const_scalars,
                read_scratch,
            })
        }
    }

    #[inline(always)]
    fn slab_ptr(&self, idx: usize) -> *mut u8 {
        unsafe { self.host_buf.add(idx * self.slot_stride) }
    }

    fn read_hot_slot_map(&self, dev_ptr: u64, dst: &mut [i32]) -> bool {
        unsafe {
            let mut offset = 0usize;
            while offset < dst.len() {
                let chunk = (dst.len() - offset).min(PINNED_READ_SCRATCH_ELEMS);
                let src_addr = dev_ptr + ((offset * std::mem::size_of::<i32>()) as u64);
                let rc = (self.cu_memcpy_dtoh_async)(
                    self.read_scratch as *mut c_void,
                    src_addr,
                    chunk * std::mem::size_of::<i32>(),
                    self.stream,
                );
                if rc != CUDA_SUCCESS {
                    return false;
                }
                loop {
                    let q = (self.cu_stream_query)(self.stream);
                    if q == CUDA_SUCCESS {
                        break;
                    }
                    if q != CUDA_ERROR_NOT_READY {
                        return false;
                    }
                    std::hint::spin_loop();
                }
                std::ptr::copy_nonoverlapping(
                    self.read_scratch,
                    dst.as_mut_ptr().add(offset),
                    chunk,
                );
                offset += chunk;
            }
            true
        }
    }

    /// Fire-and-forget 4-byte async write of immutable constant (`-1` or `0..511`) onto `self.stream` (ZERO sync!).
    #[inline(always)]
    fn enqueue_u32_write(&self, dev_ptr: u64, elem_idx: usize, val: i32) -> bool {
        debug_assert!(val < MAX_CONST_SCALARS as i32);
        unsafe {
            let src_ptr = if val < 0 {
                self.const_scalars
            } else {
                self.const_scalars.add(1 + (val as usize))
            };
            let dst = dev_ptr + (elem_idx as u64) * 4;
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
        let layout = StageSlabLayout::for_format(geom, desc.fmt, 1);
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
                let hs = desc.hot_slots as u64;
                let g1_src = src.add(layout.g1_off);
                let g2_src = src.add(layout.g2_off);
                let r5 = (self.cu_memcpy_htod_async)(desc.g1_ptr + s * 4, g1_src as *const c_void, 4, self.stream);
                let r6 = (self.cu_memcpy_htod_async)(desc.g1_ptr + (hs + s) * 4, g1_src.add(4) as *const c_void, 4, self.stream);
                let r7 = (self.cu_memcpy_htod_async)(desc.g2_ptr + s * 4, g2_src as *const c_void, 4, self.stream);
                let r8 = (self.cu_memcpy_htod_async)(desc.g2_ptr + (hs + s) * 4, g2_src.add(4) as *const c_void, 4, self.stream);
                ok = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS && r7 == CUDA_SUCCESS && r8 == CUDA_SUCCESS;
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
        let layout = StageSlabLayout::for_format(geom, desc.fmt, 1);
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
                let hs = desc.hot_slots as u64;
                let g1_dst = dst.add(layout.g1_off);
                let g2_dst = dst.add(layout.g2_off);
                let r5 = (self.cu_memcpy_dtoh_async)(g1_dst as *mut c_void, desc.g1_ptr + s * 4, 4, self.stream);
                let r6 = (self.cu_memcpy_dtoh_async)(g1_dst.add(4) as *mut c_void, desc.g1_ptr + (hs + s) * 4, 4, self.stream);
                let r7 = (self.cu_memcpy_dtoh_async)(g2_dst as *mut c_void, desc.g2_ptr + s * 4, 4, self.stream);
                let r8 = (self.cu_memcpy_dtoh_async)(g2_dst.add(4) as *mut c_void, desc.g2_ptr + (hs + s) * 4, 4, self.stream);
                ok = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS && r7 == CUDA_SUCCESS && r8 == CUDA_SUCCESS;
            }
            ok
        }
    }

    #[inline(always)]
    fn is_idle(&self) -> bool {
        unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS }
    }

    fn sync(&self) {
        unsafe {
            let _ = (self.cu_stream_synchronize)(self.stream);
        }
    }

    /// Bind `CudaDriver`'s existing raw C function-pointer fields to host-memory
    /// `copy_nonoverlapping` on an anonymous `mmap` (zero trait layer, test-only) so
    /// CPU-only unit tests can deterministically verify the 4-stage swap state machine,
    /// cold-tile bijection, and pinned scratch reads without a live CUDA device.
    #[cfg(test)]
    fn new_host_mock_for_test(max_single_slab_bytes: usize) -> Self {
        unsafe extern "C" fn ok_stream(_s: *mut c_void) -> i32 {
            CUDA_SUCCESS
        }
        unsafe extern "C" fn ok_unreg(_p: *mut c_void) -> i32 {
            CUDA_SUCCESS
        }
        unsafe extern "C" fn copy_htod(
            dst: u64,
            src: *const c_void,
            bytes: usize,
            _s: *mut c_void,
        ) -> i32 {
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
            CUDA_SUCCESS
        }
        unsafe extern "C" fn copy_dtoh(
            dst: *mut c_void,
            src: u64,
            bytes: usize,
            _s: *mut c_void,
        ) -> i32 {
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
            CUDA_SUCCESS
        }

        let slot_stride = (max_single_slab_bytes + 4095) & !4095;
        let scalar_bytes = 4096usize;
        let raw_len =
            ((slot_stride * MAX_SWAPS_PER_STEP + scalar_bytes + PINNED_READ_SCRATCH_BYTES) + 4095)
                & !4095;
        let raw_host = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(raw_host != libc::MAP_FAILED, "mock mmap({raw_len}) failed");
        let host_buf = raw_host as *mut u8;
        let const_scalars = unsafe { host_buf.add(slot_stride * MAX_SWAPS_PER_STEP) as *mut i32 };
        let read_scratch =
            unsafe { host_buf.add(slot_stride * MAX_SWAPS_PER_STEP + scalar_bytes) as *mut i32 };
        unsafe {
            *const_scalars = -1;
            for v in 0..MAX_CONST_SCALARS {
                *const_scalars.add(1 + v) = v as i32;
            }
        }
        Self {
            _lib: std::ptr::null_mut(),
            _ctx: std::ptr::null_mut(),
            native_ctx: true,
            stream: std::ptr::null_mut(),
            cu_stream_destroy: ok_stream,
            cu_stream_synchronize: ok_stream,
            cu_stream_query: ok_stream,
            cu_memcpy_htod_async: copy_htod,
            cu_memcpy_dtoh_async: copy_dtoh,
            cu_mem_host_unregister: ok_unreg,
            host_buf,
            raw_len,
            slot_stride,
            const_scalars,
            read_scratch,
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

impl LayerState {
    /// Store spare cold-tile slots in descending order so `.pop()` always returns the smallest `(tile_idx, pos)`.
    fn set_spare_locs(&mut self, mut spares: Vec<(u16, u16)>) {
        spares.sort_unstable_by(|a, b| b.cmp(a));
        self.spare_locs = spares;
    }

    fn pop_spare_loc(&mut self) -> Option<(u16, u16)> {
        self.spare_locs.pop()
    }

    /// Re-insert a spare slot preserving descending order so dual-rank cold-tile allocations stay identical.
    fn push_spare_loc(&mut self, loc: (u16, u16)) {
        let idx = self.spare_locs.partition_point(|x| *x > loc);
        self.spare_locs.insert(idx, loc);
    }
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
}

pub struct DynamicHotSwapper {
    geom: MoeGeometry,
    vram_exclusive: bool,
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
    cuda_context: usize,
    numa_nodes: Option<Vec<usize>>,
    max_single_slab_bytes: usize,
    driver: Option<CudaDriver>,
    driver_failed: bool,
    layers: Vec<LayerState>,
    /// Stage 1 -> Stage 2a queue (`vram_exclusive` only): `old_eid` D2H copy in flight (`old_eid` still hot on GPU!).
    d2h_queue: Vec<SwapItem>,
    /// Stage 1/2a -> Stage 2b queue: `old_eid` was evicted (`-1`, and already scattered into RAM if `vram_exclusive`).
    evicted_queue: Vec<SwapItem>,
    /// Stage 2b -> Stage 3 queue: `new_eid` H2D weights DMA enqueued; ready to publish `new_eid -> slot`!
    dma_queue: Vec<SwapItem>,
    /// Stage 3 -> Stage 4 queue (`vram_exclusive` only): `new_eid -> slot` landed; reclaim `new_eid`'s RAM slot!
    reclaim_queue: Vec<SwapItem>,
    pub total_swaps: u64,
    pub total_hot_hits: u64,
    pub total_cold_misses: u64,
    pub total_aborts: u64,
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
        Self::new_with_max_slab_on_nodes(
            geom,
            max_single_slab_bytes,
            num_layers,
            num_experts,
            max_swaps_per_step,
            cuda_context,
            None,
        )
    }

    pub fn new_with_max_slab_on_nodes(
        geom: MoeGeometry,
        max_single_slab_bytes: usize,
        num_layers: usize,
        num_experts: usize,
        max_swaps_per_step: usize,
        cuda_context: usize,
        numa_nodes: Option<&[usize]>,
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
            .ok().and_then(|s| s.parse().ok()).unwrap_or(3200u64).clamp(500, 10000);
        let dk_words = (num_experts + 63) / 64;
        let layers = (0..num_layers)
            .map(|_| LayerState {
                desc: None,
                elastic_desc: None,
                tiles: None,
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
            num_layers,
            num_experts,
            max_swaps_per_step: max_swaps_per_step.min(MAX_SWAPS_PER_STEP),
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
            cuda_context,
            numa_nodes: numa_nodes.map(|s| s.to_vec()),
            max_single_slab_bytes,
            driver: None,
            driver_failed: false,
            layers,
            d2h_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP / 2),
            evicted_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP),
            dma_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP),
            reclaim_queue: Vec::with_capacity(MAX_SWAPS_PER_STEP / 2),
            total_swaps: 0,
            total_hot_hits: 0,
            total_cold_misses: 0,
            total_aborts: 0,
            evict_ns: 0,
            repack_ns: 0,
            dma_enq_ns: 0,
            pub_ns: 0,
        }
    }

    pub fn set_vram_exclusive(&mut self, enabled: bool) {
        self.vram_exclusive = enabled;
        if enabled {
            // Slabs 0..24 are H2D promotion slabs; slabs 24..48 are D2H eviction slabs!
            self.max_swaps_per_step = self.max_swaps_per_step.min(MAX_SWAPS_PER_STEP / 2);
        }
    }

    /// Initialize per-layer expert EMA priors from a ranked routing profile so empty elastic hot slots
    /// immediately fast-fill with the true top-ranked cold experts during boot warmup and post-prefill recovery.
    pub fn set_seed_priors(&mut self, priors: &[Vec<f32>]) {
        for (l, row) in priors.iter().enumerate().take(self.num_layers) {
            let dst = &mut self.layers[l].ema;
            for (e, &val) in row.iter().enumerate().take(self.num_experts) {
                if val > dst[e] {
                    dst[e] = val;
                }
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
    pub fn fill_inflight_eid_mask(&self, layer_id: usize, mask: &mut [u64; 8]) {
        if let Some(ls) = self.layers.get(layer_id) {
            for (e, &in_fl) in ls.cand_in_flight.iter().enumerate() {
                if in_fl && (e >> 6) < 8 {
                    mask[e >> 6] |= 1u64 << (e & 63);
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
                if (it.old_eid >> 6) < 8 {
                    mask[it.old_eid >> 6] |= 1u64 << (it.old_eid & 63);
                }
                if (it.new_eid >> 6) < 8 {
                    mask[it.new_eid >> 6] |= 1u64 << (it.new_eid & 63);
                }
            }
        }
    }

    /// Eagerly initialize CUDA stream & pinned staging slab on Helios's native `CUcontext`
    /// while the GPU is 100% idle (before serving any requests -> zero CUPTI / context-lock deadlock!).
    pub fn eager_init(&mut self) {
        if !self.is_enabled() || self.driver.is_some() || self.cuda_context == 0 {
            return;
        }
        match CudaDriver::load_on_nodes(self.max_single_slab_bytes, self.cuda_context, 0, self.numa_nodes.as_deref()) {
            Ok(drv) => {
                eprintln!(
                    "[xflare-swap] Activated Phase 3.5 Zero-Sync 3-Stage Async DMA Hot-Slot Swapper (ctx={}, max_swaps={}/step, slab={:.1} MiB)",
                    if drv.native_ctx { "helios-native" } else { "primary-fallback" },
                    self.max_swaps_per_step,
                    (drv.slot_stride * MAX_SWAPS_PER_STEP) as f64 / (1024.0 * 1024.0)
                );
                self.driver = Some(drv);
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
        hot_hits: &[u32; MAX_HOT_SLOTS_TRACKED],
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
        hot_hits: &[u32; MAX_HOT_SLOTS_TRACKED],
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
        hot_hits: &[u32; MAX_HOT_SLOTS_TRACKED],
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
        hot_hits: &[u32; MAX_HOT_SLOTS_TRACKED],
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
        hot_hits: &[u32; MAX_HOT_SLOTS_TRACKED],
        miss_eids: &[u16],
    ) {
        if !self.is_enabled() || layer >= self.num_layers || layer >= MAX_HOT_LAYERS {
            return;
        }
        if self.driver.is_none() {
            let hint_ptr = if layer_desc.w1_ptr != 0 {
                layer_desc.w1_ptr
            } else {
                layer_desc.hot_slot_map_ptr
            };
            match CudaDriver::load_on_nodes(self.max_single_slab_bytes, self.cuda_context, hint_ptr, self.numa_nodes.as_deref()) {
                Ok(drv) => {
                    eprintln!(
                        "[xflare-swap] Activated Phase 3.5 Zero-Sync 3-Stage Async DMA Hot-Slot Swapper (ctx={}, max_swaps={}/step, slab={:.1} MiB)",
                        if drv.native_ctx { "helios-native" } else { "primary-fallback" },
                        self.max_swaps_per_step,
                        (drv.slot_stride * MAX_SWAPS_PER_STEP) as f64 / (1024.0 * 1024.0)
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
        let Some(drv) = self.driver.as_ref() else { return };
        let st = &mut self.layers[layer];
        if st.desc.is_none() {
            let s_base = (layer_desc.hot_slots as usize).min(MAX_HOT_SLOTS_TRACKED);
            let s_elas = elastic_desc
                .map(|ed| ed.hot_slots as usize)
                .unwrap_or(0)
                .min(MAX_HOT_SLOTS_TRACKED.saturating_sub(s_base));
            let s = s_base + s_elas;
            let mut gpu_map = vec![-1i32; self.num_experts];
            if !drv.read_hot_slot_map(layer_desc.hot_slot_map_ptr, &mut gpu_map) {
                return;
            }
            let mut slot_to_eid = vec![-1i32; s];
            for (eid, &slot) in gpu_map.iter().enumerate() {
                if slot >= 0 && (slot as usize) < s {
                    slot_to_eid[slot as usize] = eid as i32;
                    st.ema[eid] = st.ema[eid].max(1.6);
                }
            }
            st.desc = Some(layer_desc);
            st.elastic_desc = if s_elas > 0 { elastic_desc } else { None };
            st.base_hot_slots = s_base;
            st.hot_slots = s;
            st.slot_to_eid = slot_to_eid;
            st.eid_to_slot = gpu_map;
            st.slot_cooldown = vec![0; s];
            st.slot_in_flight = vec![false; s];
            // If Phase 3+3.5 unified prefill tiles exist, read `tile_eids_2d` once to mirror cold locations & ALL spare slots!
            if tile_desc.initialized != 0 && tile_desc.tile_eids_ptr != 0 && tile_desc.num_tiles > 0 {
                let nt = tile_desc.num_tiles as usize;
                let ts = tile_desc.tile_size as usize;
                let mut eids_flat = vec![-1i32; nt * ts];
                if drv.read_hot_slot_map(tile_desc.tile_eids_ptr, &mut eids_flat) {
                    let mut spares = Vec::new();
                    for t in 0..nt {
                        for pos in 0..ts {
                            let ce = eids_flat[t * ts + pos];
                            if ce >= 0 && (ce as usize) < self.num_experts {
                                st.cold_loc[ce as usize] = (t as u16, pos as u16);
                            } else {
                                spares.push((t as u16, pos as u16));
                            }
                        }
                    }
                    if !spares.is_empty() {
                        st.tiles = Some(*tile_desc);
                        st.set_spare_locs(spares);
                    }
                }
            }
        } else if st.elastic_desc.is_none() {
            if let Some(ed) = elastic_desc {
                let s_elas = (ed.hot_slots as usize).min(MAX_HOT_SLOTS_TRACKED.saturating_sub(st.base_hot_slots));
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

        let decay = self.ema_decay;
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
                drv.sync();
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

        let mut kept_ev = Vec::with_capacity(self.evicted_queue.len());
        for item in self.evicted_queue.drain(..) {
            if item.is_elastic && layer_overlaps(&self.layers[item.layer]) {
                let st = &mut self.layers[item.layer];
                if let Some(ref desc) = st.desc {
                    if item.old_eid < self.num_experts {
                        let _ = drv.enqueue_map_write(desc.hot_slot_map_ptr, item.old_eid, -1);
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
                        if st.eid_to_slot[item.old_eid] >= st.base_hot_slots as i32 {
                            st.eid_to_slot[item.old_eid] = -1;
                        }
                    }
                    if item.new_eid < self.num_experts {
                        let _ = drv.enqueue_map_write(desc.hot_slot_map_ptr, item.new_eid, -1);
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
        for st in self.layers.iter_mut() {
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

    /// Returns true if all 4 swap pipeline queues are empty.
    #[inline]
    pub fn all_queues_idle(&self) -> bool {
        self.d2h_queue.is_empty()
            && self.evicted_queue.is_empty()
            && self.dma_queue.is_empty()
            && self.reclaim_queue.is_empty()
    }

    /// Returns true once `layer`'s GPU hot-slot map has been bound to this swapper.
    #[inline]
    pub fn layer_initialized(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(|st| st.desc.is_some())
    }

    /// Collects local expert IDs from base hot slots that recorded GPU hits in `hot_hits`.
    pub fn collect_hot_hit_eids(
        &self,
        layer: usize,
        hot_hits: &[u32; MAX_HOT_SLOTS_TRACKED],
    ) -> Vec<u16> {
        let Some(st) = self.layers.get(layer) else {
            return Vec::new();
        };
        let n_slots = st.base_hot_slots.min(st.slot_to_eid.len()).min(hot_hits.len());
        let mut out = Vec::new();
        for (slot, &hits) in hot_hits[..n_slots].iter().enumerate() {
            if hits > 0 {
                let eid = st.slot_to_eid[slot];
                if eid >= 0 && (eid as usize) < self.num_experts {
                    out.push(eid as u16);
                }
            }
        }
        out
    }

    /// Advance in-flight async DMA swap pipeline stages (Stage 4 -> Stage 3 -> optional Fast-Fill
    /// -> Stage 2b -> Stage 2a) without running Stage 1 candidate selection.
    ///
    /// Returns `true` when Stage 1 is unblocked (`!d2h_busy`, `!evicted_busy`, `!did_fast_fill`,
    /// `driver.is_idle()`, and `doorbell_seq == last_seq`).
    pub fn advance_inflight_swaps_tiered_with_elastic<FRepack, FRes, FUnpack, FReclaim>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        active_elastic_count: Option<&AtomicU32>,
        miss_scores: &mut [Vec<f32>],
        allow_local_fast_fill: bool,
        mut repack_one_expert: FRepack,
        mut is_ram_resident: FRes,
        mut unpack_evicted_to_ram: FUnpack,
        mut reclaim_promoted_ram: FReclaim,
    ) -> bool
    where
        FRepack: FnMut(usize, *mut u8),
        FRes: FnMut(usize, usize) -> bool,
        FUnpack: FnMut(usize, usize, u16, *const u8),
        FReclaim: FnMut(usize, usize),
    {
        if !self.is_enabled() || self.driver.is_none() {
            return false;
        }
        if doorbell_seq.load(Ordering::Acquire) != last_seq || !self.driver.as_ref().unwrap().is_idle() {
            return false;
        }
        let d2h_base = MAX_SWAPS_PER_STEP / 2;
        let max_h2d_slabs = if self.vram_exclusive { d2h_base } else { MAX_SWAPS_PER_STEP };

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
        if !self.dma_queue.is_empty() {
            let t_p = std::time::Instant::now();
            let items: Vec<SwapItem> = self.dma_queue.drain(..).collect();
            let drv = self.driver.as_ref().unwrap();
            for item in items {
                let st = &mut self.layers[item.layer];
                if let Some(desc) = st.desc {
                    if !item.is_elastic {
                        if let (Some(td), Some((sp_t, sp_p))) = (st.tiles, item.spare) {
                            let (ct, cp) = st.cold_loc[item.new_eid];
                            if ct != u16::MAX {
                                let ts = td.tile_size as usize;
                                let e_tot = self.num_experts;
                                let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (ct as usize) * e_tot + item.new_eid, -1);
                                let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (ct as usize) * ts + (cp as usize), item.old_eid as i32);
                                let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (ct as usize) * e_tot + item.old_eid, cp as i32);
                                if sp_t != ct {
                                    let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (sp_t as usize) * e_tot + item.old_eid, -1);
                                }
                                let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (sp_t as usize) * ts + (sp_p as usize), -1);
                                st.cold_loc[item.old_eid] = (ct, cp);
                                st.cold_loc[item.new_eid] = (u16::MAX, u16::MAX);
                                st.push_spare_loc((sp_t, sp_p));
                            }
                        }
                    }
                    if drv.enqueue_map_write(desc.hot_slot_map_ptr, item.new_eid, item.slot as i32) {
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
        if allow_local_fast_fill && self.d2h_queue.is_empty() && doorbell_seq.load(Ordering::Acquire) == last_seq {
            let mut fill_cands: Vec<(f32, usize, usize, usize)> = Vec::new();
            for l in 0..self.num_layers {
                let st = &self.layers[l];
                if st.elastic_desc.is_none() || st.hot_slots <= st.base_hot_slots {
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
            let room = MAX_SWAPS_PER_STEP.saturating_sub(self.evicted_queue.len());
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
                    });
                }
            }
        }
        if has_free_elastic {
            did_fast_fill = true;
        }

        let step_h2d_cap = if did_fast_fill { MAX_SWAPS_PER_STEP } else { max_h2d_slabs };
        let budget = std::time::Duration::from_micros(if did_fast_fill {
            self.budget_us.max(15_000)
        } else {
            self.budget_us
        });

        // --- STAGE 2b: Repack + Enqueue async H2D DMA for slots evicted (`-1`) or empty elastic slots ---
        if !self.evicted_queue.is_empty() {
            let items: Vec<SwapItem> = self.evicted_queue.drain(..).collect();
            let mut slot_idx = 0usize;
            for (i, item) in items.iter().copied().enumerate() {
                if doorbell_seq.load(Ordering::Acquire) != last_seq || t_win.elapsed() >= budget || slot_idx >= step_h2d_cap {
                    if doorbell_seq.load(Ordering::Acquire) != last_seq {
                        self.total_aborts += 1;
                    }
                    self.evicted_queue.extend_from_slice(&items[i..]);
                    return false;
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
                let slab_ptr = self.driver.as_ref().unwrap().slab_ptr(slot_idx);
                let t_r = std::time::Instant::now();
                let global_eid = item.layer * self.num_experts + item.new_eid;
                repack_one_expert(global_eid, slab_ptr);
                self.repack_ns += t_r.elapsed().as_nanos() as u64;

                let t_d = std::time::Instant::now();
                let ok = self
                    .driver
                    .as_ref()
                    .unwrap()
                    .enqueue_expert_dma(&target_desc, local_slot, self.geom, slot_idx);
                self.dma_enq_ns += t_d.elapsed().as_nanos() as u64;
                if ok {
                    self.dma_queue.push(item);
                    slot_idx += 1;
                }
            }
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
                    return false;
                }
                let d2h_ptr = self.driver.as_ref().unwrap().slab_ptr(d2h_base + item.d2h_slab_idx as usize);
                let t_r = std::time::Instant::now();
                unpack_evicted_to_ram(item.layer, item.old_eid, item.spare_ram_slot, d2h_ptr as *const u8);
                self.repack_ns += t_r.elapsed().as_nanos() as u64;

                let drv = self.driver.as_ref().unwrap();
                let st = &mut self.layers[item.layer];
                if let Some(desc) = st.desc {
                    let spare = if let Some(td) = st.tiles {
                        if let Some((sp_t, sp_p)) = st.pop_spare_loc() {
                            let ts = td.tile_size as usize;
                            let e_tot = self.num_experts;
                            let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (sp_t as usize) * ts + (sp_p as usize), item.old_eid as i32);
                            let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (sp_t as usize) * e_tot + item.old_eid, sp_p as i32);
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

        let s1_busy = !self.d2h_queue.is_empty() || !self.evicted_queue.is_empty() || did_fast_fill;
        !s1_busy && doorbell_seq.load(Ordering::Acquire) == last_seq
    }

    fn enqueue_stage1_entries<FAlloc, FFree>(
        &mut self,
        entries: &[(usize, usize, usize, usize)],
        active_elastic_count: Option<&AtomicU32>,
        mut alloc_swap_ram_slot: FAlloc,
        mut free_swap_ram_slot: FFree,
    ) where
        FAlloc: FnMut(usize) -> Option<u16>,
        FFree: FnMut(usize, u16),
    {
        if entries.is_empty() {
            return;
        }
        let d2h_base = MAX_SWAPS_PER_STEP / 2;
        let t_e = std::time::Instant::now();
        let drv = self.driver.as_ref().unwrap();
        let mut d2h_idx = 0u16;
        for &(layer, victim_slot, old_eid, new_eid) in entries {
            if layer >= self.num_layers || old_eid >= self.num_experts || new_eid >= self.num_experts {
                continue;
            }
            let st = &mut self.layers[layer];
            if victim_slot >= st.hot_slots {
                continue;
            }
            let is_elas = victim_slot >= st.base_hot_slots && st.elastic_desc.is_some();
            if let Some(desc) = st.desc {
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
                        });
                    }
                } else if self.vram_exclusive {
                    if (d2h_idx as usize) >= d2h_base {
                        break;
                    }
                    let Some(spare_ram_slot) = alloc_swap_ram_slot(layer) else { continue };
                    if drv.enqueue_expert_d2h(&desc, victim_slot, self.geom, d2h_base + d2h_idx as usize) {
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
                        });
                        d2h_idx += 1;
                    } else {
                        free_swap_ram_slot(layer, spare_ram_slot);
                    }
                } else {
                    let spare = if let Some(td) = st.tiles {
                        let Some((sp_t, sp_p)) = st.pop_spare_loc() else { continue };
                        let ts = td.tile_size as usize;
                        let e_tot = self.num_experts;
                        let _ = drv.enqueue_u32_write(td.tile_eids_ptr, (sp_t as usize) * ts + (sp_p as usize), old_eid as i32);
                        let _ = drv.enqueue_u32_write(td.tile_maps_ptr, (sp_t as usize) * e_tot + old_eid, sp_p as i32);
                        Some((sp_t, sp_p))
                    } else {
                        None
                    };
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
                            is_elastic: false,
                            spare,
                            spare_ram_slot: u16::MAX,
                            d2h_slab_idx: 0,
                        });
                    } else if let Some(sp) = spare {
                        st.push_spare_loc(sp);
                    }
                }
            }
        }
        self.evict_ns += t_e.elapsed().as_nanos() as u64;
    }

    /// Deterministically enqueues lockstep Stage-1 evictions without doorbell gating.
    pub fn enqueue_lockstep_stage1_cmds<FAlloc, FFree>(
        &mut self,
        cmds: &[LockstepSwapCmd],
        active_elastic_count: Option<&AtomicU32>,
        alloc_swap_ram_slot: FAlloc,
        free_swap_ram_slot: FFree,
    ) where
        FAlloc: FnMut(usize) -> Option<u16>,
        FFree: FnMut(usize, u16),
    {
        if !self.is_enabled() || self.driver.is_none() || cmds.is_empty() {
            return;
        }
        let entries: Vec<(usize, usize, usize, usize)> = cmds
            .iter()
            .map(|c| (c.layer, c.slot, c.old_eid as usize, c.new_eid as usize))
            .collect();
        self.enqueue_stage1_entries(&entries, active_elastic_count, alloc_swap_ram_slot, free_swap_ram_slot);
    }

    /// Zero-sync inter-step pipeline with read-only Elastic GPU Hot-Slot fast-fill & zero-D2H replacement.
    pub fn run_inter_step_swaps_tiered_with_elastic<FRepack, FRes, FAlloc, FFree, FUnpack, FReclaim>(
        &mut self,
        doorbell_seq: &AtomicU64,
        last_seq: u64,
        active_elastic_count: Option<&AtomicU32>,
        miss_scores: &mut [Vec<f32>],
        repack_one_expert: FRepack,
        mut is_ram_resident: FRes,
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
        if !self.advance_inflight_swaps_tiered_with_elastic(
            doorbell_seq,
            last_seq,
            active_elastic_count,
            miss_scores,
            true,
            repack_one_expert,
            &mut is_ram_resident,
            unpack_evicted_to_ram,
            reclaim_promoted_ram,
        ) {
            return;
        }
        // --- STAGE 1: Pick next batch of replacement candidates ---
        let mut cands: Vec<(f32, usize, usize, usize, usize)> = Vec::with_capacity(self.num_layers * self.max_per_layer);
        let mut cold_top: Vec<(f32, usize)> = Vec::with_capacity(8);
        let mut hot_bot: Vec<(f32, usize, usize)> = Vec::with_capacity(8);
        for l in 0..self.num_layers {
            let st = &self.layers[l];
            if st.desc.is_none() || st.hot_slots == 0 {
                continue;
            }
            let has_elastic = st.elastic_desc.is_some() && st.hot_slots > st.base_hot_slots;
            let cap = if st.tiles.is_some() && !has_elastic {
                self.max_per_layer.min(st.spare_locs.len())
            } else {
                self.max_per_layer
            };
            if cap == 0 {
                continue;
            }
            cold_top.clear();
            hot_bot.clear();
            for e in 0..self.num_experts {
                let slot = st.eid_to_slot[e];
                let sc = st.ema[e];
                if slot < 0 {
                    let strikes_ok = self.min_strikes <= 1 || st.cold_recent_steps[e].count_ones() >= self.min_strikes;
                    let dk_ok = !self.use_doorkeeper || st.lfu_sketch[e] >= 1;
                    if strikes_ok && dk_ok && !st.cand_in_flight[e] && sc > self.swap_bias && ((!self.vram_exclusive && !has_elastic) || is_ram_resident(l, e)) {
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
                    || (st.lfu_sketch[c_eid] + 1 >= st.lfu_sketch[h_eid])
                    || (c_sc > h_sc * 1.8 + 1.5);
                if lfu_ok && c_sc > h_sc * self.swap_ratio + self.swap_bias {
                    cands.push(((c_sc - h_sc) * layer_prio, l, h_slot, h_eid, c_eid));
                } else if !self.use_doorkeeper {
                    break;
                }
            }
        }
        if cands.is_empty() {
            return;
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(self.max_swaps_per_step);

        let entries: Vec<(usize, usize, usize, usize)> = cands
            .into_iter()
            .map(|(_gain, layer, victim_slot, old_eid, new_eid)| (layer, victim_slot, old_eid, new_eid))
            .collect();
        self.enqueue_stage1_entries(&entries, active_elastic_count, alloc_swap_ram_slot, free_swap_ram_slot);
    }

    /// Reconstruct current per-tile cold expert IDs `[u16; STAGE_TILE_EXPERTS]` from CPU mirror `cold_loc`.
    pub fn layer_cold_tiles(
        &self,
        layer_id: usize,
        out: &mut Vec<[u16; STAGE_TILE_EXPERTS]>,
    ) -> bool {
        out.clear();
        let Some(st) = self.layers.get(layer_id) else {
            return false;
        };
        let Some(td) = st.tiles else {
            return false;
        };
        let nt = (td.num_tiles as usize).min(32);
        let ts = (td.tile_size as usize).min(STAGE_TILE_EXPERTS);
        if nt == 0 || ts == 0 {
            return false;
        }
        let mut tiles = vec![[u16::MAX; STAGE_TILE_EXPERTS]; nt];
        let mut any = vec![false; nt];
        let layer_off = (layer_id * self.num_experts) as u16;
        for (eid, &(t, pos)) in st.cold_loc.iter().enumerate() {
            let ti = t as usize;
            let pi = pos as usize;
            if ti < nt && pi < ts {
                tiles[ti][pi] = layer_off + (eid as u16);
                any[ti] = true;
            }
        }
        // Experts in Stage 1 (non-exclusive) / Stage 2a (`vram_exclusive`) have already been evicted
        // from `hot_slot_map` (`-1`) and written to `tile_eids[sp_t, sp_p]` while `st.cold_loc`
        // updates only in Stage 3; include them so prefill never drops in-flight evicted experts.
        for item in self.evicted_queue.iter().chain(self.dma_queue.iter()) {
            if item.layer == layer_id && !item.is_elastic && item.old_eid < self.num_experts {
                if let Some((sp_t, sp_p)) = item.spare {
                    let ti = sp_t as usize;
                    let pi = sp_p as usize;
                    if ti < nt && pi < ts {
                        tiles[ti][pi] = layer_off + (item.old_eid as u16);
                        any[ti] = true;
                    }
                }
            }
        }
        for ti in 0..nt {
            if any[ti] {
                out.push(tiles[ti]);
            }
        }
        !out.is_empty()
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
pub struct StageDmaEngine {
    geom: MoeGeometry,
    slab_stride: usize,
    num_slabs: usize,
    _lib: *mut c_void,
    _ctx: *mut c_void,
    stream: *mut c_void,
    tile_events: [*mut c_void; MAX_STAGE_RING_BUFS],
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
    /// Pinned 16 KiB tail slice of `raw_ptr` for `cuMemcpyDtoHAsync` in `fetch_layer_tiles`.
    tile_read_buf: *mut i32,
    /// Cached global expert IDs sitting pre-repacked in Socket-0 pinned `slab[0..num_slabs]`.
    cached_ids: [[u16; STAGE_TILE_EXPERTS]; MAX_STAGE_CACHE_SLABS],
    cached_valid: [bool; MAX_STAGE_CACHE_SLABS],
    active_cache_fmt: Option<ExpertFormat>,
    next_evict: usize,
    /// Fallback learned per-layer cold tiles (populated automatically on Chunk 0 if `layer_tiles` isn't published yet).
    recorded_layer_tiles: Vec<Vec<[u16; STAGE_TILE_EXPERTS]>>,
    /// True once `update_layer_tiles_from_swapper` populated authoritative CPU tiles for that layer.
    cpu_tiles_authoritative: Vec<bool>,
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
    chunk_aborts: u64,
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
        Self::init_with_max_slab_on_nodes(geom, max_tile_slab_bytes, explicit_ctx, dev_ptr_hint, None)
    }

    pub fn init_with_max_slab_on_nodes(
        geom: MoeGeometry,
        max_tile_slab_bytes: usize,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        numa_nodes: Option<&[usize]>,
    ) -> Result<Self, String> {
        let slab_stride = (max_tile_slab_bytes + 4095) & !4095;
        // Keep 12 slabs for <= 640 MiB/slab (DS4.1 573.75 MiB), and allocate ~5.25 GiB interleaved across 7 NUMA
        // nodes (`0xEF`, <= 0.75 GiB/node!) for mixed-format pools (5 slabs of 1.00 GiB MXFP8 = 9 slabs of 596 MiB NVFP4;
        // combined with 5 GPU ring buffers = 14 >= 12 NVFP4 tiles, covering 100% of every NVFP4 layer!).
        let num_slabs = if slab_stride <= 640 * 1024 * 1024 {
            MAX_STAGE_CACHE_SLABS
        } else {
            ((5376usize << 20) / slab_stride).clamp(4, MAX_STAGE_CACHE_SLABS)
        };
        let raw_len = (slab_stride * num_slabs
            + PINNED_READ_SCRATCH_BYTES
            + (2 * 1024 * 1024 - 1))
            & !(2 * 1024 * 1024 - 1);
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
                let _ = cu_stream_destroy(stream);
                return Err(format!("mmap({raw_len}) failed"));
            }
            // Interleave across Socket-0 Nodes 1..3 (mask 0x0E, 9 DDR5 channels = ~174 GB/s local to GPU
            // PCIe 5.0 Root Complex -> 57.5 GB/s uncontended DMA, zero cross-socket xGMI hops, while keeping
            // Node 0 completely free for CUDA driver pinned pages!).
            let n_nodes = crate::numa::detect_numa_nodes_count();
            let nodemask: libc::c_ulong = crate::numa::resolve_interleave_mask(
                crate::numa::InterleavePurpose::StageDmaSlab { raw_len },
                n_nodes,
                numa_nodes,
            ) as libc::c_ulong;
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
            // Fault pages with interleaved policy before pinning with CUDA driver!
            if libc::madvise(raw, raw_len, 23) != 0 {
                let p = raw as *mut u8;
                for off in (0..raw_len).step_by(4096) {
                    std::ptr::write_volatile(p.add(off), 0);
                }
            }
            let rc = cu_mem_host_register(raw, raw_len, CU_MEMHOSTREGISTER_PORTABLE);
            if rc != CUDA_SUCCESS {
                libc::munmap(raw, raw_len);
                let _ = cu_stream_destroy(stream);
                return Err(format!("cuMemHostRegister({raw_len}) failed: rc={rc}"));
            }
            eprintln!(
                "[xflare-stage-dma] Activated v2 Zero-Contention Layer-Ahead DMA Engine (ctx={}, nodemask=0x{:x}, {} slabs = {:.1} MiB pinned)",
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
                tile_read_buf: (raw as *mut u8).add(raw_len - PINNED_READ_SCRATCH_BYTES) as *mut i32,
                cached_ids: [[u16::MAX; STAGE_TILE_EXPERTS]; MAX_STAGE_CACHE_SLABS],
                cached_valid: [false; MAX_STAGE_CACHE_SLABS],
                active_cache_fmt: None,
                next_evict: 0,
                recorded_layer_tiles: vec![Vec::new(); MAX_HOT_LAYERS],
                cpu_tiles_authoritative: vec![false; MAX_HOT_LAYERS],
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
                chunk_aborts: 0,
            })
        }
    }

    #[inline(always)]
    fn ensure_cache_format(&mut self, fmt: ExpertFormat) {
        if self.active_cache_fmt != Some(fmt) {
            let layout = StageSlabLayout::for_format(self.geom, fmt, STAGE_TILE_EXPERTS);
            let stride = (layout.slab_bytes + 4095) & !4095;
            let usable = self.raw_len.saturating_sub(PINNED_READ_SCRATCH_BYTES);
            if stride > 0 && stride <= usable {
                self.slab_stride = stride;
                self.num_slabs = (usable / stride).clamp(1, MAX_STAGE_CACHE_SLABS);
            }
            self.cached_valid = [false; MAX_STAGE_CACHE_SLABS];
            self.next_evict = 0;
            self.active_cache_fmt = Some(fmt);
        }
    }

    #[inline(always)]
    fn slab_ptr(&self, idx: usize) -> *mut u8 {
        unsafe { self.raw_ptr.add((idx % self.num_slabs) * self.slab_stride) }
    }

    #[inline(always)]
    fn find_cached_slab(&self, ids: &[u16; STAGE_TILE_EXPERTS]) -> Option<usize> {
        for s in 0..self.num_slabs {
            if self.cached_valid[s] && self.cached_ids[s] == *ids {
                return Some(s);
            }
        }
        None
    }

    /// Sync authoritative cold-tile layout for `layer_id` from CPU swapper without touching GPU D2H.
    pub fn update_layer_tiles_from_swapper(&mut self, layer_id: usize, swapper: &DynamicHotSwapper) {
        if layer_id < self.recorded_layer_tiles.len() {
            let mut buf = Vec::new();
            if swapper.layer_cold_tiles(layer_id, &mut buf) {
                self.recorded_layer_tiles[layer_id] = buf;
                if layer_id < self.cpu_tiles_authoritative.len() {
                    self.cpu_tiles_authoritative[layer_id] = true;
                }
            }
        }
    }

    fn record_tile(&mut self, layer_id: usize, ids: &[u16; STAGE_TILE_EXPERTS]) {
        if layer_id >= self.recorded_layer_tiles.len() {
            return;
        }
        if layer_id < self.cpu_tiles_authoritative.len() && self.cpu_tiles_authoritative[layer_id] {
            return;
        }
        let v = &mut self.recorded_layer_tiles[layer_id];
        if !v.iter().any(|x| x == ids) && v.len() < 32 {
            v.push(*ids);
        }
    }

    fn fetch_layer_tiles(
        &self,
        layer_id: usize,
        layer_tiles: &[LayerTileDesc; MAX_HOT_LAYERS],
        num_experts: usize,
        allow_gpu_d2h: bool,
        out: &mut Vec<[u16; STAGE_TILE_EXPERTS]>,
    ) {
        out.clear();
        if layer_id < self.recorded_layer_tiles.len() && !self.recorded_layer_tiles[layer_id].is_empty() {
            out.extend_from_slice(&self.recorded_layer_tiles[layer_id]);
            return;
        }
        if !allow_gpu_d2h {
            return;
        }
        if layer_id < MAX_HOT_LAYERS {
            let td = layer_tiles[layer_id];
            if td.initialized != 0 && td.tile_eids_ptr != 0 && td.num_tiles > 0 {
                let nt = (td.num_tiles as usize).min(32);
                let stride = td.tile_size as usize;
                let ts = stride.min(STAGE_TILE_EXPERTS);
                let total_elems = nt.saturating_mul(stride);
                if total_elems > 0 && total_elems <= PINNED_READ_SCRATCH_ELEMS {
                    let rc = unsafe {
                        let mut r = (self.cu_memcpy_dtoh_async)(
                            self.tile_read_buf as *mut c_void,
                            td.tile_eids_ptr,
                            total_elems * std::mem::size_of::<i32>(),
                            self.stream,
                        );
                        if r == CUDA_SUCCESS {
                            loop {
                                let q = (self.cu_stream_query)(self.stream);
                                if q == CUDA_SUCCESS {
                                    break;
                                }
                                if q != CUDA_ERROR_NOT_READY {
                                    r = q;
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        r
                    };
                    if rc == CUDA_SUCCESS {
                        let flat = unsafe { std::slice::from_raw_parts(self.tile_read_buf, total_elems) };
                        let layer_off = (layer_id * num_experts) as u16;
                        for t in 0..nt {
                            let mut tile = [u16::MAX; STAGE_TILE_EXPERTS];
                            let mut any = false;
                            for pos in 0..ts {
                                let ce = flat[t * stride + pos];
                                if ce >= 0 && (ce as usize) < num_experts {
                                    tile[pos] = layer_off + ce as u16;
                                    any = true;
                                }
                            }
                            if any {
                                out.push(tile);
                            }
                        }
                        if !out.is_empty() {
                            return;
                        }
                    }
                }
            }
        }
        if layer_id < self.recorded_layer_tiles.len() {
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
        mut repack_slice: F,
        mut on_dma_wait_step: W,
        mut on_dma_ready: R,
    ) -> bool
    where
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
        W: FnMut() -> bool,
        R: FnMut(),
    {
        if dst.w1_ptr == 0 {
            return false;
        }
        self.ensure_cache_format(dst.fmt);
        let mut valid_slots = 0usize;
        for i in 0..STAGE_TILE_EXPERTS {
            if cur_ids[i] != u16::MAX {
                valid_slots = i + 1;
            }
        }
        if valid_slots == 0 {
            self.total_tiles += 1;
            on_dma_ready();
            return true;
        }
        self.trimmed_slots += (STAGE_TILE_EXPERTS - valid_slots) as u64;
        self.record_tile(layer_id, cur_ids);

        let src_slab = if let Some(hit) = self.find_cached_slab(cur_ids) {
            self.lookahead_hits += 1;
            hit
        } else {
            let s = self.next_evict % self.num_slabs;
            self.next_evict += 1;
            repack_slice(cur_ids, 0, valid_slots, self.slab_ptr(s));
            self.cached_ids[s] = *cur_ids;
            self.cached_valid[s] = true;
            s
        };

        let layout = StageSlabLayout::for_format(self.geom, dst.fmt, STAGE_TILE_EXPERTS);
        let te = layout.tile_experts;
        let b_w1 = (layout.w1_fp4_bytes / te) * valid_slots;
        let b_s1 = (layout.w1_bs_bytes / te) * valid_slots;
        let b_w2 = (layout.w2_fp4_bytes / te) * valid_slots;
        let b_s2 = (layout.w2_bs_bytes / te) * valid_slots;
        let src = self.slab_ptr(src_slab);
        let t_dma0 = std::time::Instant::now();
        let ok = unsafe {
            let rc1 = (self.cu_memcpy_htod_async)(
                dst.w1_ptr,
                src.add(layout.w1_fp4_off) as *const c_void,
                b_w1,
                self.stream,
            );
            let rc2 = (self.cu_memcpy_htod_async)(
                dst.s1_ptr,
                src.add(layout.w1_bs_off) as *const c_void,
                b_s1,
                self.stream,
            );
            let rc3 = (self.cu_memcpy_htod_async)(
                dst.w2_ptr,
                src.add(layout.w2_fp4_off) as *const c_void,
                b_w2,
                self.stream,
            );
            let rc4 = (self.cu_memcpy_htod_async)(
                dst.s2_ptr,
                src.add(layout.w2_bs_off) as *const c_void,
                b_s2,
                self.stream,
            );
            let mut res = rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS;
            if res && layout.g1_bytes > 0 && dst.g1_ptr != 0 && dst.g2_ptr != 0 {
                // Copy full `[2, STAGE_TILE_EXPERTS]` outer scales (256 B each -> both row 0 amax and row 1 denom!)
                let r5 = (self.cu_memcpy_htod_async)(
                    dst.g1_ptr,
                    src.add(layout.g1_off) as *const c_void,
                    layout.g1_bytes,
                    self.stream,
                );
                let r6 = (self.cu_memcpy_htod_async)(
                    dst.g2_ptr,
                    src.add(layout.g2_off) as *const c_void,
                    layout.g2_bytes,
                    self.stream,
                );
                res = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS;
            }
            res
        };
        if !ok {
            return false;
        }

        let mut signaled = false;
        if next_layer_hint.is_none() {
            if let Some(nids) = next_ids {
                if self.find_cached_slab(nids).is_none() {
                    let mut n_valid = 0usize;
                    for i in 0..STAGE_TILE_EXPERTS {
                        if nids[i] != u16::MAX {
                            n_valid = i + 1;
                        }
                    }
                    let mut nb = self.next_evict % self.num_slabs;
                    if nb == src_slab {
                        nb = (nb + 1) % self.num_slabs;
                    }
                    self.next_evict = nb + 1;
                    self.cached_valid[nb] = false;
                    let mut s0 = 0usize;
                    while s0 < n_valid {
                        if !signaled && unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS } {
                            on_dma_ready();
                            signaled = true;
                            self.early_signals += 1;
                        }
                        let s1 = (s0 + 8).min(n_valid);
                        repack_slice(nids, s0, s1, self.slab_ptr(nb));
                        s0 = s1;
                    }
                    self.cached_ids[nb] = *nids;
                    self.cached_valid[nb] = true;
                }
            }
        }

        if !signaled {
            let mut query_ok = true;
            unsafe {
                loop {
                    let q = (self.cu_stream_query)(self.stream);
                    if q == CUDA_SUCCESS {
                        break;
                    }
                    if q != CUDA_ERROR_NOT_READY {
                        query_ok = false;
                        break;
                    }
                    if !on_dma_wait_step() {
                        std::hint::spin_loop();
                    }
                }
            }
            if !query_ok {
                return false;
            }
            on_dma_ready();
        }
        let tile_dma_ns = t_dma0.elapsed().as_nanos() as u64;
        let tile_bytes = (b_w1 + b_s1 + b_w2 + b_s2 + layout.g1_bytes + layout.g2_bytes) as u64;
        self.chunk_dma_ns += tile_dma_ns;
        self.total_dma_ns += tile_dma_ns;
        self.chunk_bytes += tile_bytes;
        self.total_dma_bytes += tile_bytes;
        self.chunk_tiles += 1;
        self.total_tiles += 1;
        if self.chunk_tiles == 220
            || (matches!(next_layer_hint, Some(nl) if nl <= 3) && self.chunk_tiles >= 80)
        {
            let dma_ms = self.chunk_dma_ns as f64 / 1e6;
            let rep_ms = self.chunk_repack_ns as f64 / 1e6;
            let gb = self.chunk_bytes as f64 / 1e9;
            eprintln!(
                "[xflare-stage-dma chunk] tiles={} bytes={:.2}GB dma={:.1}ms ({:.2} GB/s) layer_ahead_repack={:.1}ms aborts={} total={}",
                self.chunk_tiles, gb, dma_ms, gb / (dma_ms * 1e-3).max(1e-6), rep_ms, self.chunk_aborts, self.total_tiles
            );
            self.chunk_dma_ns = 0;
            self.chunk_bytes = 0;
            self.chunk_tiles = 0;
            self.chunk_repack_ns = 0;
            self.chunk_aborts = 0;
        }

        if let Some(next_l) = next_layer_hint {
            if doorbell_seq.load(Ordering::Acquire) == last_seq {
                let t_rep0 = std::time::Instant::now();
                let mut next_tiles = Vec::with_capacity(self.num_slabs);
                self.fetch_layer_tiles(next_l, layer_tiles, num_experts, false, &mut next_tiles);
                if next_tiles.is_empty() {
                    if let Some(nids) = next_ids {
                        next_tiles.push(*nids);
                    }
                }
                'prepack: for (ti, tile) in next_tiles.iter().enumerate() {
                    if ti >= self.num_slabs {
                        break;
                    }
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
                    let dst_slab = ti % self.num_slabs;
                    self.cached_valid[dst_slab] = false;
                    let mut s0 = 0usize;
                    while s0 < n_valid {
                        if doorbell_seq.load(Ordering::Acquire) != last_seq {
                            self.chunk_aborts += 1;
                            break 'prepack;
                        }
                        let s1 = (s0 + 8).min(n_valid);
                        repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                        s0 = s1;
                    }
                    self.cached_ids[dst_slab] = *tile;
                    self.cached_valid[dst_slab] = true;
                    self.layer_ahead_repacks += 1;
                }
                self.chunk_repack_ns += t_rep0.elapsed().as_nanos() as u64;
            }
        }
        true
    }

    #[inline(always)]
    fn pick_repack_slab(
        &mut self,
        exclude_slab: Option<usize>,
        protected_tiles: &[[u16; STAGE_TILE_EXPERTS]],
    ) -> Option<usize> {
        for _ in 0..self.num_slabs {
            let cand = self.next_evict % self.num_slabs;
            self.next_evict += 1;
            if exclude_slab == Some(cand) {
                continue;
            }
            if self.cached_valid[cand] && protected_tiles.iter().any(|t| *t == self.cached_ids[cand]) {
                continue;
            }
            return Some(cand);
        }
        for cand in 0..self.num_slabs {
            if exclude_slab != Some(cand) {
                return Some(cand);
            }
        }
        None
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
    pub fn execute_prefetch_ring_v9<F, R>(
        &mut self,
        layer_id: usize,
        num_layers: usize,
        next_layer_fmt: ExpertFormat,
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
        F: FnMut(&[u16; STAGE_TILE_EXPERTS], usize, usize, *mut u8),
        R: FnMut(),
    {
        if ring_desc.initialized == 0 || ring_desc.num_bufs == 0 || prefetch_tiles.is_empty() {
            ring_desc.store_cpu_ready(ring_desc.total_tiles.max(1));
            on_dma_ready();
            return true;
        }
        let fmt = ExpertFormat::from_code(ring_desc.expert_format as u8);
        self.ensure_cache_format(fmt);
        let layout = StageSlabLayout::for_format(self.geom, fmt, STAGE_TILE_EXPERTS);
        let te = layout.tile_experts;
        let max_bufs = (ring_desc.num_bufs as usize).clamp(1, MAX_STAGE_RING_BUFS);
        let n_pref = prefetch_tiles.len().min(max_bufs);
        let req_total = ring_desc.total_tiles as usize;
        let mut cur_layer_tiles = Vec::with_capacity(16);
        if req_total > n_pref {
            // Fetch `cur_layer_tiles` ONCE before enqueuing H2D DMAs while `self.stream` is 100% idle!
            self.fetch_layer_tiles(layer_id, layer_tiles, num_experts, true, &mut cur_layer_tiles);
        }

        let t_dma0 = std::time::Instant::now();
        let mut in_flight_slabs = 0usize;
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
            self.record_tile(layer_id, cur_ids);

            let src_slab = if let Some(hit) = self.find_cached_slab(cur_ids) {
                self.lookahead_hits += 1;
                hit
            } else {
                if in_flight_slabs >= self.num_slabs {
                    while unsafe { (self.cu_stream_query)(self.stream) } != CUDA_SUCCESS {
                        poll_publish_pref!(b);
                        std::hint::spin_loop();
                    }
                    poll_publish_pref!(b);
                    in_flight_slabs = 0;
                }
                let s = self
                    .pick_repack_slab(None, &prefetch_tiles[..b])
                    .unwrap_or_else(|| {
                        let fb = self.next_evict % self.num_slabs;
                        self.next_evict += 1;
                        fb
                    });
                self.cached_valid[s] = false;
                let t_r0 = std::time::Instant::now();
                let mut s0 = 0usize;
                while s0 < valid_slots {
                    poll_publish_pref!(b);
                    let s1 = (s0 + 8).min(valid_slots);
                    repack_slice(cur_ids, s0, s1, self.slab_ptr(s));
                    s0 = s1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
                self.cached_ids[s] = *cur_ids;
                self.cached_valid[s] = true;
                in_flight_slabs += 1;
                s
            };

            let b_w1 = (layout.w1_fp4_bytes / te) * valid_slots;
            let b_s1 = (layout.w1_bs_bytes / te) * valid_slots;
            let b_w2 = (layout.w2_fp4_bytes / te) * valid_slots;
            let b_s2 = (layout.w2_bs_bytes / te) * valid_slots;
            let src = self.slab_ptr(src_slab);
            let ok = unsafe {
                let rc1 = (self.cu_memcpy_htod_async)(dst.w1_ptr, src.add(layout.w1_fp4_off) as *const c_void, b_w1, self.stream);
                let rc2 = (self.cu_memcpy_htod_async)(dst.s1_ptr, src.add(layout.w1_bs_off) as *const c_void, b_s1, self.stream);
                let rc3 = (self.cu_memcpy_htod_async)(dst.w2_ptr, src.add(layout.w2_fp4_off) as *const c_void, b_w2, self.stream);
                let rc4 = (self.cu_memcpy_htod_async)(dst.s2_ptr, src.add(layout.w2_bs_off) as *const c_void, b_s2, self.stream);
                let mut res = rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS;
                if res && layout.g1_bytes > 0 && dst.g1_ptr != 0 && dst.g2_ptr != 0 {
                    let r5 = (self.cu_memcpy_htod_async)(dst.g1_ptr, src.add(layout.g1_off) as *const c_void, layout.g1_bytes, self.stream);
                    let r6 = (self.cu_memcpy_htod_async)(dst.g2_ptr, src.add(layout.g2_off) as *const c_void, layout.g2_bytes, self.stream);
                    res = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS;
                }
                if res {
                    res = (self.cu_event_record)(self.tile_events[b], self.stream) == CUDA_SUCCESS;
                }
                res
            };
            if !ok {
                return false;
            }
            pref_recorded[b] = true;
            poll_publish_pref!(b + 1);
            let tb = (b_w1 + b_s1 + b_w2 + b_s2 + layout.g1_bytes + layout.g2_bytes) as u64;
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
            on_dma_ready();
            // Legacy mode: pre-repack remaining tiles of `layer_id` while GPU is in Phase A Attention
            if doorbell_seq.load(Ordering::Acquire) == last_seq {
                let t_rep0 = std::time::Instant::now();
                self.fetch_layer_tiles(layer_id, layer_tiles, num_experts, true, &mut cur_layer_tiles);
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
                        let dst_slab = self.next_evict % self.num_slabs;
                        self.next_evict += 1;
                        self.cached_valid[dst_slab] = false;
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
                        self.cached_ids[dst_slab] = *tile;
                        self.cached_valid[dst_slab] = true;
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

        // 1. Pre-repack `cur_layer_tiles[n_pref ..]` IMMEDIATELY behind in-flight `Tiles 0..n_pref-1` PCIe DMAs,
        //    polling `poll_publish_pref!(n_pref)` after every 8-expert slice so Tile 0 (`~11 ms`) is published to GPU
        //    before Phase-A Attention (`~30 ms`) even finishes!
        let first_need = if n_pref >= max_bufs { (n_pref - max_bufs + 1) as u32 } else { 0 };
        if first_need == 0 || ring_desc.load_gpu_consumed() < first_need {
            let free_repack_slabs = self.num_slabs.saturating_sub(in_flight_slabs);
            let pre_end = (n_pref + free_repack_slabs).min(tot_t);
            if pre_end > n_pref {
                let t_rep0 = std::time::Instant::now();
                'prepack_stream: for look_t in n_pref..pre_end {
                    poll_publish_pref!(n_pref);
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
                    // Protect in-flight `prefetch_tiles[published_pref..n_pref]` AND already-prepacked `n_pref..look_t`!
                    let mut prot: Vec<[u16; STAGE_TILE_EXPERTS]> =
                        Vec::with_capacity((n_pref - published_pref) + (look_t - n_pref));
                    prot.extend_from_slice(&prefetch_tiles[published_pref..n_pref]);
                    prot.extend_from_slice(&cur_layer_tiles[n_pref..look_t]);
                    let Some(dst_slab) = self.pick_repack_slab(None, &prot) else {
                        break 'prepack_stream;
                    };
                    if self.cached_valid[dst_slab] && prot.iter().any(|t| *t == self.cached_ids[dst_slab]) {
                        break 'prepack_stream;
                    }
                    self.cached_valid[dst_slab] = false;
                    let mut s0 = 0usize;
                    while s0 < n_valid {
                        poll_publish_pref!(n_pref);
                        if first_need > 0 && ring_desc.load_gpu_consumed() >= first_need {
                            break 'prepack_stream;
                        }
                        let s1 = (s0 + 8).min(n_valid);
                        repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                        s0 = s1;
                    }
                    self.cached_ids[dst_slab] = *tile;
                    self.cached_valid[dst_slab] = true;
                    self.layer_ahead_repacks += 1;
                }
                let rep_dt = t_rep0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
            }
        }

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

        // 2. Stream remaining tiles `n_pref .. tot_t` back-to-back into `ring_buf[nxt_t % max_bufs]`!
        for nxt_t in n_pref..tot_t {
            let need_consumed = if nxt_t >= max_bufs { (nxt_t - max_bufs + 1) as u32 } else { 0 };
            // Use any wait window before `gpu_consumed >= need_consumed` to pre-repack uncached future tiles!
            let wait_cap = (nxt_t + self.num_slabs).min(tot_t);
            'wait_repack: for look_t in nxt_t..wait_cap {
                if ring_desc.load_gpu_consumed() >= need_consumed {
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
                let Some(ev_slab) = self.pick_repack_slab(None, &cur_layer_tiles[nxt_t..look_t]) else {
                    break 'wait_repack;
                };
                if self.cached_valid[ev_slab] && cur_layer_tiles[nxt_t..look_t].iter().any(|t| *t == self.cached_ids[ev_slab]) {
                    break 'wait_repack;
                }
                self.cached_valid[ev_slab] = false;
                let t_r0 = std::time::Instant::now();
                let mut s0 = 0usize;
                while s0 < n_valid {
                    if look_t > nxt_t && ring_desc.load_gpu_consumed() >= need_consumed {
                        break 'wait_repack;
                    }
                    let s1 = (s0 + 8).min(n_valid);
                    repack_slice(tile, s0, s1, self.slab_ptr(ev_slab));
                    s0 = s1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
                self.cached_ids[ev_slab] = *tile;
                self.cached_valid[ev_slab] = true;
                self.layer_ahead_repacks += 1;
            }
            while ring_desc.load_gpu_consumed() < need_consumed {
                if abort_flag.load(Ordering::Acquire) != 0 {
                    return false;
                }
                std::hint::spin_loop();
            }

            let cur_ids = &cur_layer_tiles[nxt_t];
            let dst_buf = nxt_t % max_bufs;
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
                self.total_tiles += 1;
                ring_desc.store_cpu_ready((nxt_t + 1) as u32);
                continue;
            }
            self.trimmed_slots += (STAGE_TILE_EXPERTS - valid_slots) as u64;
            self.record_tile(layer_id, cur_ids);

            let t_tile0 = std::time::Instant::now();
            let fut_end = (nxt_t + self.num_slabs).min(tot_t);
            let src_slab = if let Some(hit) = self.find_cached_slab(cur_ids) {
                self.lookahead_hits += 1;
                hit
            } else {
                let s = self
                    .pick_repack_slab(None, &cur_layer_tiles[(nxt_t + 1)..fut_end])
                    .unwrap_or(self.next_evict % self.num_slabs);
                self.cached_valid[s] = false;
                repack_slice(cur_ids, 0, valid_slots, self.slab_ptr(s));
                self.cached_ids[s] = *cur_ids;
                self.cached_valid[s] = true;
                s
            };

            let b_w1 = (layout.w1_fp4_bytes / te) * valid_slots;
            let b_s1 = (layout.w1_bs_bytes / te) * valid_slots;
            let b_w2 = (layout.w2_fp4_bytes / te) * valid_slots;
            let b_s2 = (layout.w2_bs_bytes / te) * valid_slots;
            let src = self.slab_ptr(src_slab);
            let ok = unsafe {
                let rc1 = (self.cu_memcpy_htod_async)(dst.w1_ptr, src.add(layout.w1_fp4_off) as *const c_void, b_w1, self.stream);
                let rc2 = (self.cu_memcpy_htod_async)(dst.s1_ptr, src.add(layout.w1_bs_off) as *const c_void, b_s1, self.stream);
                let rc3 = (self.cu_memcpy_htod_async)(dst.w2_ptr, src.add(layout.w2_fp4_off) as *const c_void, b_w2, self.stream);
                let rc4 = (self.cu_memcpy_htod_async)(dst.s2_ptr, src.add(layout.w2_bs_off) as *const c_void, b_s2, self.stream);
                let mut res = rc1 == CUDA_SUCCESS && rc2 == CUDA_SUCCESS && rc3 == CUDA_SUCCESS && rc4 == CUDA_SUCCESS;
                if res && layout.g1_bytes > 0 && dst.g1_ptr != 0 && dst.g2_ptr != 0 {
                    let r5 = (self.cu_memcpy_htod_async)(dst.g1_ptr, src.add(layout.g1_off) as *const c_void, layout.g1_bytes, self.stream);
                    let r6 = (self.cu_memcpy_htod_async)(dst.g2_ptr, src.add(layout.g2_off) as *const c_void, layout.g2_bytes, self.stream);
                    res = r5 == CUDA_SUCCESS && r6 == CUDA_SUCCESS;
                }
                res
            };
            if !ok {
                return false;
            }

            // Overlap CPU repack of uncached future tiles `(nxt_t + 1) .. fut_cap` behind in-flight H2D DMA!
            let fut_cap = (nxt_t + self.num_slabs).min(tot_t);
            'dma_repack: for look_t in (nxt_t + 1)..fut_cap {
                if unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS } {
                    break 'dma_repack;
                }
                let ft = &cur_layer_tiles[look_t];
                if self.find_cached_slab(ft).is_some() {
                    continue;
                }
                let mut n_valid = 0usize;
                for i in 0..STAGE_TILE_EXPERTS {
                    if ft[i] != u16::MAX {
                        n_valid = i + 1;
                    }
                }
                if n_valid == 0 {
                    continue;
                }
                let Some(ev_slab) = self.pick_repack_slab(Some(src_slab), &cur_layer_tiles[(nxt_t + 1)..look_t]) else {
                    break 'dma_repack;
                };
                if self.cached_valid[ev_slab] && cur_layer_tiles[(nxt_t + 1)..look_t].iter().any(|t| *t == self.cached_ids[ev_slab]) {
                    break 'dma_repack;
                }
                self.cached_valid[ev_slab] = false;
                let t_r0 = std::time::Instant::now();
                let mut s0 = 0usize;
                while s0 < n_valid {
                    if unsafe { (self.cu_stream_query)(self.stream) == CUDA_SUCCESS } {
                        // Finish current tile quickly or yield? Finish `ev_slab` (< 2 ms) so slab stays valid!
                    }
                    let s1 = (s0 + 8).min(n_valid);
                    repack_slice(ft, s0, s1, self.slab_ptr(ev_slab));
                    s0 = s1;
                }
                let rep_dt = t_r0.elapsed().as_nanos() as u64;
                self.chunk_repack_ns += rep_dt;
                self.total_repack_ns += rep_dt;
                self.cached_ids[ev_slab] = *ft;
                self.cached_valid[ev_slab] = true;
                self.layer_ahead_repacks += 1;
            }

            unsafe {
                while (self.cu_stream_query)(self.stream) != CUDA_SUCCESS {
                    if abort_flag.load(Ordering::Acquire) != 0 {
                        return false;
                    }
                    std::hint::spin_loop();
                }
            }
            ring_desc.store_cpu_ready((nxt_t + 1) as u32);
            let tile_dt = t_tile0.elapsed().as_nanos() as u64;
            self.chunk_dma_ns += tile_dt;
            self.total_dma_ns += tile_dt;
            let tb = (b_w1 + b_s1 + b_w2 + b_s2 + layout.g1_bytes + layout.g2_bytes) as u64;
            self.chunk_bytes += tb;
            self.total_dma_bytes += tb;
            self.chunk_tiles += 1;
            self.total_tiles += 1;
        }

        if req_total > tot_t {
            ring_desc.store_cpu_ready(req_total as u32);
        }
        on_dma_ready();

        // 3. Post-DMA Next-Layer Lookahead (`~45 ms` free CPU window while GPU computes last `K_ring` tiles + Phase C!):
        //    `self.stream` is 100% idle (`CUDA_SUCCESS`), so pre-repacking `Tiles 0..K_ring` of `next_l` (even across
        //    format boundaries like NVFP4 L39 -> MXFP8 L40 or MXFP8 L47 -> NVFP4 L0!) gives 100% slab hits on `next_l`!
        if num_layers > 1 && doorbell_seq.load(Ordering::Acquire) == last_seq {
            let next_l = (layer_id + 1) % num_layers;
            let mut next_tiles = Vec::with_capacity(16);
            self.fetch_layer_tiles(next_l, layer_tiles, num_experts, true, &mut next_tiles);
            if !next_tiles.is_empty() {
                let t_rep0 = std::time::Instant::now();
                self.ensure_cache_format(next_layer_fmt);
                let next_cap = max_bufs.min(self.num_slabs).min(next_tiles.len());
                'prepack_next: for idx in 0..next_cap {
                    if doorbell_seq.load(Ordering::Acquire) != last_seq {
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
                    let Some(dst_slab) = self.pick_repack_slab(None, &next_tiles[..idx]) else {
                        break 'prepack_next;
                    };
                    self.cached_valid[dst_slab] = false;
                    let mut s0 = 0usize;
                    while s0 < n_valid {
                        if doorbell_seq.load(Ordering::Acquire) != last_seq {
                            self.chunk_aborts += 1;
                            break 'prepack_next;
                        }
                        let s1 = (s0 + 8).min(n_valid);
                        repack_slice(tile, s0, s1, self.slab_ptr(dst_slab));
                        s0 = s1;
                    }
                    self.cached_ids[dst_slab] = *tile;
                    self.cached_valid[dst_slab] = true;
                    self.layer_ahead_repacks += 1;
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
        unsafe {
            for ev in self.tile_events.iter() {
                if !ev.is_null() {
                    let _ = (self.cu_event_destroy)(*ev);
                }
            }
            let _ = (self.cu_stream_destroy)(self.stream);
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
        Self::init_on_nodes(geom, explicit_ctx, dev_ptr_hint, None)
    }

    pub fn init_on_nodes(
        geom: MoeGeometry,
        explicit_ctx: usize,
        dev_ptr_hint: u64,
        numa_nodes: Option<&[usize]>,
    ) -> Result<Self, String> {
        let hidden = geom.hidden;
        let x_bytes = CPUSHARE_MAX_TOKENS * hidden * std::mem::size_of::<u16>();
        let out_bytes = CPUSHARE_MAX_TOKENS * hidden * std::mem::size_of::<u16>();
        let ids_bytes = CPUSHARE_MAX_TOKENS * CPUSHARE_MAX_TOPK * std::mem::size_of::<i32>();
        let w_bytes = CPUSHARE_MAX_TOKENS * CPUSHARE_MAX_TOPK * std::mem::size_of::<f32>();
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
            let n_nodes = crate::numa::detect_numa_nodes_count();
            let nodemask: libc::c_ulong = crate::numa::resolve_interleave_mask(
                crate::numa::InterleavePurpose::CpuShareSlab,
                n_nodes,
                numa_nodes,
            ) as libc::c_ulong;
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
                "[xflare-cpushare] Activated v2.3 Zero-VRAM Cooperative Prefill CPU-Share (ctx={}, MPOL_INTERLEAVE 0x{:x}, {:.1} MiB pinned, micro_slice={} tok)",
                if native_ctx { "helios-native" } else { "primary-fallback" },
                nodemask,
                raw_len as f64 / (1024.0 * 1024.0),
                CPUSHARE_MICRO_TOKENS,
            );
            Ok(Self {
                hidden,
                num_experts: geom.num_experts,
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
                tok_to_compact: vec![-1i32; CPUSHARE_MAX_TOKENS],
                compact_to_orig: Vec::with_capacity(CPUSHARE_MAX_TOKENS),
                compact_written: Vec::with_capacity(CPUSHARE_MAX_TOKENS),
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

        let n_tok = (desc.num_tokens as usize).min(CPUSHARE_MAX_TOKENS);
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
                    while (self.cu_stream_query)(self.d2h_stream) != CUDA_SUCCESS {
                        std::hint::spin_loop();
                    }
                    true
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
            while (self.cu_stream_query)(self.h2d_stream) != CUDA_SUCCESS {
                std::hint::spin_loop();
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




#[cfg(test)]
mod tests {
    use super::*;
    use crate::lockstep_swap::{LayerObservation, LockstepSwapConfig, LockstepSwapCoordinator};
    use crate::GatedAct;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::thread;

    struct HostRankTables {
        hot_slot_map: Vec<i32>,
        w1: Vec<u8>,
        s1: Vec<u8>,
        g1: Vec<u8>,
        w2: Vec<u8>,
        s2: Vec<u8>,
        g2: Vec<u8>,
        tile_eids: Vec<i32>,
        tile_maps: Vec<i32>,
        num_experts: usize,
        hot_slots: usize,
        num_tiles: usize,
        tile_size: usize,
    }

    // Host buffers live exclusively inside the per-rank test thread while raw pointers are passed via HotLayerPlanes/LayerTileDesc.
    unsafe impl Send for HostRankTables {}

    impl HostRankTables {
        fn new(
            geom: MoeGeometry,
            fmt: ExpertFormat,
            num_experts: usize,
            hot_eids: &[usize],
            cold_tiles: &[Vec<i32>],
        ) -> Self {
            let hot_slots = hot_eids.len();
            let layout = StageSlabLayout::for_format(geom, fmt, hot_slots);
            let tile_size = cold_tiles[0].len();
            let num_tiles = cold_tiles.len();
            let mut hot_slot_map = vec![-1i32; num_experts];
            for (slot, &eid) in hot_eids.iter().enumerate() {
                hot_slot_map[eid] = slot as i32;
            }
            let mut tile_eids = Vec::with_capacity(num_tiles * tile_size);
            let mut tile_maps = vec![-1i32; num_tiles * num_experts];
            for (t, tile) in cold_tiles.iter().enumerate() {
                assert_eq!(tile.len(), tile_size);
                for (pos, &ce) in tile.iter().enumerate() {
                    tile_eids.push(ce);
                    if ce >= 0 {
                        tile_maps[t * num_experts + (ce as usize)] = pos as i32;
                    }
                }
            }
            Self {
                hot_slot_map,
                w1: vec![0u8; layout.w1_fp4_bytes.max(64)],
                s1: vec![0u8; layout.w1_bs_bytes.max(64)],
                g1: vec![0u8; layout.g1_bytes.max(64)],
                w2: vec![0u8; layout.w2_fp4_bytes.max(64)],
                s2: vec![0u8; layout.w2_bs_bytes.max(64)],
                g2: vec![0u8; layout.g2_bytes.max(64)],
                tile_eids,
                tile_maps,
                num_experts,
                hot_slots,
                num_tiles,
                tile_size,
            }
        }

        fn descriptors(&self) -> (HotLayerPlanes, LayerTileDesc) {
            let desc = HotLayerPlanes {
                hot_slot_map_ptr: self.hot_slot_map.as_ptr() as u64,
                w1_ptr: self.w1.as_ptr() as u64,
                s1_ptr: self.s1.as_ptr() as u64,
                g1_ptr: self.g1.as_ptr() as u64,
                w2_ptr: self.w2.as_ptr() as u64,
                s2_ptr: self.s2.as_ptr() as u64,
                g2_ptr: self.g2.as_ptr() as u64,
                hot_slots: self.hot_slots as u32,
                num_experts: self.num_experts as u32,
                fmt: ExpertFormat::Mxfp4Block32,
            };
            let tiles = LayerTileDesc {
                tile_eids_ptr: self.tile_eids.as_ptr() as u64,
                tile_maps_ptr: self.tile_maps.as_ptr() as u64,
                num_tiles: self.num_tiles as u32,
                tile_size: self.tile_size as u32,
                initialized: 1,
                _pad: 0,
            };
            (desc, tiles)
        }

        /// Assert strict cold-tile consistency (no duplicate expert across tiles, `tile_maps` exact inverse of `tile_eids`)
        /// and disjointness between resident hot experts and cold tiles at every intermediate state.
        fn assert_valid_state(&self, allow_in_flight_evict: bool) {
            let mut hot_seen = vec![false; self.num_experts];
            let mut slot_owners = vec![0usize; self.hot_slots];
            for e in 0..self.num_experts {
                let s = self.hot_slot_map[e];
                if s >= 0 {
                    let su = s as usize;
                    assert!(su < self.hot_slots);
                    slot_owners[su] += 1;
                    assert_eq!(slot_owners[su], 1, "slot {su} has multiple owners");
                    hot_seen[e] = true;
                }
            }

            let mut cold_seen = vec![false; self.num_experts];
            for t in 0..self.num_tiles {
                for pos in 0..self.tile_size {
                    let ce = self.tile_eids[t * self.tile_size + pos];
                    if ce >= 0 {
                        let eu = ce as usize;
                        assert!(eu < self.num_experts);
                        assert!(!cold_seen[eu], "duplicate cold expert {eu}");
                        cold_seen[eu] = true;
                        assert_eq!(
                            self.tile_maps[t * self.num_experts + eu],
                            pos as i32,
                            "tile_maps mismatch at tile={t} pos={pos} eid={eu}"
                        );
                    }
                }
                for e in 0..self.num_experts {
                    let p = self.tile_maps[t * self.num_experts + e];
                    if p >= 0 {
                        assert_eq!(
                            self.tile_eids[t * self.tile_size + (p as usize)],
                            e as i32,
                            "dangling tile_maps entry at tile={t} eid={e}"
                        );
                    }
                }
            }

            for e in 0..self.num_experts {
                if !allow_in_flight_evict {
                    assert!(
                        hot_seen[e] ^ cold_seen[e],
                        "bijection violated for eid={e}: hot={} cold={}",
                        hot_seen[e],
                        cold_seen[e]
                    );
                } else {
                    assert!(!(hot_seen[e] && cold_seen[e]), "eid={e} in both hot and cold");
                    assert!(hot_seen[e] || cold_seen[e], "eid={e} missing from both hot and cold");
                }
            }
        }
    }

    #[test]
    fn test_dual_rank_cold_tile_symmetry_and_bijection_under_asymmetric_aborts() {
        let geom = MoeGeometry {
            hidden: 256,
            inter: 128,
            num_experts: 12,
            act: GatedAct::SiTU {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        };
        let num_layers = 1usize;
        let num_experts = 12usize;
        let hot_eids = vec![0usize, 1, 2, 3];
        // 8 cold experts + 4 spare `-1` slots across 3 tiles of size 4.
        let cold_tiles = vec![
            vec![4, 5, -1, 6],
            vec![7, -1, 8, 9],
            vec![10, 11, -1, -1],
        ];

        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(
            2,
            num_layers,
            num_experts,
            hot_eids.len(),
            2,
        );
        cfg.use_doorkeeper = false;
        cfg.min_strikes = 1;
        cfg.swap_ratio = 1.05;
        cfg.swap_bias = 0.05;
        cfg.swap_cooldown = 0;
        let coord = LockstepSwapCoordinator::new(
            cfg,
            vec![hot_eids.iter().map(|&x| x as u16).collect()],
        )
        .unwrap();

        struct CancelOnDrop<'a>(&'a LockstepSwapCoordinator);
        impl Drop for CancelOnDrop<'_> {
            fn drop(&mut self) {
                if thread::panicking() {
                    self.0.cancel();
                }
            }
        }

        let run_rank = |rank: usize, force_aborts: bool| {
            let _cancel_guard = CancelOnDrop(&coord);
            let tbl = HostRankTables::new(geom, ExpertFormat::Mxfp4Block32, num_experts, &hot_eids, &cold_tiles);
            let (desc, tile) = tbl.descriptors();
            let single_slab = StageSlabLayout::for_format(geom, ExpertFormat::Mxfp4Block32, 1).slab_bytes;
            let mut sw = DynamicHotSwapper::new(geom, num_layers, num_experts, 0, single_slab);
            sw.max_swaps_per_step = 4;
            sw.max_per_layer = 2;
            sw.set_vram_exclusive(true);
            sw.driver = Some(CudaDriver::new_host_mock_for_test(single_slab));

            let empty_hit_mask = [0u32; MAX_HOT_SLOTS_TRACKED];
            sw.observe_layer_planes(0, desc, &tile, true, &empty_hit_mask, &[4, 5]);
            // Confirm sorted deterministic spare order `(0,2)` is popped before `(1,1)`, `(2,2)`, `(2,3)`.
            assert_eq!(sw.layers[0].spare_locs.last(), Some(&(0, 2)));

            let ram_res: Vec<AtomicBool> = (0..num_experts)
                .map(|e| AtomicBool::new(!hot_eids.contains(&e)))
                .collect();
            let init_ram_mask: Vec<bool> = ram_res.iter().map(|b| b.load(Ordering::Relaxed)).collect();
            let ram_slots: RefCell<Vec<u16>> = RefCell::new((0..16).collect());
            let mut miss = vec![vec![0.0f32; num_experts]];
            let door = AtomicU64::new(1);
            let abort_trigger = AtomicUsize::new(0);
            let obs = [LayerObservation {
                layer: 0,
                hot_hit_eids: Vec::new(),
                miss_eids: vec![4, 4, 4, 4, 4, 5, 5, 5, 5, 5],
                cpu_us: 250.0,
                ram_resident_mask: Some(init_ram_mask),
            }];

            let mut steps = 0u64;
            let coord_ref = &coord;
            // Run fixed 8 barriered lockstep steps so faster Rank 0 and aborted Rank 1 lockstep-quiesce together.
            for step in 0..8u64 {
                let s = door.load(Ordering::Acquire);
                let ok = sw.advance_inflight_swaps_tiered_with_elastic(
                    &door,
                    s,
                    None,
                    &mut miss,
                    false,
                    |_ge, _slab| {
                        if force_aborts && abort_trigger.fetch_add(1, Ordering::Relaxed) == 1 {
                            door.fetch_add(1, Ordering::Release);
                        }
                    },
                    |_l, e| ram_res[e].load(Ordering::Relaxed),
                    |_l, old_e, _rs, _d2h| {
                        ram_res[old_e].store(true, Ordering::Relaxed);
                        if force_aborts && abort_trigger.fetch_add(1, Ordering::Relaxed) == 0 {
                            door.fetch_add(1, Ordering::Release);
                        }
                    },
                    |_l, new_e| {
                        ram_res[new_e].store(false, Ordering::Relaxed);
                    },
                );

                tbl.assert_valid_state(true);
                let ready = ok && sw.all_queues_idle() && step == 0;
                let plan = coord_ref
                    .propose_and_wait_step(rank, step, if step == 0 { &obs } else { &[] }, ready)
                    .unwrap();
                if step == 0 {
                    assert_eq!(plan.commands.len(), 2, "expected 2 lockstep swaps in Layer 0");
                }
                if !plan.commands.is_empty() {
                    let entries: Vec<(usize, usize, usize, usize)> = plan
                        .commands
                        .iter()
                        .map(|c| (c.layer, c.slot, c.old_eid as usize, c.new_eid as usize))
                        .collect();
                    sw.enqueue_stage1_entries(
                        &entries,
                        None,
                        |_l| ram_slots.borrow_mut().pop(),
                        |_l, rs| ram_slots.borrow_mut().push(rs),
                    );
                }
                coord_ref.barrier_step_done(rank, step).unwrap();
                steps = step + 1;
            }
            assert_eq!(steps, 8);
            assert!(sw.all_queues_idle(), "rank={rank} queues did not drain in 8 steps");
            assert_eq!(sw.total_swaps, 2);
            if force_aborts {
                assert!(sw.total_aborts >= 2, "expected Stage 2a + Stage 2b aborts on rank={rank}");
            }
            tbl.assert_valid_state(false);
            let mut cpu_tiles = Vec::new();
            assert!(sw.layer_cold_tiles(0, &mut cpu_tiles));
            assert_eq!(cpu_tiles.len(), 3);
            for (ti, tile_row) in cpu_tiles.iter().enumerate() {
                for pos in 0..4 {
                    let ge = tbl.tile_eids[ti * 4 + pos];
                    let exp = if ge >= 0 { ge as u16 } else { u16::MAX };
                    assert_eq!(tile_row[pos], exp, "layer_cold_tiles mismatch at ({ti}, {pos})");
                }
            }
            (
                tbl.hot_slot_map,
                tbl.tile_eids,
                tbl.tile_maps,
                sw.layers[0].eid_to_slot.clone(),
                sw.layers[0].slot_to_eid.clone(),
                sw.layers[0].cold_loc.clone(),
                sw.layers[0].spare_locs.clone(),
            )
        };

        let (r0, r1) = thread::scope(|s| {
            let h0 = s.spawn(|| run_rank(0, false));
            let h1 = s.spawn(|| run_rank(1, true));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(r0, r1, "dual-rank hot/cold tile state diverged after asymmetric aborts!");
    }

    #[test]
    fn test_read_hot_slot_map_uses_pinned_scratch_and_handles_stream_errors() {
        unsafe extern "C" fn err_query(_s: *mut c_void) -> i32 {
            700
        }

        let mut drv = CudaDriver::new_host_mock_for_test(4096);
        assert!(!drv.read_scratch.is_null());

        let small_src: Vec<i32> = (0..384).map(|i| i * 3 - 7).collect();
        let mut small_dst = vec![0i32; small_src.len()];
        assert!(drv.read_hot_slot_map(small_src.as_ptr() as u64, &mut small_dst));
        assert_eq!(small_dst, small_src);
        let first_scratch = unsafe { std::slice::from_raw_parts(drv.read_scratch, small_src.len()) };
        assert_eq!(first_scratch, small_src.as_slice());

        let large_src: Vec<i32> = (0..5000).map(|i| i ^ 0x55AA).collect();
        let mut large_dst = vec![0i32; large_src.len()];
        assert!(drv.read_hot_slot_map(large_src.as_ptr() as u64, &mut large_dst));
        assert_eq!(large_dst, large_src);
        let tail_len = large_src.len() - PINNED_READ_SCRATCH_ELEMS;
        let tail_scratch = unsafe { std::slice::from_raw_parts(drv.read_scratch, tail_len) };
        assert_eq!(tail_scratch, &large_src[PINNED_READ_SCRATCH_ELEMS..]);

        drv.cu_stream_query = err_query;
        let mut err_dst = vec![0i32; 64];
        assert!(!drv.read_hot_slot_map(small_src.as_ptr() as u64, &mut err_dst));
    }

    #[test]
    fn test_layer_cold_tiles_matches_gpu_across_all_inflight_stages() {
        let geom = MoeGeometry {
            hidden: 256,
            inter: 128,
            num_experts: 8,
            act: GatedAct::SiTU {
                gate_cap: 4.0,
                up_cap: 25.0,
            },
        };
        let hot_eids = vec![0usize, 1];
        let cold_tiles = vec![
            vec![2, 3, -1, 4],
            vec![5, 6, 7, -1],
        ];
        let single_slab = StageSlabLayout::for_format(geom, ExpertFormat::Mxfp4Block32, 1).slab_bytes;

        for vram_exclusive in [false, true] {
            let tbl = HostRankTables::new(geom, ExpertFormat::Mxfp4Block32, 8, &hot_eids, &cold_tiles);
            let (desc, tile) = tbl.descriptors();
            let mut sw = DynamicHotSwapper::new(geom, 1, 8, 2, single_slab);
            sw.max_per_layer = 2;
            sw.set_vram_exclusive(vram_exclusive);
            sw.driver = Some(CudaDriver::new_host_mock_for_test(single_slab));

            let empty_hit_mask = [0u32; MAX_HOT_SLOTS_TRACKED];
            sw.observe_layer_planes(0, desc, &tile, true, &empty_hit_mask, &[2]);

            let assert_cold_tiles_exact = |sw: &DynamicHotSwapper, tbl: &HostRankTables, allow_inflight: bool| {
                tbl.assert_valid_state(allow_inflight);
                let mut cpu_tiles = Vec::new();
                assert!(sw.layer_cold_tiles(0, &mut cpu_tiles));
                assert_eq!(cpu_tiles.len(), tbl.num_tiles);
                for (ti, tile_row) in cpu_tiles.iter().enumerate() {
                    for pos in 0..tbl.tile_size {
                        let ge = tbl.tile_eids[ti * tbl.tile_size + pos];
                        let exp = if ge >= 0 { ge as u16 } else { u16::MAX };
                        assert_eq!(
                            tile_row[pos], exp,
                            "vram_exclusive={vram_exclusive} layer_cold_tiles diverged from GPU tile_eids at ({ti}, {pos})"
                        );
                    }
                }
            };

            let ram_slots: RefCell<Vec<u16>> = RefCell::new(vec![0, 1, 2, 3]);
            let entries = [(0usize, 0usize, 0usize, 2usize)];
            sw.enqueue_stage1_entries(
                &entries,
                None,
                |_l| ram_slots.borrow_mut().pop(),
                |_l, rs| ram_slots.borrow_mut().push(rs),
            );

            let mut miss = vec![vec![0.0f32; 8]];
            let door = AtomicU64::new(1);

            if vram_exclusive {
                assert_eq!(sw.d2h_queue.len(), 1);
                assert_cold_tiles_exact(&sw, &tbl, true);

                // Trigger an abort during Stage 2a->2b so Stage 2a completes into `evicted_queue`
                // while `old_eid=0` sits at `spare=(0, 2)` before Stage 3 updates `cold_loc`.
                let mut aborted = false;
                let ok1 = sw.advance_inflight_swaps_tiered_with_elastic(
                    &door,
                    1,
                    None,
                    &mut miss,
                    false,
                    |_ge, _slab| {},
                    |_l, e| e == 2,
                    |_l, _old_e, _rs, _d2h| {
                        if !aborted {
                            aborted = true;
                            door.fetch_add(1, Ordering::Release);
                        }
                    },
                    |_l, _new_e| {},
                );
                assert!(!ok1);
                assert_eq!(sw.evicted_queue.len(), 1);
                assert_cold_tiles_exact(&sw, &tbl, true);
            } else {
                assert_eq!(sw.evicted_queue.len(), 1);
                assert_cold_tiles_exact(&sw, &tbl, false);
            }

            // Advance Stage 2b into `dma_queue` (`old_eid=0` remains in `item.spare=(0, 2)`).
            let seq = door.load(Ordering::Acquire);
            sw.advance_inflight_swaps_tiered_with_elastic(
                &door,
                seq,
                None,
                &mut miss,
                false,
                |_ge, _slab| {},
                |_l, e| e == 2,
                |_l, _old_e, _rs, _d2h| {},
                |_l, _new_e| {},
            );
            assert_eq!(sw.dma_queue.len(), 1);
            assert_cold_tiles_exact(&sw, &tbl, false);

            // Advance Stage 3 (+ Stage 4 if vram_exclusive) until idle.
            for _ in 0..3 {
                let s = door.load(Ordering::Acquire);
                sw.advance_inflight_swaps_tiered_with_elastic(
                    &door,
                    s,
                    None,
                    &mut miss,
                    false,
                    |_ge, _slab| {},
                    |_l, e| e == 2,
                    |_l, _old_e, _rs, _d2h| {},
                    |_l, _new_e| {},
                );
                assert_cold_tiles_exact(&sw, &tbl, false);
            }
            assert!(sw.all_queues_idle());
            assert_eq!(sw.total_swaps, 1);
        }
    }
}
