//! Stage 1.5 Pure-Rust 4x PCIe 5.0 NVMe (`O_DIRECT + io_uring`) Cold-Expert Tail Engine.
//!
//! Architecture:
//! - Zero external crate dependencies: interfaces directly with Linux x86_64 `io_uring`
//!   (`SYS_io_uring_setup = 425`, `SYS_io_uring_enter = 426`, `IORING_OP_READ = 22`) over `O_DIRECT`
//!   file descriptors to the 8 `node{0..7}.xfw` files striped across 4x Samsung 9100 PRO NVMe drives.
//! - Zero bounce buffers & zero Linux page-cache pollution: every `XFW v2` expert record on disk is
//!   `4096`-byte aligned (`disk_byte_off[global_eid]`), and every RAM slot inside `NodeWeightShard`
//!   is `4096`-byte aligned (`slot_offset_for(layer, ram_slot)`), so NVMe DMA writes straight into
//!   NUMA-bound `2 MiB` THP RAM!
//! - Two-pass decode overlap:
//!   1. `submit_missing_experts(...)` submits all `8 * K` shard reads asynchronously (`min_complete = 0`,
//!      `~2.5 us`) BEFORE CPU Pass 1 computes RAM-resident experts across all 64 physical cores.
//!   2. While 64 CPU cores run Pass 1 (`~400-600 us`), 4x 9100 PRO drives DMA the cold expert shards
//!      in parallel (`~160-220 us` for 1 NVFP4 expert = 8 x 2.24 MiB across 4 Gen5 drives!).
//!   3. `complete_inflight(...)` reaps CQEs from the shared user-space CQ ring (0 syscalls when DMA
//!      already finished!) and atomically publishes `slot_byte_off[global_eid]` across all 8 shards
//!      for Pass 2 FP32 accumulation!
//! - W-TinyLFU admission/eviction with strict in-flight slot pinning: NEVER evicts an expert currently
//!   active in Pass 1/2, in flight in `io_uring`, or in flight in `DynamicHotSwapper`.

use crate::NodeWeightShard;
use crate::xfw::{TieredPoolPlan, XfwPoolManifest};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;
const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;
const IORING_ENTER_GETEVENTS: u32 = 1;
const IORING_OP_READ: u8 = 22;
const RING_ENTRIES: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3_pad: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<IoSqringOffsets>() == 40);
    assert!(std::mem::size_of::<IoCqringOffsets>() == 40);
    assert!(std::mem::size_of::<IoUringParams>() == 120);
    assert!(std::mem::size_of::<IoUringSqe>() == 64);
    assert!(std::mem::size_of::<IoUringCqe>() == 16);
};

struct RawIoUring {
    ring_fd: i32,
    sq_ring_ptr: *mut u8,
    sq_ring_size: usize,
    cq_ring_ptr: *mut u8,
    cq_ring_size: usize,
    sqes_ptr: *mut IoUringSqe,
    sqes_size: usize,
    sq_head: *const AtomicU32,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_array: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,
}

unsafe impl Send for RawIoUring {}

#[derive(Clone, Copy)]
struct ReadOp {
    fd: i32,
    file_off: u64,
    dst_ptr: *mut u8,
    len: u32,
    user_data: u64,
}

impl RawIoUring {
    fn setup(entries: u32) -> io::Result<Self> {
        let mut params = IoUringParams::default();
        let fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries as libc::c_uint,
                &mut params as *mut IoUringParams,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let ring_fd = fd as i32;

        let sq_ring_size = (params.sq_off.array as usize) + (params.sq_entries as usize) * 4;
        let cq_ring_size = (params.cq_off.cqes as usize) + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
        let sqes_size = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();

        unsafe {
            let sq_ring_ptr = libc::mmap(
                ptr::null_mut(),
                sq_ring_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            );
            if sq_ring_ptr == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                libc::close(ring_fd);
                return Err(err);
            }
            let cq_ring_ptr = libc::mmap(
                ptr::null_mut(),
                cq_ring_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_CQ_RING,
            );
            if cq_ring_ptr == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                libc::munmap(sq_ring_ptr, sq_ring_size);
                libc::close(ring_fd);
                return Err(err);
            }
            let sqes_raw = libc::mmap(
                ptr::null_mut(),
                sqes_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            );
            if sqes_raw == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                libc::munmap(cq_ring_ptr, cq_ring_size);
                libc::munmap(sq_ring_ptr, sq_ring_size);
                libc::close(ring_fd);
                return Err(err);
            }

            let sq_base = sq_ring_ptr as *mut u8;
            let cq_base = cq_ring_ptr as *mut u8;
            let sq_mask = *(sq_base.add(params.sq_off.ring_mask as usize) as *const u32);
            let cq_mask = *(cq_base.add(params.cq_off.ring_mask as usize) as *const u32);
            let sq_array = sq_base.add(params.sq_off.array as usize) as *mut u32;
            for i in 0..params.sq_entries {
                *sq_array.add(i as usize) = i;
            }

            Ok(Self {
                ring_fd,
                sq_ring_ptr: sq_base,
                sq_ring_size,
                cq_ring_ptr: cq_base,
                cq_ring_size,
                sqes_ptr: sqes_raw as *mut IoUringSqe,
                sqes_size,
                sq_head: sq_base.add(params.sq_off.head as usize) as *const AtomicU32,
                sq_tail: sq_base.add(params.sq_off.tail as usize) as *const AtomicU32,
                sq_mask,
                sq_array,
                cq_head: cq_base.add(params.cq_off.head as usize) as *const AtomicU32,
                cq_tail: cq_base.add(params.cq_off.tail as usize) as *const AtomicU32,
                cq_mask,
                cqes: cq_base.add(params.cq_off.cqes as usize) as *const IoUringCqe,
            })
        }
    }

    /// Enqueue `ops` into the SQ ring and kick the kernel asynchronously (`min_complete = 0`).
    fn submit_reads_async(&mut self, ops: &[ReadOp]) -> io::Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        unsafe {
            let head = (*self.sq_head).load(Ordering::Acquire);
            let mut tail = (*self.sq_tail).load(Ordering::Relaxed);
            let cap = self.sq_mask + 1;
            let mut count = 0usize;
            for op in ops {
                if tail.wrapping_sub(head) >= cap {
                    break;
                }
                let idx = (tail & self.sq_mask) as usize;
                *self.sq_array.add(idx) = idx as u32;
                let sqe = self.sqes_ptr.add(idx);
                *sqe = IoUringSqe {
                    opcode: IORING_OP_READ,
                    flags: 0,
                    ioprio: 0,
                    fd: op.fd,
                    off: op.file_off,
                    addr: op.dst_ptr as u64,
                    len: op.len,
                    rw_flags: 0,
                    user_data: op.user_data,
                    buf_index: 0,
                    personality: 0,
                    splice_fd_in: 0,
                    addr3_pad: [0; 2],
                };
                tail = tail.wrapping_add(1);
                count += 1;
            }
            (*self.sq_tail).store(tail, Ordering::Release);
            if count > 0 {
                let rc = libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.ring_fd,
                    count as libc::c_uint,
                    0 as libc::c_uint,
                    0 as libc::c_uint,
                    ptr::null::<libc::sigset_t>(),
                    0usize,
                );
                if rc < 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(count)
        }
    }

    /// Wait until `expected` CQEs arrive (0 syscalls if already ready in the shared CQ ring!).
    fn wait_completions(&mut self, expected: usize, ops: &[ReadOp]) -> io::Result<()> {
        let mut done = 0usize;
        unsafe {
            while done < expected {
                let mut head = (*self.cq_head).load(Ordering::Relaxed);
                let tail = (*self.cq_tail).load(Ordering::Acquire);
                while head != tail && done < expected {
                    let cqe = *self.cqes.add((head & self.cq_mask) as usize);
                    head = head.wrapping_add(1);
                    done += 1;
                    let op_idx = cqe.user_data as usize;
                    if cqe.res < 0 {
                        (*self.cq_head).store(head, Ordering::Release);
                        return Err(io::Error::from_raw_os_error(-cqe.res));
                    }
                    if op_idx < ops.len() && (cqe.res as u32) < ops[op_idx].len {
                        // Complete any partial tail via synchronous pread fallback
                        let got = cqe.res as usize;
                        let op = ops[op_idx];
                        let mut rem_off = got;
                        let total = op.len as usize;
                        while rem_off < total {
                            let r = libc::pread(
                                op.fd,
                                op.dst_ptr.add(rem_off) as *mut libc::c_void,
                                total - rem_off,
                                (op.file_off + rem_off as u64) as i64,
                            );
                            if r <= 0 {
                                (*self.cq_head).store(head, Ordering::Release);
                                return Err(io::Error::last_os_error());
                            }
                            rem_off += r as usize;
                        }
                    }
                }
                (*self.cq_head).store(head, Ordering::Release);
                if done < expected {
                    let wait_for = (expected - done) as libc::c_uint;
                    let rc = libc::syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd,
                        0 as libc::c_uint,
                        wait_for,
                        IORING_ENTER_GETEVENTS,
                        ptr::null::<libc::sigset_t>(),
                        0usize,
                    );
                    if rc < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for RawIoUring {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.sqes_ptr as *mut libc::c_void, self.sqes_size);
            libc::munmap(self.cq_ring_ptr as *mut libc::c_void, self.cq_ring_size);
            libc::munmap(self.sq_ring_ptr as *mut libc::c_void, self.sq_ring_size);
            libc::close(self.ring_fd);
        }
    }
}

#[derive(Clone, Copy)]
struct PendingExpertFetch {
    layer_id: usize,
    local_eid: usize,
    target_ram_slot: u16,
}

/// Pure-Rust 4x9100 PRO `O_DIRECT + io_uring` Cold-Expert Tail Pool manager with W-TinyLFU
/// admission/eviction, strict in-flight slot pinning, 2-pass decode overlap, and L+1 lookahead.
pub struct ColdTierEngine {
    ring: RawIoUring,
    shard_files: Vec<File>,
    num_layers: usize,
    num_experts: usize,
    /// Decaying live access frequency `[layer][expert]` combined with `plan.freq_prior` for W-TinyLFU.
    live_freq: Vec<Vec<f32>>,
    /// Per-layer `[ram_slot]` pin flag (`true` while an async `io_uring` DMA is writing into `ram_slot`).
    slot_dma_pinned: Vec<Vec<bool>>,
    /// Currently in-flight `io_uring` fetches (`submit_missing_experts` -> `complete_inflight`).
    inflight_fetches: Vec<PendingExpertFetch>,
    inflight_ops: Vec<ReadOp>,
    inflight_t0: Option<Instant>,
    // Telemetry
    pub total_fetches: u64,
    pub total_evictions: u64,
    pub total_bytes_read: u64,
    pub total_io_wait_ns: u64,
    pub decode_overlap_calls: u64,
    pub lookahead_prefetches: u64,
    pub direct_io_enabled: bool,
}

impl ColdTierEngine {
    pub fn open(manifest: &XfwPoolManifest, plan: &TieredPoolPlan) -> io::Result<Self> {
        Self::open_for_manifest(Path::new(""), manifest, plan)
    }

    pub fn open_for_manifest(
        manifest_path: &Path,
        manifest: &XfwPoolManifest,
        plan: &TieredPoolPlan,
    ) -> io::Result<Self> {
        let ring = RawIoUring::setup(RING_ENTRIES)?;
        let mut shard_files = Vec::with_capacity(manifest.shard_files.len());
        let mut all_direct = true;
        for p_str in &manifest.shard_files {
            let p = crate::xfw::resolve_shard_path(manifest_path, p_str);
            match OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&p) {
                Ok(f) => shard_files.push(f),
                Err(_) => {
                    all_direct = false;
                    shard_files.push(File::open(&p)?);
                }
            }
        }
        let num_layers = plan.num_layers;
        let num_experts = plan.num_experts;
        let slot_dma_pinned = plan
            .layer_ram_slots
            .iter()
            .map(|&n_slots| vec![false; n_slots as usize])
            .collect();
        let mut live_freq = vec![vec![0.0f32; num_experts]; num_layers];
        for l in 0..num_layers {
            for e in 0..num_experts {
                live_freq[l][e] = plan.freq_prior[l][e] * 4.0;
            }
        }
        eprintln!(
            "[xflare-cold-tier] Activated Pure-Rust io_uring Cold-Expert Tail Engine ({} shards, O_DIRECT={}, entries={})",
            shard_files.len(),
            all_direct,
            RING_ENTRIES,
        );
        Ok(Self {
            ring,
            shard_files,
            num_layers,
            num_experts,
            live_freq,
            slot_dma_pinned,
            inflight_fetches: Vec::with_capacity(32),
            inflight_ops: Vec::with_capacity(RING_ENTRIES as usize),
            inflight_t0: None,
            total_fetches: 0,
            total_evictions: 0,
            total_bytes_read: 0,
            total_io_wait_ns: 0,
            decode_overlap_calls: 0,
            lookahead_prefetches: 0,
            direct_io_enabled: all_direct,
        })
    }

    #[inline]
    pub fn has_inflight(&self) -> bool {
        !self.inflight_fetches.is_empty()
    }

    #[inline]
    pub fn record_access(&mut self, layer_id: usize, local_eid: usize) {
        if layer_id < self.num_layers && local_eid < self.num_experts {
            self.live_freq[layer_id][local_eid] += 1.0;
        }
    }

    pub fn decay_layer(&mut self, layer_id: usize) {
        if layer_id < self.num_layers {
            for v in self.live_freq[layer_id].iter_mut() {
                *v *= 0.96;
            }
        }
    }

    /// Count how many RAM slots in `layer_id` can accept cold fetches right now without touching
    /// any expert in `pinned_eids_mask` or any DMA-pinned slot.
    pub fn count_available_ram_slots(
        &self,
        layer_id: usize,
        pinned_eids_mask: &[u64; 8],
        plan: &TieredPoolPlan,
    ) -> usize {
        if layer_id >= self.num_layers {
            return 0;
        }
        let mut avail = plan
            .free_cold_slots
            .get(layer_id)
            .map(|v| v.len())
            .unwrap_or(0);
        for e in 0..self.num_experts {
            let slot = plan.ram_slot_of_eid[layer_id][e];
            if slot == u16::MAX || self.slot_dma_pinned[layer_id][slot as usize] {
                continue;
            }
            let w = e >> 6;
            if w < 8 && (pinned_eids_mask[w] & (1u64 << (e & 63))) != 0 {
                continue;
            }
            avail += 1;
        }
        avail
    }

    /// Select a free cold slot or evict the lowest W-TinyLFU warm/cold slot in `layer_id` that is
    /// NOT in `pinned_eids` and NOT currently DMA-pinned.
    fn acquire_ram_slot(
        &mut self,
        layer_id: usize,
        pinned_eids_mask: &[u64; 8],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> Option<u16> {
        if let Some(free_slot) = plan.free_cold_slots[layer_id].pop() {
            self.slot_dma_pinned[layer_id][free_slot as usize] = true;
            return Some(free_slot);
        }

        // Evict lowest W-TinyLFU score among currently resident, unpinned experts in `layer_id`
        // (Note: free_swap_slots are never occupied by an expert, and GPU-resident experts have `ram_slot == u16::MAX`!)
        let mut best_victim_eid: Option<usize> = None;
        let mut best_victim_slot: u16 = u16::MAX;
        let mut best_score = f32::INFINITY;

        for e in 0..self.num_experts {
            let slot = plan.ram_slot_of_eid[layer_id][e];
            if slot == u16::MAX {
                continue;
            }
            if self.slot_dma_pinned[layer_id][slot as usize] {
                continue;
            }
            let w = e >> 6;
            if w < 8 && (pinned_eids_mask[w] & (1u64 << (e & 63))) != 0 {
                continue;
            }
            // Scale normalized `freq_prior` (mean = 1 / num_experts) by `num_experts * 8.0` so warm experts
            // (mean prior ~ 8.0) strongly outrank NVMe cold-tail experts (prior ~ 0.0..0.5) and bulk Stage-DMA
            // scans rotate strictly among `spare_cold_slots` without evicting warm RAM experts!
            let prior_scaled = plan.freq_prior[layer_id][e] * (self.num_experts as f32) * 8.0;
            let score = 0.50 * self.live_freq[layer_id][e] + 0.50 * prior_scaled;
            if score < best_score {
                best_score = score;
                best_victim_eid = Some(e);
                best_victim_slot = slot;
            }
        }

        let victim_e = best_victim_eid?;
        // CRITICAL: Immediately unbind `victim_e` across ALL 8 NUMA shards BEFORE submitting NVMe DMA into `best_victim_slot`!
        let global_victim = layer_id * self.num_experts + victim_e;
        for sh in shards {
            sh.slot_byte_off[global_victim].store(usize::MAX, Ordering::Release);
        }
        plan.ram_slot_of_eid[layer_id][victim_e] = u16::MAX;
        plan.eid_of_ram_slot[layer_id][best_victim_slot as usize] = u16::MAX;
        self.slot_dma_pinned[layer_id][best_victim_slot as usize] = true;
        self.total_evictions += 1;
        Some(best_victim_slot)
    }

    /// Submit asynchronous `io_uring` `O_DIRECT` reads across all 8 NUMA shards for `missing_local_eids`
    /// of `layer_id`. Caller runs Pass 1 CPU compute while NVMe DMA runs, then calls `complete_inflight`!
    pub fn submit_missing_experts(
        &mut self,
        layer_id: usize,
        missing_local_eids: &[u16],
        pinned_eids_mask: &[u64; 8],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> io::Result<usize> {
        if missing_local_eids.is_empty() {
            return Ok(0);
        }
        // Complete any previous lookahead fetch before starting a new batch
        if self.has_inflight() {
            self.complete_inflight(shards, plan)?;
        }

        let num_nodes = shards.len();
        let max_experts_per_batch = (RING_ENTRIES as usize) / num_nodes.max(1);
        let mut local_pin = *pinned_eids_mask;
        for &e in missing_local_eids {
            let ei = e as usize;
            if (ei >> 6) < 8 {
                local_pin[ei >> 6] |= 1u64 << (ei & 63);
            }
        }

        self.inflight_fetches.clear();
        self.inflight_ops.clear();

        for &e_u16 in missing_local_eids.iter().take(max_experts_per_batch) {
            let local_e = e_u16 as usize;
            if local_e >= self.num_experts {
                continue;
            }
            let global_eid = layer_id * self.num_experts + local_e;
            if shards[0].is_ram_resident(global_eid) {
                continue;
            }
            let Some(target_slot) = self.acquire_ram_slot(layer_id, &local_pin, shards, plan) else {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!("No unpinned RAM slot available in layer {layer_id} for cold expert {local_e}"),
                ));
            };
            self.live_freq[layer_id][local_e] = (self.live_freq[layer_id][local_e] + 0.25).min(2.0);
            for n in 0..num_nodes {
                let sh = &shards[n];
                let file_off = sh.disk_byte_off[global_eid];
                let ram_off = sh.slot_offset_for(layer_id, target_slot);
                let len = sh.stride_lut[global_eid];
                let op_idx = self.inflight_ops.len() as u64;
                self.inflight_ops.push(ReadOp {
                    fd: self.shard_files[n].as_raw_fd(),
                    file_off,
                    dst_ptr: unsafe { sh.buf.ptr.add(ram_off) },
                    len,
                    user_data: op_idx,
                });
                self.total_bytes_read += len as u64;
            }
            self.inflight_fetches.push(PendingExpertFetch {
                layer_id,
                local_eid: local_e,
                target_ram_slot: target_slot,
            });
            self.total_fetches += 1;
        }

        if self.inflight_ops.is_empty() {
            return Ok(0);
        }

        self.inflight_t0 = Some(Instant::now());
        let submitted = self.ring.submit_reads_async(&self.inflight_ops)?;
        if submitted != self.inflight_ops.len() {
            // Submit any remainder after draining initial batch
            let first = submitted;
            self.ring.wait_completions(first, &self.inflight_ops[..first])?;
            let rem = self.ring.submit_reads_async(&self.inflight_ops[first..])?;
            self.ring.wait_completions(rem, &self.inflight_ops[first..])?;
            self.publish_completed(shards, plan);
            return Ok(0);
        }
        Ok(self.inflight_fetches.len())
    }

    fn publish_completed(&mut self, shards: &[NodeWeightShard], plan: &mut TieredPoolPlan) {
        for f in self.inflight_fetches.drain(..) {
            let global_eid = f.layer_id * self.num_experts + f.local_eid;
            for sh in shards {
                let off = sh.slot_offset_for(f.layer_id, f.target_ram_slot);
                sh.slot_byte_off[global_eid].store(off, Ordering::Release);
            }
            plan.ram_slot_of_eid[f.layer_id][f.local_eid] = f.target_ram_slot;
            plan.eid_of_ram_slot[f.layer_id][f.target_ram_slot as usize] = f.local_eid as u16;
            self.slot_dma_pinned[f.layer_id][f.target_ram_slot as usize] = false;
        }
        self.inflight_ops.clear();
        self.inflight_t0 = None;
    }

    /// Wait for any in-flight `io_uring` expert reads to finish and atomically bind their RAM slots.
    pub fn complete_inflight(&mut self, shards: &[NodeWeightShard], plan: &mut TieredPoolPlan) -> io::Result<()> {
        if self.inflight_fetches.is_empty() {
            return Ok(());
        }
        let t_wait = Instant::now();
        let n_ops = self.inflight_ops.len();
        self.ring.wait_completions(n_ops, &self.inflight_ops)?;
        self.total_io_wait_ns += t_wait.elapsed().as_nanos() as u64;
        self.publish_completed(shards, plan);
        Ok(())
    }

    /// Synchronous helper (used for large cold batches or Stage-DMA prefill cold-tile misses).
    pub fn ensure_experts_resident_sync(
        &mut self,
        layer_id: usize,
        local_eids: &[u16],
        pinned_eids_mask: &[u64; 8],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> io::Result<()> {
        let max_per = ((RING_ENTRIES as usize) / shards.len().max(1)).max(1);
        for chunk in local_eids.chunks(max_per) {
            self.submit_missing_experts(layer_id, chunk, pinned_eids_mask, shards, plan)?;
            self.complete_inflight(shards, plan)?;
        }
        Ok(())
    }
}
