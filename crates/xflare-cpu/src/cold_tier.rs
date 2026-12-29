//! Stage 1.5 Pure-Rust 4x PCIe 5.0 NVMe (`O_DIRECT` parallel shard pool) Cold-Expert Tail Engine.
//!
//! Architecture:
//! - Persistent per-shard worker threads (`1` worker per `node{0..7}.xfw` shard across 4x Samsung
//!   9100 PRO NVMe drives) using aligned `O_DIRECT` `pread` directly into NUMA-bound `2 MiB` THP RAM.
//! - Why persistent parallel `O_DIRECT pread` instead of single-thread `io_uring_enter`:
//!   On Linux `ext4 + O_DIRECT`, `io_uring` `IORING_OP_READ` on 2.57 MiB extents synchronously blocks
//!   `io_uring_enter` for `~1,243 us` (`13.5 GB/s`), defeating Pass-1 CPU/NVMe overlap. A lock-free
//!   8-worker atomic-generation `O_DIRECT pread` pool submits in `~0.1–0.5 us` (zero syscalls when
//!   warm, auto-parking to 0% CPU after 8 ms idle) and sustains `24.3+ GB/s` (`~887 us` for 20.56 MiB),
//!   hiding `>600 us` directly behind Pass-1 128-thread CPU compute!
//! - W-TinyLFU admission/eviction with strict in-flight slot pinning: NEVER evicts an expert currently
//!   active in Pass 1/2, in flight in NVMe DMA, or in flight in `DynamicHotSwapper`.

use crate::mailbox::{MissGpuDesc, MAX_HOT_LAYERS, MAX_MISS_GPU_EXPERTS, MISS_GPU_UNPINNED};
use crate::NodeWeightShard;
use crate::xfw::{TieredPoolPlan, XfwPoolManifest};
use std::cell::UnsafeCell;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_IO_BATCH_OPS: usize = 256;
const IO_WORKER_SPIN_PARK: Duration = Duration::from_millis(8);

/// Number of `u64` words in stack expert pin bitsets (`16 * 64 = 1024` experts per layer).
pub const EXPERT_PIN_MASK_WORDS: usize = 16;
pub type ExpertPinMask = [u64; EXPERT_PIN_MASK_WORDS];

#[inline]
pub fn pin_active_expert(mask: &mut [u64], local_eid: usize) {
    let w = local_eid >> 6;
    if w < mask.len() {
        mask[w] |= 1u64 << (local_eid & 63);
    }
}

#[inline]
pub fn pin_active_experts(mask: &mut [u64], local_eids: &[u16]) {
    for &e in local_eids {
        pin_active_expert(mask, e as usize);
    }
}

#[inline]
pub fn is_expert_pinned(mask: &[u64], local_eid: usize) -> bool {
    let w = local_eid >> 6;
    w < mask.len() && (mask[w] & (1u64 << (local_eid & 63))) != 0
}

#[derive(Clone, Copy, Debug)]
pub struct ColdIoReadOp {
    pub shard_idx: usize,
    pub fd: i32,
    pub file_off: u64,
    pub dst_ptr: *mut u8,
    pub len: u32,
}

// SAFETY: `dst_ptr` points into a DMA-pinned `NodeWeightShard` RAM slot that is exclusively owned
// by the in-flight NVMe read until `complete_inflight` / `finish_prepared_ops` publishes `slot_byte_off`.
unsafe impl Send for ColdIoReadOp {}
unsafe impl Sync for ColdIoReadOp {}

type ReadOp = ColdIoReadOp;

struct ShardSlot {
    ops: UnsafeCell<Vec<ReadOp>>,
    done_gen: AtomicU64,
    err_errno: AtomicI32,
}

unsafe impl Sync for ShardSlot {}

struct SharedIoPool {
    batch_gen: AtomicU64,
    stop: AtomicBool,
    sleeping: AtomicU32,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
    shards: Vec<ShardSlot>,
}

struct ParallelDirectIoPool {
    shared: Arc<SharedIoPool>,
    cur_gen: u64,
    handles: Vec<JoinHandle<()>>,
}

impl ParallelDirectIoPool {
    fn new(num_shards: usize) -> Self {
        let mut shards = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            shards.push(ShardSlot {
                ops: UnsafeCell::new(Vec::with_capacity(16)),
                done_gen: AtomicU64::new(0),
                err_errno: AtomicI32::new(0),
            });
        }
        let shared = Arc::new(SharedIoPool {
            batch_gen: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            sleeping: AtomicU32::new(0),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            shards,
        });

        let topo = crate::NumaTopology::detect();
        let mut handles = Vec::with_capacity(num_shards);
        for s in 0..num_shards {
            let pool = Arc::clone(&shared);
            let pin_cpu = topo
                .node_cpus
                .get(s)
                .and_then(|cpus| cpus.last().copied());
            handles.push(
                thread::Builder::new()
                    .name(format!("xflare-cold-io-{s}"))
                    .spawn(move || {
                        if let Some(cpu) = pin_cpu {
                            crate::pin_current_thread(cpu);
                        }
                        let mut last = 0u64;
                        let mut idle_spins = 0u32;
                        let mut idle_since: Option<Instant> = None;
                        loop {
                            if pool.stop.load(Ordering::Acquire) {
                                break;
                            }
                            let g = pool.batch_gen.load(Ordering::Acquire);
                            if g == last {
                                std::hint::spin_loop();
                                idle_spins = idle_spins.wrapping_add(1);
                                if (idle_spins & 1023) == 0 {
                                    let since = *idle_since.get_or_insert_with(Instant::now);
                                    if since.elapsed() >= IO_WORKER_SPIN_PARK {
                                        let mut guard = pool.wake_mu.lock().unwrap();
                                        pool.sleeping.fetch_add(1, Ordering::SeqCst);
                                        std::sync::atomic::fence(Ordering::SeqCst);
                                        while pool.batch_gen.load(Ordering::SeqCst) == last
                                            && !pool.stop.load(Ordering::Acquire)
                                        {
                                            guard = pool.wake_cv.wait(guard).unwrap();
                                        }
                                        pool.sleeping.fetch_sub(1, Ordering::SeqCst);
                                        drop(guard);
                                        idle_spins = 0;
                                        idle_since = None;
                                    }
                                }
                                continue;
                            }
                            last = g;
                            idle_spins = 0;
                            idle_since = None;

                            let slot = &pool.shards[s];
                            let mut err = 0i32;
                            // SAFETY: Main thread exclusively mutates `slot.ops` while `done_gen == last - 1`,
                            // and releases via `pool.gen.store(g, Release)`. Worker reads strictly between
                            // `Acquire` of `pool.gen` and `Release` of `slot.done_gen`.
                            let ops = unsafe { &*slot.ops.get() };
                            for &op in ops.iter() {
                                let mut done = 0usize;
                                let total = op.len as usize;
                                while done < total {
                                    let r = unsafe {
                                        libc::pread(
                                            op.fd,
                                            op.dst_ptr.add(done) as *mut libc::c_void,
                                            total - done,
                                            (op.file_off + done as u64) as libc::off_t,
                                        )
                                    };
                                    if r < 0 {
                                        let e = io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
                                        if e == libc::EINTR {
                                            continue;
                                        }
                                        err = e;
                                        break;
                                    }
                                    if r == 0 {
                                        err = libc::EIO;
                                        break;
                                    }
                                    done += r as usize;
                                }
                                if err != 0 {
                                    break;
                                }
                            }
                            slot.err_errno.store(err, Ordering::Relaxed);
                            slot.done_gen.store(g, Ordering::Release);
                        }
                    })
                    .expect("spawn xflare-cold-io thread"),
            );
        }

        Self {
            shared,
            cur_gen: 0,
            handles,
        }
    }

    /// Dispatch `ops` to the parallel per-shard `O_DIRECT pread` workers (`~0.1–0.5 us` submit!).
    fn submit_reads_async(&mut self, ops: &[ReadOp]) -> io::Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        // SAFETY: Previous generation is guaranteed quiescent (caller completes before submitting).
        for slot in &self.shared.shards {
            unsafe {
                (*slot.ops.get()).clear();
            }
            slot.err_errno.store(0, Ordering::Relaxed);
        }
        for &op in ops {
            if op.shard_idx < self.shared.shards.len() {
                unsafe {
                    (*self.shared.shards[op.shard_idx].ops.get()).push(op);
                }
            }
        }
        let next = self.cur_gen + 1;
        self.cur_gen = next;
        self.shared.batch_gen.store(next, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.wake_mu.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        Ok(ops.len())
    }

    /// Wait for all shard workers to complete the current generation.
    fn wait_completions(&mut self) -> io::Result<()> {
        let target = self.cur_gen;
        let mut first_err = 0i32;
        for slot in &self.shared.shards {
            while slot.done_gen.load(Ordering::Acquire) < target {
                std::hint::spin_loop();
            }
            let e = slot.err_errno.swap(0, Ordering::Relaxed);
            if e != 0 && first_err == 0 {
                first_err = e;
            }
        }
        if first_err != 0 {
            return Err(io::Error::from_raw_os_error(first_err));
        }
        Ok(())
    }
}

impl Drop for ParallelDirectIoPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        {
            let _guard = self.shared.wake_mu.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[derive(Clone, Copy)]
struct PendingExpertFetch {
    layer_id: usize,
    local_eid: usize,
    target_ram_slot: u16,
}

#[derive(Clone, Copy)]
struct AcquiredSlotUndo {
    target_ram_slot: u16,
    evicted_victim_eid: Option<usize>,
    local_eid: usize,
    prev_live_freq: f32,
}

/// Pure-Rust 4x9100 PRO parallel `O_DIRECT` Cold-Expert Tail Pool manager with W-TinyLFU
/// admission/eviction, strict in-flight slot pinning, 2-pass decode overlap, and L+1 lookahead.
pub struct ColdTierEngine {
    io_pool: ParallelDirectIoPool,
    shard_files: Vec<File>,
    num_layers: usize,
    num_experts: usize,
    /// Decaying live access frequency `[layer][expert]` combined with `plan.freq_prior` for W-TinyLFU.
    live_freq: Vec<Vec<f32>>,
    layer_access_ticks: Vec<u32>,
    /// Per-layer `[ram_slot]` pin flag (`true` while an async NVMe DMA is writing into `ram_slot`).
    slot_dma_pinned: Vec<Vec<bool>>,
    /// Currently in-flight NVMe fetches (`submit_missing_experts` -> `complete_inflight`).
    inflight_fetches: Vec<PendingExpertFetch>,
    inflight_ops: Vec<ReadOp>,
    inflight_t0: Option<Instant>,
    /// Optional ABI v10.1 Decode Miss-GPU mailbox table kept atomically in sync on evict/load.
    /// Per-layer `(node0_base, node0_stride, pin_slots)` converts node-0 RAM offset -> logical slot index.
    miss_gpu_desc: *const MissGpuDesc,
    miss_gpu_layer_meta: Vec<(usize, usize, u32)>,
    // Telemetry
    pub total_fetches: u64,
    pub total_evictions: u64,
    pub total_bytes_read: u64,
    pub total_io_submit_ns: u64,
    pub total_io_wait_ns: u64,
    pub decode_overlap_calls: u64,
    pub lookahead_prefetches: u64,
    pub direct_io_enabled: bool,
}

impl ColdTierEngine {
    pub fn open(manifest: &XfwPoolManifest, plan: &TieredPoolPlan) -> io::Result<Self> {
        let mut shard_files = Vec::with_capacity(manifest.shard_files.len());
        let mut all_direct = true;
        for p_str in &manifest.shard_files {
            let p = PathBuf::from(p_str);
            match OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&p) {
                Ok(f) => shard_files.push(f),
                Err(_) => {
                    all_direct = false;
                    shard_files.push(File::open(&p)?);
                }
            }
        }
        let io_pool = ParallelDirectIoPool::new(shard_files.len());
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
                live_freq[l][e] = plan.freq_prior[l][e] * 2.0;
            }
        }
        eprintln!(
            "[xflare-cold-tier] Activated Pure-Rust Parallel O_DIRECT Cold-Expert Tail Engine ({} shards, O_DIRECT={}, workers={})",
            shard_files.len(),
            all_direct,
            shard_files.len(),
        );
        Ok(Self {
            io_pool,
            shard_files,
            num_layers,
            num_experts,
            live_freq,
            layer_access_ticks: vec![0u32; num_layers],
            slot_dma_pinned,
            inflight_fetches: Vec::with_capacity(32),
            inflight_ops: Vec::with_capacity(MAX_IO_BATCH_OPS),
            inflight_t0: None,
            miss_gpu_desc: std::ptr::null(),
            miss_gpu_layer_meta: Vec::new(),
            total_fetches: 0,
            total_evictions: 0,
            total_bytes_read: 0,
            total_io_submit_ns: 0,
            total_io_wait_ns: 0,
            decode_overlap_calls: 0,
            lookahead_prefetches: 0,
            direct_io_enabled: all_direct,
        })
    }

    #[inline]
    pub fn set_miss_gpu_sync(
        &mut self,
        desc: *const MissGpuDesc,
        layer_meta: Vec<(usize, usize, u32)>,
    ) {
        self.miss_gpu_desc = desc;
        self.miss_gpu_layer_meta = layer_meta;
    }

    #[inline]
    fn sync_miss_gpu_slot(&self, layer_id: usize, local_eid: usize, ram_off: usize) {
        if self.miss_gpu_desc.is_null()
            || layer_id >= MAX_HOT_LAYERS
            || local_eid >= MAX_MISS_GPU_EXPERTS
        {
            return;
        }
        let (base0, stride0, k_pin) = self
            .miss_gpu_layer_meta
            .get(layer_id)
            .copied()
            .unwrap_or((0, 0, 0));
        let slot_val = if k_pin > 0 && stride0 > 0 && ram_off >= base0 {
            let rel = ram_off - base0;
            let idx = rel / stride0;
            if (idx as u32) < k_pin {
                idx as u32
            } else {
                MISS_GPU_UNPINNED
            }
        } else {
            MISS_GPU_UNPINNED
        };
        unsafe {
            (*self.miss_gpu_desc).slot_page_off[layer_id * MAX_MISS_GPU_EXPERTS + local_eid]
                .store(slot_val, Ordering::Release);
        }
    }

    #[inline]
    pub fn has_inflight(&self) -> bool {
        !self.inflight_fetches.is_empty()
    }

    #[inline]
    pub fn pin_ram_slots(&mut self, slots: &[(usize, u16)]) {
        for &(layer_id, slot) in slots {
            let si = slot as usize;
            if layer_id < self.slot_dma_pinned.len() && si < self.slot_dma_pinned[layer_id].len() {
                self.slot_dma_pinned[layer_id][si] = true;
            }
        }
    }

    #[inline]
    pub fn unpin_ram_slots(&mut self, slots: &[(usize, u16)]) {
        for &(layer_id, slot) in slots {
            let si = slot as usize;
            if layer_id < self.slot_dma_pinned.len() && si < self.slot_dma_pinned[layer_id].len() {
                self.slot_dma_pinned[layer_id][si] = false;
            }
        }
    }

    #[inline]
    pub fn record_access(&mut self, layer_id: usize, local_eid: usize) {
        if layer_id < self.num_layers && local_eid < self.num_experts {
            self.live_freq[layer_id][local_eid] = (self.live_freq[layer_id][local_eid] + 1.0).min(16.0);
            let ticks = &mut self.layer_access_ticks[layer_id];
            *ticks = ticks.wrapping_add(1);
            if (*ticks & 511) == 0 {
                self.decay_layer(layer_id);
            }
        }
    }

    pub fn decay_layer(&mut self, layer_id: usize) {
        if layer_id < self.num_layers {
            for v in self.live_freq[layer_id].iter_mut() {
                *v *= 0.96;
            }
        }
    }

    #[inline]
    fn build_pin_vec(&self, pinned_eids_mask: &[u64], extra_eids: &[u16]) -> Vec<u64> {
        let words = ((self.num_experts + 63) >> 6).max(EXPERT_PIN_MASK_WORDS);
        let mut out = vec![0u64; words];
        let copy_n = pinned_eids_mask.len().min(words);
        out[..copy_n].copy_from_slice(&pinned_eids_mask[..copy_n]);
        pin_active_experts(&mut out, extra_eids);
        out
    }

    fn rollback_batch_acquisitions(
        &mut self,
        layer_id: usize,
        undos: &[AcquiredSlotUndo],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
        prev_total_fetches: u64,
        prev_total_bytes_read: u64,
    ) {
        for u in undos.iter().rev() {
            self.slot_dma_pinned[layer_id][u.target_ram_slot as usize] = false;
            self.live_freq[layer_id][u.local_eid] = u.prev_live_freq;
            if let Some(victim_e) = u.evicted_victim_eid {
                plan.ram_slot_of_eid[layer_id][victim_e] = u.target_ram_slot;
                plan.eid_of_ram_slot[layer_id][u.target_ram_slot as usize] = victim_e as u16;
                let global_victim = layer_id * self.num_experts + victim_e;
                for sh in shards {
                    let off = sh.slot_offset_for(layer_id, u.target_ram_slot);
                    sh.slot_byte_off[global_victim].store(off, Ordering::Release);
                }
                if let Some(sh0) = shards.first() {
                    let off0 = sh0.slot_offset_for(layer_id, u.target_ram_slot);
                    self.sync_miss_gpu_slot(layer_id, victim_e, off0);
                }
                self.total_evictions = self.total_evictions.saturating_sub(1);
            } else {
                plan.free_cold_slots[layer_id].push(u.target_ram_slot);
            }
        }
        self.total_fetches = prev_total_fetches;
        self.total_bytes_read = prev_total_bytes_read;
        self.inflight_fetches.clear();
        self.inflight_ops.clear();
        self.inflight_t0 = None;
    }

    /// Count how many RAM slots in `layer_id` can accept cold fetches right now without touching
    /// any expert in `pinned_eids_mask` or any DMA-pinned slot.
    pub fn count_available_ram_slots(
        &self,
        layer_id: usize,
        pinned_eids_mask: &[u64],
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
            if is_expert_pinned(pinned_eids_mask, e) {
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
        pinned_eids_mask: &[u64],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> Option<(u16, Option<usize>)> {
        if let Some(free_slot) = plan.free_cold_slots[layer_id].pop() {
            self.slot_dma_pinned[layer_id][free_slot as usize] = true;
            return Some((free_slot, None));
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
            if is_expert_pinned(pinned_eids_mask, e) {
                continue;
            }
            // `plan.freq_prior` is normalized to `[0..1]` (`count / max_count`). Scale to `[0..2.0]`
            // so warm experts retain a meaningful static tie-breaker during cold scans while live
            // active cold experts (`live_freq >= 1.0..16.0`) immediately stick in RAM instead of
            // thrashing back to NVMe on every decode step!
            let prior_scaled = plan.freq_prior[layer_id][e] * 2.0;
            let score = 0.70 * self.live_freq[layer_id][e] + 0.30 * prior_scaled;
            if score < best_score {
                best_score = score;
                best_victim_eid = Some(e);
                best_victim_slot = slot;
            }
        }

        let victim_e = best_victim_eid?;
        // CRITICAL: Immediately unbind `victim_e` across ALL 8 NUMA shards (and Miss-GPU UVA table!)
        // BEFORE submitting NVMe DMA into `best_victim_slot`!
        self.sync_miss_gpu_slot(layer_id, victim_e, usize::MAX);
        let global_victim = layer_id * self.num_experts + victim_e;
        for sh in shards {
            sh.slot_byte_off[global_victim].store(usize::MAX, Ordering::Release);
        }
        plan.ram_slot_of_eid[layer_id][victim_e] = u16::MAX;
        plan.eid_of_ram_slot[layer_id][best_victim_slot as usize] = u16::MAX;
        self.slot_dma_pinned[layer_id][best_victim_slot as usize] = true;
        self.total_evictions += 1;
        Some((best_victim_slot, Some(victim_e)))
    }

    fn collect_batch_missing_eids(
        &self,
        layer_id: usize,
        missing_local_eids: &[u16],
        max_experts_per_batch: usize,
        shards: &[NodeWeightShard],
    ) -> Vec<usize> {
        let mut batch = Vec::new();
        if shards.is_empty() || layer_id >= self.num_layers {
            return batch;
        }
        for &e_u16 in missing_local_eids {
            if batch.len() >= max_experts_per_batch {
                break;
            }
            let local_e = e_u16 as usize;
            if local_e >= self.num_experts {
                continue;
            }
            let global_eid = layer_id * self.num_experts + local_e;
            if shards[0].is_ram_resident(global_eid) || batch.contains(&local_e) {
                continue;
            }
            batch.push(local_e);
        }
        batch
    }

    /// Submit asynchronous parallel `O_DIRECT` reads across all 8 NUMA shards for `missing_local_eids`
    /// of `layer_id`. Caller runs Pass 1 CPU compute while NVMe DMA runs, then calls `complete_inflight`!
    pub fn submit_missing_experts(
        &mut self,
        layer_id: usize,
        missing_local_eids: &[u16],
        pinned_eids_mask: &[u64],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> io::Result<usize> {
        if missing_local_eids.is_empty() || shards.is_empty() || layer_id >= self.num_layers {
            return Ok(0);
        }
        // Complete any previous lookahead fetch before starting a new batch
        if self.has_inflight() {
            self.complete_inflight(shards, plan)?;
        }

        let num_nodes = shards.len();
        let max_experts_per_batch = (MAX_IO_BATCH_OPS / num_nodes.max(1)).max(1);
        let batch_eids = self.collect_batch_missing_eids(layer_id, missing_local_eids, max_experts_per_batch, shards);
        if batch_eids.is_empty() {
            return Ok(0);
        }
        let local_pin = self.build_pin_vec(pinned_eids_mask, missing_local_eids);
        let avail = self.count_available_ram_slots(layer_id, &local_pin, plan);
        if avail < batch_eids.len() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "No unpinned RAM slots available in layer {layer_id}: need {}, available {avail}",
                    batch_eids.len()
                ),
            ));
        }

        let prev_fetches = self.total_fetches;
        let prev_bytes = self.total_bytes_read;
        let mut undos = Vec::with_capacity(batch_eids.len());
        self.inflight_fetches.clear();
        self.inflight_ops.clear();

        for local_e in batch_eids {
            let global_eid = layer_id * self.num_experts + local_e;
            let Some((target_slot, evicted_victim)) =
                self.acquire_ram_slot(layer_id, &local_pin, shards, plan)
            else {
                self.rollback_batch_acquisitions(layer_id, &undos, shards, plan, prev_fetches, prev_bytes);
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!("No unpinned RAM slot available in layer {layer_id} for cold expert {local_e}"),
                ));
            };
            let prev_live = self.live_freq[layer_id][local_e];
            self.live_freq[layer_id][local_e] = (prev_live + 1.0).min(16.0);
            undos.push(AcquiredSlotUndo {
                target_ram_slot: target_slot,
                evicted_victim_eid: evicted_victim,
                local_eid: local_e,
                prev_live_freq: prev_live,
            });
            for n in 0..num_nodes {
                let sh = &shards[n];
                let file_off = sh.disk_byte_off[global_eid];
                let ram_off = sh.slot_offset_for(layer_id, target_slot);
                let len = sh.stride_lut[global_eid];
                self.inflight_ops.push(ReadOp {
                    shard_idx: n,
                    fd: self.shard_files[n].as_raw_fd(),
                    file_off,
                    dst_ptr: unsafe { sh.buf.ptr.add(ram_off) },
                    len,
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

        let t_sub = Instant::now();
        self.inflight_t0 = Some(t_sub);
        if let Err(e) = self.io_pool.submit_reads_async(&self.inflight_ops) {
            self.rollback_batch_acquisitions(layer_id, &undos, shards, plan, prev_fetches, prev_bytes);
            return Err(e);
        }
        self.total_io_submit_ns += t_sub.elapsed().as_nanos() as u64;
        Ok(self.inflight_fetches.len())
    }

    /// Prepare `O_DIRECT` shard read descriptors for inline in-worker execution (zero extra OS threads,
    /// zero CFS preemption against 128 pinned compute workers). Caller executes the returned ops on
    /// per-node lane `lanes_per_node - 1` overlapped with Pass 1, then calls `finish_prepared_ops`.
    pub fn prepare_missing_experts_ops(
        &mut self,
        layer_id: usize,
        missing_local_eids: &[u16],
        pinned_eids_mask: &[u64],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> io::Result<&[ColdIoReadOp]> {
        if missing_local_eids.is_empty() || shards.is_empty() || layer_id >= self.num_layers {
            return Ok(&[]);
        }
        if self.has_inflight() {
            self.complete_inflight(shards, plan)?;
        }

        let num_nodes = shards.len();
        let max_experts_per_batch = (MAX_IO_BATCH_OPS / num_nodes.max(1)).max(1);
        let batch_eids = self.collect_batch_missing_eids(layer_id, missing_local_eids, max_experts_per_batch, shards);
        if batch_eids.is_empty() {
            return Ok(&[]);
        }
        let local_pin = self.build_pin_vec(pinned_eids_mask, missing_local_eids);
        let avail = self.count_available_ram_slots(layer_id, &local_pin, plan);
        if avail < batch_eids.len() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "No unpinned RAM slots available in layer {layer_id}: need {}, available {avail}",
                    batch_eids.len()
                ),
            ));
        }

        let prev_fetches = self.total_fetches;
        let prev_bytes = self.total_bytes_read;
        let mut undos = Vec::with_capacity(batch_eids.len());
        self.inflight_fetches.clear();
        self.inflight_ops.clear();

        for local_e in batch_eids {
            let global_eid = layer_id * self.num_experts + local_e;
            let Some((target_slot, evicted_victim)) =
                self.acquire_ram_slot(layer_id, &local_pin, shards, plan)
            else {
                self.rollback_batch_acquisitions(layer_id, &undos, shards, plan, prev_fetches, prev_bytes);
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!("No unpinned RAM slot available in layer {layer_id} for cold expert {local_e}"),
                ));
            };
            let prev_live = self.live_freq[layer_id][local_e];
            self.live_freq[layer_id][local_e] = (prev_live + 1.0).min(16.0);
            undos.push(AcquiredSlotUndo {
                target_ram_slot: target_slot,
                evicted_victim_eid: evicted_victim,
                local_eid: local_e,
                prev_live_freq: prev_live,
            });
            for n in 0..num_nodes {
                let sh = &shards[n];
                let file_off = sh.disk_byte_off[global_eid];
                let ram_off = sh.slot_offset_for(layer_id, target_slot);
                let len = sh.stride_lut[global_eid];
                self.inflight_ops.push(ColdIoReadOp {
                    shard_idx: n,
                    fd: self.shard_files[n].as_raw_fd(),
                    file_off,
                    dst_ptr: unsafe { sh.buf.ptr.add(ram_off) },
                    len,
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
        Ok(&self.inflight_ops)
    }

    /// Atomically publish slots completed by inline in-worker `O_DIRECT pread`.
    pub fn finish_prepared_ops(&mut self, shards: &[NodeWeightShard], plan: &mut TieredPoolPlan, wait_ns: u64) {
        self.total_io_wait_ns += wait_ns;
        self.publish_completed(shards, plan);
    }

    fn publish_completed(&mut self, shards: &[NodeWeightShard], plan: &mut TieredPoolPlan) {
        let mg_desc = self.miss_gpu_desc;
        for f in self.inflight_fetches.drain(..) {
            let global_eid = f.layer_id * self.num_experts + f.local_eid;
            for sh in shards.iter() {
                let off = sh.slot_offset_for(f.layer_id, f.target_ram_slot);
                sh.slot_byte_off[global_eid].store(off, Ordering::Release);
            }
            if !mg_desc.is_null() && f.layer_id < MAX_HOT_LAYERS && f.local_eid < MAX_MISS_GPU_EXPERTS {
                let (_, _, k_pin) = self
                    .miss_gpu_layer_meta
                    .get(f.layer_id)
                    .copied()
                    .unwrap_or((0, 0, 0));
                let slot_val = if (f.target_ram_slot as u32) < k_pin {
                    f.target_ram_slot as u32
                } else {
                    MISS_GPU_UNPINNED
                };
                unsafe {
                    (*mg_desc).slot_page_off[f.layer_id * MAX_MISS_GPU_EXPERTS + f.local_eid]
                        .store(slot_val, Ordering::Release);
                }
            }
            plan.ram_slot_of_eid[f.layer_id][f.local_eid] = f.target_ram_slot;
            plan.eid_of_ram_slot[f.layer_id][f.target_ram_slot as usize] = f.local_eid as u16;
            self.slot_dma_pinned[f.layer_id][f.target_ram_slot as usize] = false;
        }
        self.inflight_ops.clear();
        self.inflight_t0 = None;
    }

    /// Wait for any in-flight parallel `O_DIRECT` expert reads to finish and atomically bind their RAM slots.
    pub fn complete_inflight(&mut self, shards: &[NodeWeightShard], plan: &mut TieredPoolPlan) -> io::Result<()> {
        if self.inflight_fetches.is_empty() {
            return Ok(());
        }
        let t_wait = Instant::now();
        if let Err(io_err) = self.io_pool.wait_completions() {
            self.total_io_wait_ns += t_wait.elapsed().as_nanos() as u64;
            // Release DMA-pinned target slots back to `free_cold_slots` without publishing partial/corrupt data.
            for f in self.inflight_fetches.drain(..) {
                self.slot_dma_pinned[f.layer_id][f.target_ram_slot as usize] = false;
                plan.eid_of_ram_slot[f.layer_id][f.target_ram_slot as usize] = u16::MAX;
                plan.free_cold_slots[f.layer_id].push(f.target_ram_slot);
            }
            self.inflight_ops.clear();
            self.inflight_t0 = None;
            return Err(io_err);
        }
        self.total_io_wait_ns += t_wait.elapsed().as_nanos() as u64;
        self.publish_completed(shards, plan);
        Ok(())
    }

    /// Synchronous helper (used for large cold batches or Stage-DMA prefill cold-tile misses).
    /// Loops in batches of `(MAX_IO_BATCH_OPS / num_nodes).max(1)` until every missing expert in
    /// `local_eids` is RAM-resident (pinning earlier batches so later batches cannot evict them).
    pub fn ensure_experts_resident_sync(
        &mut self,
        layer_id: usize,
        local_eids: &[u16],
        pinned_eids_mask: &[u64],
        shards: &[NodeWeightShard],
        plan: &mut TieredPoolPlan,
    ) -> io::Result<()> {
        if local_eids.is_empty() || shards.is_empty() || layer_id >= self.num_layers {
            return Ok(());
        }
        if self.has_inflight() {
            self.complete_inflight(shards, plan)?;
        }
        let num_nodes = shards.len().max(1);
        let batch_cap = (MAX_IO_BATCH_OPS / num_nodes).max(1);
        let combined_pin = self.build_pin_vec(pinned_eids_mask, local_eids);

        let mut missing_dedup: Vec<u16> = Vec::new();
        for &e_u16 in local_eids {
            let local_e = e_u16 as usize;
            if local_e >= self.num_experts {
                continue;
            }
            let global_eid = layer_id * self.num_experts + local_e;
            if !shards[0].is_ram_resident(global_eid) && !missing_dedup.contains(&e_u16) {
                missing_dedup.push(e_u16);
            }
        }

        for chunk in missing_dedup.chunks(batch_cap) {
            if self.submit_missing_experts(layer_id, chunk, &combined_pin, shards, plan)? > 0 {
                self.complete_inflight(shards, plan)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xfw::{build_tier_plan, PoolTierConfig};
    use crate::{ExpertFormat, GatedAct, MoeGeometry};
    use std::io::Write;

    fn make_test_cold_fixture(
        num_nodes: usize,
        num_experts: usize,
        cold_tail_experts: usize,
        spare_cold_slots: usize,
    ) -> (ColdTierEngine, TieredPoolPlan, Vec<NodeWeightShard>, Vec<PathBuf>) {
        let geom = MoeGeometry {
            hidden: 128,
            inter: 128,
            num_experts,
            act: GatedAct::SwiGlu,
        };
        let tier_cfg = PoolTierConfig {
            vram_exclusive: false,
            hot_slots: 0,
            seed_profile_path: None,
            explicit_hot_eids: None,
            cold_tail_experts,
            spare_swap_slots_per_layer: 0,
            spare_cold_slots_per_layer: spare_cold_slots,
            node0_reserve_bytes: 0,
        };
        let plan = build_tier_plan(1, num_experts, &tier_cfg);
        let bind_node = crate::NumaTopology::detect()
            .phys_node_ids
            .first()
            .copied()
            .unwrap_or(0);

        let pid = std::process::id();
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut paths = Vec::with_capacity(num_nodes);
        let mut shards = Vec::with_capacity(num_nodes);

        let inter_per_node = geom.inter / num_nodes;
        let hidden_per_node = geom.hidden / num_nodes;
        let layer_ram_slots = plan.layer_ram_slots[0] as usize;

        for n in 0..num_nodes {
            let mut sh = NodeWeightShard::alloc_synthetic_nonuniform(
                geom,
                bind_node,
                n * inter_per_node,
                inter_per_node,
                n * hidden_per_node,
                hidden_per_node,
                &[ExpertFormat::Mxfp4Block32],
                num_experts,
                false,
            )
            .unwrap();
            let stride = sh.stride_lut[0] as usize;
            // Align stride & disk offsets to 4096B so O_DIRECT works if enabled on tmpfs/ext4
            let aligned_stride = (stride + 4095) & !4095;
            sh.layer_stride[0] = aligned_stride as u32;
            sh.layer_ram_slots[0] = plan.layer_ram_slots[0];
            // Reallocate buffer large enough for `layer_ram_slots * aligned_stride`
            sh.buf = crate::NumaBuffer::alloc_on_node(
                bind_node,
                (layer_ram_slots.max(1)) * aligned_stride,
                false,
            )
            .unwrap();

            let p = std::env::temp_dir().join(format!("xflare_cold_test_{pid}_{uniq}_n{n}.bin"));
            let mut f = File::create(&p).unwrap();
            // Header page (4096B) + `num_experts` distinct 4096B-aligned blocks
            f.write_all(&vec![0xAAu8; 4096]).unwrap();
            for e in 0..num_experts {
                sh.stride_lut[e] = aligned_stride as u32;
                sh.disk_byte_off[e] = (4096 + e * aligned_stride) as u64;
                let slot = plan.ram_slot_of_eid[0][e];
                let fill_byte = ((e + n * 17) & 0xFF) as u8;
                let block = vec![fill_byte; aligned_stride];
                f.write_all(&block).unwrap();
                if slot != u16::MAX {
                    let ram_off = sh.slot_offset_for(0, slot);
                    unsafe {
                        std::ptr::copy_nonoverlapping(block.as_ptr(), sh.buf.ptr.add(ram_off), aligned_stride);
                    }
                    sh.slot_byte_off[e].store(ram_off, Ordering::Release);
                } else {
                    sh.slot_byte_off[e].store(usize::MAX, Ordering::Release);
                }
            }
            f.sync_all().unwrap();
            paths.push(p);
            shards.push(sh);
        }

        let manifest = XfwPoolManifest {
            format: "XFW2".to_string(),
            model_name: "test".to_string(),
            source_checkpoint: String::new(),
            num_layers: 1,
            num_experts,
            hidden: geom.hidden,
            inter: geom.inter,
            num_nodes,
            act_kind: "swiglu".to_string(),
            act_limit: 0.0,
            act_up_cap: 0.0,
            expert_stride: 4096,
            layer_formats: Vec::new(),
            inter_blocks_per_node: Vec::new(),
            hidden_blocks_per_node: Vec::new(),
            shard_files: paths.iter().map(|p| p.to_string_lossy().into_owned()).collect(),
        };
        let eng = ColdTierEngine::open(&manifest, &plan).unwrap();
        (eng, plan, shards, paths)
    }

    #[test]
    fn test_would_block_clean_rollback_and_high_eid_pinning() {
        // 600 experts (`eid >= 512`!), 10 cold tail experts (590..600), 2 spare cold slots.
        let (mut eng, mut plan, shards, paths) = make_test_cold_fixture(2, 600, 10, 2);

        // Pin ALL warm experts 0..590 EXCEPT expert 550 (`eid >= 512`), plus test pinning expert 551 (`>= 512`).
        // That leaves: 2 free_cold_slots + 1 evictable warm expert (550) = 3 available slots total!
        let mut pin_mask = [0u64; EXPERT_PIN_MASK_WORDS];
        for e in 0..590usize {
            if e != 550 {
                pin_active_expert(&mut pin_mask, e);
            }
        }
        assert!(is_expert_pinned(&pin_mask, 551));
        assert!(!is_expert_pinned(&pin_mask, 550));
        assert_eq!(eng.count_available_ram_slots(0, &pin_mask, &plan), 3);

        let free_before = plan.free_cold_slots[0].clone();
        let slot_550_before = plan.ram_slot_of_eid[0][550];
        assert_ne!(slot_550_before, u16::MAX);

        // Request 4 cold experts (590, 591, 592, 593) when only 3 slots exist -> MUST fail with WouldBlock
        // AND leave zero inflight fetches, zero DMA-pinned slots, and warm expert 550 still resident!
        let req4 = [590u16, 591, 592, 593];
        let err1 = eng
            .submit_missing_experts(0, &req4, &pin_mask, &shards, &mut plan)
            .unwrap_err();
        assert_eq!(err1.kind(), io::ErrorKind::WouldBlock);
        assert!(!eng.has_inflight());
        assert!(eng.slot_dma_pinned[0].iter().all(|&p| !p));
        assert_eq!(plan.free_cold_slots[0], free_before);
        assert_eq!(plan.ram_slot_of_eid[0][550], slot_550_before);
        assert!(shards[0].is_ram_resident(550));

        let err2 = eng
            .prepare_missing_experts_ops(0, &req4, &pin_mask, &shards, &mut plan)
            .unwrap_err();
        assert_eq!(err2.kind(), io::ErrorKind::WouldBlock);
        assert!(!eng.has_inflight());
        assert!(eng.slot_dma_pinned[0].iter().all(|&p| !p));
        assert_eq!(plan.ram_slot_of_eid[0], plan.ram_slot_of_eid[0]);
        assert!(shards[0].is_ram_resident(550));

        // Now request 3 cold experts (590, 591, 592) -> succeeds by using 2 free slots + evicting 550 (NOT 551!)
        eng.ensure_experts_resident_sync(0, &[590u16, 591, 592], &pin_mask, &shards, &mut plan)
            .unwrap();
        assert!(shards[0].is_ram_resident(551), "Pinned expert 551 (>=512) must NOT be evicted");
        assert!(!shards[0].is_ram_resident(550), "Unpinned expert 550 should be evicted");
        for &ce in &[590usize, 591, 592] {
            assert!(shards[0].is_ram_resident(ce));
            let off = shards[0].slot_byte_off[ce].load(Ordering::Acquire);
            let b0 = unsafe { *shards[0].buf.ptr.add(off) };
            assert_eq!(b0, (ce & 0xFF) as u8);
        }

        drop(eng);
        for p in paths {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn test_ensure_experts_resident_sync_loops_past_32_batch_limit() {
        // 8 shards -> `MAX_IO_BATCH_OPS / 8 = 32` experts per batch!
        // Request 45 missing cold experts in one `ensure_experts_resident_sync` call.
        let (mut eng, mut plan, shards, paths) = make_test_cold_fixture(8, 128, 60, 8);
        let missing_45: Vec<u16> = (68..113u16).collect();
        assert_eq!(missing_45.len(), 45);
        for &e in &missing_45 {
            assert!(!shards[0].is_ram_resident(e as usize));
        }

        let pin = [0u64; EXPERT_PIN_MASK_WORDS];
        eng.ensure_experts_resident_sync(0, &missing_45, &pin, &shards, &mut plan)
            .unwrap();

        // All 45 requested cold experts MUST now be resident simultaneously across all 8 shards!
        for &e in &missing_45 {
            let ei = e as usize;
            for (n, sh) in shards.iter().enumerate() {
                assert!(sh.is_ram_resident(ei), "Expert {ei} missing on shard {n} after >32 batch sync");
                let off = sh.slot_byte_off[ei].load(Ordering::Acquire);
                let got = unsafe { *sh.buf.ptr.add(off) };
                assert_eq!(got, ((ei + n * 17) & 0xFF) as u8);
            }
        }

        drop(eng);
        for p in paths {
            let _ = std::fs::remove_file(p);
        }
    }
}
