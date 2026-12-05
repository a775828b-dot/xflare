//! Model-agnostic NUMA-sharded AVX-512 (BF16 + VBMI) MXFP4/MXFP8 MoE CPU engine.
//!
//! Architecture invariants:
//! - Zero model-specific hardcoding: parameterized by `(hidden, inter, num_experts, act)`.
//! - Single-stream 64B-aligned cacheline-interleaved layout per Gate+Up row (`[sg|su|interleaved gate/up]`)
//!   and sequential Down row (`[sd|down]`), keeping 1 hardware prefetch stream per worker thread.
//! - Two-phase NUMA execution with explicit cross-NUMA barrier:
//!   Phase A: Gate/Up sharded over `I / num_nodes` -> Clamped SwiGLU -> shared BF16 intermediate `[G, I]`
//!   Barrier: Atomic generation sync across all NUMA node leaders (`~2-4 us`)
//!   Phase B: Down sharded over `H / num_nodes` -> lock-free write to disjoint `H / num_nodes` output slices
//! - Exact MXFP8 (block-32 E4M3 + UE8M0) -> BF16 activation unpack matching SM120 b12x inputs.
//! - Zen 4 Victim-L3 protection: optional NTA prefetch/stream for unpredicted cold experts,
//!   and dedicated `prestash_l3` routine for attention-window L3 pre-stashing (T0.4).

#![allow(clippy::too_many_arguments)]

pub mod mailbox;
pub mod stage;
pub mod swap;
pub mod xfw;

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::arch::x86_64::*;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

pub const MAX_NODES: usize = 16;
pub const MAX_TOKENS: usize = 256;
pub const MAX_ROUTES: usize = 1536; // 256 tokens * 6 top_k max

/// Activation function kind (model-agnostic).
#[derive(Clone, Copy, Debug)]
pub enum GatedAct {
    SwiGlu,
    /// DeepSeek V4 Clamped SwiGLU: up clamped to [-limit, limit], gate clamped to (-inf, limit].
    ClampedSwiGlu { limit: f32 },
}

/// Model-agnostic geometry for an MoE layer.
#[derive(Clone, Copy, Debug)]
pub struct MoeGeometry {
    pub hidden: usize,
    pub inter: usize,
    pub num_experts: usize,
    pub act: GatedAct,
}

impl MoeGeometry {
    #[inline]
    pub const fn gate_up_row_bytes(&self) -> usize {
        // [sg: H/32] + [su: H/32] + [interleaved (16B gate, 16B up) * (H/32)]
        // For H=5120: 160 + 160 + 5120 = 5440 B (exact 64B multiple, 0 padding!)
        (self.hidden / 32) * 2 + self.hidden
    }

    #[inline]
    pub const fn down_row_bytes(&self) -> usize {
        // [sd: I/32] + [down: I/2]
        // For I=2304: 72 + 1152 = 1224 B (0 padding!)
        (self.inter / 32) + (self.inter / 2)
    }

    #[inline]
    pub const fn expert_bytes(&self) -> usize {
        self.inter * self.gate_up_row_bytes() + self.hidden * self.down_row_bytes()
    }
}

/// A single routed (expert, token, weight) assignment sent to the CPU engine.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuRoute {
    pub expert_id: u16,
    pub token_id: u8,
    pub flags: u8, // bit 0: 1 = L3 pre-stashed (temporal read), 0 = cold DDR5 (optional NTA)
    pub weight: f32,
}

/// Grouped expert execution unit: up to `MAX_GROUP_M` tokens sharing one expert.
const MAX_GROUP_M: usize = 8;

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct ExpertGroup {
    expert_id: u16,
    m: u8,
    is_l3_hot: u8,
    row_base: u16, // offset in intermediate buffer `mid[row_base..row_base+m]`
    tokens: [u8; MAX_GROUP_M],
    weights: [f32; MAX_GROUP_M],
}

/// Precomputed BF16 lookup table for MXFP4: `MXFP4_BF16_LUT[ue8m0_scale][e2m1_nibble]`.
/// Each scale entry is 32 bytes (16 x u16 BF16), fitting in half a ZMM register for single-source `vpermb`!
#[repr(C, align(64))]
struct Mxfp4Lut {
    tbl: [[u16; 16]; 256],
}

const fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let round = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (round >> 16) as u16
}

const fn build_mxfp4_lut() -> Mxfp4Lut {
    const FP4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut tbl = [[0u16; 16]; 256];
    let mut s = 0usize;
    while s < 255 {
        let scale_f32 = if s == 0 {
            f32::from_bits(1u32 << 23) * 0.5 // 2^-127
        } else {
            f32::from_bits((s as u32) << 23)
        };
        let mut q = 0usize;
        while q < 16 {
            tbl[s][q] = f32_to_bf16(scale_f32 * FP4[q]);
            q += 1;
        }
        s += 1;
    }
    Mxfp4Lut { tbl }
}

static MXFP4_LUT: Mxfp4Lut = build_mxfp4_lut();

#[repr(C, align(64))]
struct Aligned64Bytes([u8; 64]);

const fn build_vbmi_shift() -> Aligned64Bytes {
    let mut t = [0u8; 64];
    let mut b = 0usize;
    while b < 64 {
        let j = b / 2;
        t[b] = ((8 * ((j / 2) % 8) + 4 * (j % 2) + 63) & 63) as u8;
        b += 1;
    }
    Aligned64Bytes(t)
}

const fn build_vbmi_select() -> Aligned64Bytes {
    let mut t = [0u8; 64];
    let mut b = 0usize;
    while b < 64 {
        t[b] = (b % 2) as u8;
        b += 1;
    }
    Aligned64Bytes(t)
}

static VBMI_SHIFT: Aligned64Bytes = build_vbmi_shift();
static VBMI_SELECT: Aligned64Bytes = build_vbmi_select();

/// Ultra-fast 4-instruction AVX-512 VBMI MXFP4 unpacker (32 weights -> 1 ZMM BF16 in natural order 0..31):
/// `vpermq` + `vpmultishiftqb` + `vpternlogd` + `vpermb` (only 2 shuffle uops/block, 16+ GB/s/core on Zen 4!).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn unpack_mxfp4_32_vbmi(
    p: *const u8,
    scale: u8,
    qperm: __m512i,
    shift_tbl: __m512i,
    sel_tbl: __m512i,
    mask1e: __m512i,
) -> __m512bh {
    unsafe {
        let raw = _mm512_castsi128_si512(_mm_loadu_si128(p as *const __m128i));
        let v = _mm512_permutexvar_epi64(qperm, raw);
        let shifted = _mm512_multishift_epi64_epi8(shift_tbl, v);
        let idx = _mm512_ternarylogic_epi32(shifted, mask1e, sel_tbl, 0xEA); // (a & b) | c
        let lut = _mm512_castsi256_si512(
            _mm256_load_si256(MXFP4_LUT.tbl[scale as usize].as_ptr() as *const __m256i),
        );
        std::mem::transmute::<__m512i, __m512bh>(_mm512_permutexvar_epi8(idx, lut))
    }
}

/// Guided dynamic row-range claimer: starts with long contiguous chunks (`remaining / (2 * lanes)`)
/// to saturate DDR5 row buffers & Zen 4 L2 stream prefetchers, shrinking to `grain` at the tail.
#[inline(always)]
fn claim_guided(counter: &AtomicI32, total: usize, grain: usize, unit: usize, lanes: usize) -> Option<(usize, usize)> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if (cur as usize) >= total {
            return None;
        }
        let rem = total - (cur as usize);
        let raw = (rem / (2 * lanes).max(1)) / unit * unit;
        let size = raw.max(grain).min(rem);
        let next = (cur as usize + size) as i32;
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((cur as usize, cur as usize + size)),
            Err(actual) => cur = actual,
        }
    }
}

/// Exact 32-wide block-32 MXFP8 (`E4M3FN + UE8M0`) -> BF16 decode in natural order 0..31.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
pub unsafe fn unpack_mxfp8_32_to_bf16_evenodd(p: *const u8, scale: u8, dst: *mut u16) {
    unsafe {
        unpack_mxfp8_32_to_bf16(p, scale, dst);
    }
}

/// Convert `len` FP32 values -> BF16 using AVX-512 BF16 (`vcvtne2ps2bf16` / `vcvtneps2bf16`).
#[inline]
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn pack_f32_to_bf16_avx512(src: *const f32, dst: *mut u16, len: usize) {
    unsafe {
        let mut i = 0usize;
        while i + 32 <= len {
            let a = _mm512_loadu_ps(src.add(i));
            let b = _mm512_loadu_ps(src.add(i + 16));
            let packed = _mm512_cvtne2ps_pbh(b, a);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(packed));
            i += 32;
        }
        if i + 16 <= len {
            let a = _mm512_loadu_ps(src.add(i));
            let packed = _mm512_cvtneps_pbh(a);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, std::mem::transmute::<__m256bh, __m256i>(packed));
            i += 16;
        }
        while i < len {
            *dst.add(i) = f32_to_bf16(*src.add(i));
            i += 1;
        }
    }
}

/// Exact 32-wide block-32 MXFP8 (`E4M3FN + UE8M0`) -> BF16 decode (9 AVX-512 instructions, zero vpermw).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
pub unsafe fn unpack_mxfp8_32_to_bf16(p: *const u8, scale: u8, dst: *mut u16) {
    unsafe {
        let sc = scale as i32;
        if (10..=246).contains(&sc) {
            let raw = _mm256_loadu_si256(p as *const __m256i);
            let mask7f = _mm256_set1_epi8(0x7F);
            let mag = _mm256_and_si256(raw, mask7f);
            let idx = _mm256_adds_epu8(mag, _mm256_set1_epi8(120));
            let delta_tbl = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 0, -17, -10, -7, -4, -3, -2, -1,
                0, 0, 0, 0, 0, 0, 0, 0, 0, -17, -10, -7, -4, -3, -2, -1,
            );
            let adj8 = _mm256_add_epi8(mag, _mm256_shuffle_epi8(delta_tbl, idx));
            let valid = _mm256_test_epi8_mask(mag, mag) & _mm256_cmpneq_epi8_mask(mag, mask7f);
            let neg = (_mm256_movepi8_mask(raw) as u32) & valid;
            let shifted = _mm512_slli_epi16(_mm512_cvtepi8_epi16(adj8), 4);
            let bias = _mm512_set1_epi16(((sc - 7) << 7) as i16);
            let val = _mm512_maskz_add_epi16(valid, shifted, bias);
            let signed = _mm512_mask_add_epi16(val, neg, val, _mm512_set1_epi16(-32768i16));
            _mm512_storeu_si512(dst as *mut __m512i, signed);
            return;
        }
        // Slow fallback for extreme exponent scales <10 or >246
        let sc_f32 = if sc == 0 { f32::from_bits(1u32 << 23) * 0.5 } else { f32::from_bits((sc as u32) << 23) };
        for i in 0..32 {
            let b = *p.add(i);
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let mag = b & 0x7F;
            let v = if mag == 0x7F {
                0.0f32
            } else if mag < 8 {
                sign * (mag as f32) * (1.0 / 512.0) * sc_f32
            } else {
                let e = (mag >> 3) as i32;
                let m = (mag & 7) as f32;
                sign * (1.0 + m / 8.0) * f32::from_bits(((e - 7 + 127) as u32) << 23) * sc_f32
            };
            *dst.add(i) = f32_to_bf16(v);
        }
    }
}

/// NUMA topology detected from `/sys/devices/system/node`.
#[derive(Clone, Debug)]
pub struct NumaTopology {
    pub num_nodes: usize,
    pub node_cpus: Vec<Vec<usize>>, // physical cores first, then SMT siblings
}

fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for c in lo..=hi {
                    out.push(c);
                }
            }
        } else if let Ok(c) = part.parse::<usize>() {
            out.push(c);
        }
    }
    out
}

impl NumaTopology {
    pub fn detect() -> Self {
        let mut node_cpus = Vec::new();
        for n in 0..MAX_NODES {
            let path = format!("/sys/devices/system/node/node{n}/cpulist");
            let Ok(text) = std::fs::read_to_string(&path) else {
                break;
            };
            let cpus = parse_cpu_list(&text);
            if cpus.is_empty() {
                break;
            }
            node_cpus.push(cpus);
        }
        assert!(!node_cpus.is_empty(), "No NUMA nodes detected");
        Self { num_nodes: node_cpus.len(), node_cpus }
    }
}

pub(crate) fn pin_current_thread(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// NUMA-bound 2MiB-hugepage-backed memory buffer (`mbind(MPOL_BIND)` + `MADV_HUGEPAGE`).
pub struct NumaBuffer {
    raw: *mut u8,
    raw_len: usize,
    pub ptr: *mut u8,
    pub len: usize,
    pub node: usize,
}

unsafe impl Send for NumaBuffer {}
unsafe impl Sync for NumaBuffer {}

impl NumaBuffer {
    pub fn alloc_on_node(node: usize, len: usize, use_hugetlb: bool) -> std::io::Result<Self> {
        Self::alloc_inner(node, len, use_hugetlb, true)
    }

    /// Allocate a `MPOL_BIND` + `MADV_HUGEPAGE` mapping without faulting pages yet so caller
    /// threads on the target NUMA node can fault + `O_DIRECT` DMA-fill sub-slices in parallel.
    pub fn alloc_on_node_unfaulted(node: usize, len: usize) -> std::io::Result<Self> {
        Self::alloc_inner(node, len, false, false)
    }

    fn alloc_inner(node: usize, len: usize, use_hugetlb: bool, populate: bool) -> std::io::Result<Self> {
        const TWO_MB: usize = 2 << 20;
        let aligned_len = (len + TWO_MB - 1) & !(TWO_MB - 1);
        let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        if use_hugetlb {
            flags |= libc::MAP_HUGETLB | (21 << libc::MAP_HUGE_SHIFT);
        }
        let map_len = if use_hugetlb { aligned_len } else { aligned_len + TWO_MB };
        let raw = unsafe {
            libc::mmap(ptr::null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0)
        };
        if raw == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let aligned_ptr = if use_hugetlb {
            raw as *mut u8
        } else {
            let addr = raw as usize;
            ((addr + TWO_MB - 1) & !(TWO_MB - 1)) as *mut u8
        };

        // Bind strictly to target NUMA node via Linux syscall SYS_mbind (MPOL_BIND = 2)
        let mask: u64 = 1u64 << node;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                aligned_ptr as *mut c_void,
                aligned_len,
                2i32, // MPOL_BIND
                &mask as *const u64,
                64usize,
                1u32, // MPOL_MF_STRICT
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::munmap(raw, map_len); }
            return Err(err);
        }

        if !use_hugetlb {
            unsafe {
                libc::madvise(aligned_ptr as *mut c_void, aligned_len, libc::MADV_HUGEPAGE);
                if populate {
                    // MADV_POPULATE_WRITE = 23 (Linux 5.14+)
                    if libc::madvise(aligned_ptr as *mut c_void, aligned_len, 23) != 0 {
                        for off in (0..aligned_len).step_by(4096) {
                            ptr::write_volatile(aligned_ptr.add(off), 0);
                        }
                    }
                }
            }
        } else if populate {
            unsafe {
                for off in (0..aligned_len).step_by(TWO_MB) {
                    ptr::write_volatile(aligned_ptr.add(off), 0);
                }
            }
        }

        Ok(Self { raw: raw as *mut u8, raw_len: map_len, ptr: aligned_ptr, len: aligned_len, node })
    }
}

impl Drop for NumaBuffer {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.raw as *mut c_void, self.raw_len);
        }
    }
}

/// Per-node weight shard for one MoE layer (or N experts in microbenchmark).
pub struct NodeWeightShard {
    pub buf: NumaBuffer,
    pub expert_stride: usize,
    pub gate_up_bytes_per_expert: usize,
    pub down_bytes_per_expert: usize,
    pub inter_per_node: usize,
    pub hidden_per_node: usize,
}

impl NodeWeightShard {
    pub fn alloc_synthetic(
        geom: MoeGeometry,
        num_nodes: usize,
        node: usize,
        num_experts: usize,
        use_hugetlb: bool,
    ) -> std::io::Result<Self> {
        let inter_per_node = geom.inter / num_nodes;
        let hidden_per_node = geom.hidden / num_nodes;
        let gu_bytes = inter_per_node * geom.gate_up_row_bytes();
        let dn_bytes = hidden_per_node * geom.down_row_bytes();
        // 64B-align each expert's shard
        let expert_stride = (gu_bytes + dn_bytes + 63) & !63;
        let total = expert_stride * num_experts;
        let buf = NumaBuffer::alloc_on_node(node, total, use_hugetlb)?;

        // Fill deterministic non-zero scales (UE8M0 = 124 -> 2^-3) & nibbles so no zero shortcuts occur
        unsafe {
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ ((node as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
            let words = std::slice::from_raw_parts_mut(buf.ptr as *mut u64, total / 8);
            for w in words.iter_mut() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Keep bytes in safe scale range 118..133 so scales are always normal BF16
                *w = (rng & 0x0F0F_0F0F_0F0F_0F0F) | 0x7676_7676_7676_7676;
            }
        }
        Ok(Self {
            buf,
            expert_stride,
            gate_up_bytes_per_expert: gu_bytes,
            down_bytes_per_expert: dn_bytes,
            inter_per_node,
            hidden_per_node,
        })
    }

    #[inline(always)]
    pub unsafe fn gate_up_ptr(&self, expert_id: usize) -> *const u8 {
        unsafe { self.buf.ptr.add(expert_id * self.expert_stride) }
    }

    #[inline(always)]
    pub unsafe fn down_ptr(&self, expert_id: usize) -> *const u8 {
        unsafe { self.buf.ptr.add(expert_id * self.expert_stride + self.gate_up_bytes_per_expert) }
    }
}

/// Cache-line padded atomic counter to avoid false sharing across 8 NUMA nodes.
#[repr(C, align(64))]
struct AlignedAtomicU64(AtomicU64);

#[repr(C, align(64))]
struct AlignedAtomicU32(AtomicU32);

#[repr(C, align(64))]
struct AlignedAtomicI32(AtomicI32);

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum TaskKind {
    MoeForward = 1,
    PrestashL3 = 2,
    EmptyPing = 3,
    StageB12xTile = 4,
    RepackSingleExpert = 5,
}

/// Shared execution context polled by all worker threads (spin-first, zero OS syscall during decode).
struct SharedExec {
    geom: MoeGeometry,
    num_nodes: usize,
    lanes_per_node: usize,
    use_nta_for_cold: AtomicBool,
    shutdown: AtomicBool,
    abort_prestash: AtomicBool,

    // Job doorbell (1 cache line)
    job_seq: AlignedAtomicU64,
    task_kind: AtomicU32,

    // Active job payload (written before job_seq.store(Release))
    num_tokens_active: AtomicU32,
    num_groups: AtomicU32,
    groups: [ExpertGroup; MAX_ROUTES],
    prestash_count: AtomicU32,
    prestash_experts: [u16; 32],
    // Phase 3 double-buffered GPU H2D staging parameters
    stage_count: AtomicU32,
    stage_experts: [u16; 32],
    stage_slab_ptr: AtomicU64,
    stage_layout: stage::StageSlabLayout,
    single_layout: stage::StageSlabLayout,

    // Input activations (unpacked BF16 [MAX_TOKENS, H]) and shared intermediate [MAX_ROUTES, I] BF16
    x_bf16: *mut u16,
    mid_bf16: *mut u16,
    // Output pointers (disjoint H/num_nodes slices per node!)
    out_f32: AtomicU64,
    out_bf16: AtomicU64, // optional: if non-zero, Phase B lanes zero out_f32 & pack directly -> out_bf16!

    // Per-node dynamic work claimers for Phase A (Gate/Up) & Phase B (Down)
    node_phase_a_next: [AlignedAtomicI32; MAX_NODES],
    node_phase_a_done_lanes: [AlignedAtomicU32; MAX_NODES],
    // Cross-NUMA Phase A completion flags (1 cache line per node)
    node_phase_a_seq: [AlignedAtomicU64; MAX_NODES],

    node_phase_b_next: [AlignedAtomicI32; MAX_NODES],
    node_phase_b_done_lanes: [AlignedAtomicU32; MAX_NODES],
    node_done_seq: [AlignedAtomicU64; MAX_NODES],

    // Shards per NUMA node
    shards: Vec<NodeWeightShard>,
}

unsafe impl Send for SharedExec {}
unsafe impl Sync for SharedExec {}

impl Drop for SharedExec {
    fn drop(&mut self) {
        unsafe {
            let x_layout = Layout::from_size_align(MAX_TOKENS * self.geom.hidden * 2, 64).unwrap();
            dealloc(self.x_bf16 as *mut u8, x_layout);
            let m_layout = Layout::from_size_align(MAX_ROUTES * self.geom.inter * 2, 64).unwrap();
            dealloc(self.mid_bf16 as *mut u8, m_layout);
        }
    }
}

#[inline(always)]
fn fast_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Phase A kernel: Gate/Up + GatedAct for one expert group (`M` tokens) on `rows [r0..r1)` of this NUMA node.
/// Uses 4-instruction AVX-512 VBMI unpack (`vpermq + vpmultishiftqb + vpternlogd + vpermb`) + `_mm512_dpbf16_ps`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_gate_up_tile<const M: usize>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    _use_nta: bool,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let i_n = i_total / exec.num_nodes;
        let n_blocks = h / 32;
        let row_bytes = exec.geom.gate_up_row_bytes();
        let shard = &exec.shards[node];
        let base_ptr = shard.gate_up_ptr(grp.expert_id as usize);
        let qperm = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
        let shift_tbl = _mm512_load_si512(VBMI_SHIFT.0.as_ptr() as *const __m512i);
        let sel_tbl = _mm512_load_si512(VBMI_SELECT.0.as_ptr() as *const __m512i);
        let mask1e = _mm512_set1_epi8(0x1E);

        let mut xs: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            xs[t] = exec.x_bf16.add((grp.tokens[t] as usize) * h);
        }

        let limit = match exec.geom.act {
            GatedAct::ClampedSwiGlu { limit } => limit,
            GatedAct::SwiGlu => 0.0,
        };

        let mut r = r0;
        if M <= 4 {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let sg0 = row0;
                let su0 = row0.add(n_blocks);
                let w0 = row0.add(2 * n_blocks);

                let row1 = row0.add(row_bytes);
                let sg1 = row1;
                let su1 = row1.add(n_blocks);
                let w1 = row1.add(2 * n_blocks);

                let mut ag0 = [_mm512_setzero_ps(); M];
                let mut au0 = [_mm512_setzero_ps(); M];
                let mut ag1 = [_mm512_setzero_ps(); M];
                let mut au1 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    let mut xv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        xv[t] = _mm512_loadu_si512(xs[t].add(c) as *const __m512i);
                    }
                    let wp0 = w0.add(b * 32);
                    let wg0 = unpack_mxfp4_32_vbmi(wp0, *sg0.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    let wu0 = unpack_mxfp4_32_vbmi(wp0.add(16), *su0.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        let xb = std::mem::transmute::<__m512i, __m512bh>(xv[t]);
                        ag0[t] = _mm512_dpbf16_ps(ag0[t], wg0, xb);
                        au0[t] = _mm512_dpbf16_ps(au0[t], wu0, xb);
                    }
                    let wp1 = w1.add(b * 32);
                    let wg1 = unpack_mxfp4_32_vbmi(wp1, *sg1.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    let wu1 = unpack_mxfp4_32_vbmi(wp1.add(16), *su1.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        let xb = std::mem::transmute::<__m512i, __m512bh>(xv[t]);
                        ag1[t] = _mm512_dpbf16_ps(ag1[t], wg1, xb);
                        au1[t] = _mm512_dpbf16_ps(au1[t], wu1, xb);
                    }
                }

                let col0 = node * i_n + r;
                for t in 0..M {
                    let mut g0 = _mm512_reduce_add_ps(ag0[t]);
                    let mut u0 = _mm512_reduce_add_ps(au0[t]);
                    let mut g1 = _mm512_reduce_add_ps(ag1[t]);
                    let mut u1 = _mm512_reduce_add_ps(au1[t]);
                    if limit > 0.0 {
                        u0 = u0.clamp(-limit, limit);
                        if g0 > limit { g0 = limit; }
                        u1 = u1.clamp(-limit, limit);
                        if g1 > limit { g1 = limit; }
                    }
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    *exec.mid_bf16.add(row_off) = f32_to_bf16(fast_silu(g0) * u0);
                    *exec.mid_bf16.add(row_off + 1) = f32_to_bf16(fast_silu(g1) * u1);
                }
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let sg_ptr = row_ptr;
            let su_ptr = row_ptr.add(n_blocks);
            let w_ptr = row_ptr.add(2 * n_blocks);

            let mut ag = [_mm512_setzero_ps(); M];
            let mut au = [_mm512_setzero_ps(); M];

            for b in 0..n_blocks {
                let wp = w_ptr.add(b * 32);
                let wg = unpack_mxfp4_32_vbmi(wp, *sg_ptr.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                let wu = unpack_mxfp4_32_vbmi(wp.add(16), *su_ptr.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                let c = b * 32;
                for t in 0..M {
                    let xb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(xs[t].add(c) as *const __m512i),
                    );
                    ag[t] = _mm512_dpbf16_ps(ag[t], wg, xb);
                    au[t] = _mm512_dpbf16_ps(au[t], wu, xb);
                }
            }

            let col = node * i_n + r;
            for t in 0..M {
                let mut g = _mm512_reduce_add_ps(ag[t]);
                let mut u = _mm512_reduce_add_ps(au[t]);
                if limit > 0.0 {
                    u = u.clamp(-limit, limit);
                    if g > limit { g = limit; }
                }
                let dst = exec.mid_bf16.add((grp.row_base as usize + t) * i_total + col);
                *dst = f32_to_bf16(fast_silu(g) * u);
            }
            r += 1;
        }
    }
}

/// Phase B kernel: Down projection using 4-instruction AVX-512 VBMI unpack + `_mm512_dpbf16_ps`
/// (`R=4` up to `M<=4`, `R=2` for `M=5..8`, 0 register spills).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_down_tile<const M: usize>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    _use_nta: bool,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let h_n = h / exec.num_nodes;
        let n_blocks = i_total / 32;
        let row_bytes = exec.geom.down_row_bytes();
        let shard = &exec.shards[node];
        let base_ptr = shard.down_ptr(grp.expert_id as usize);
        let qperm = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
        let shift_tbl = _mm512_load_si512(VBMI_SHIFT.0.as_ptr() as *const __m512i);
        let sel_tbl = _mm512_load_si512(VBMI_SELECT.0.as_ptr() as *const __m512i);
        let mask1e = _mm512_set1_epi8(0x1E);

        let mut mids: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            mids[t] = exec.mid_bf16.add((grp.row_base as usize + t) * i_total);
        }

        let mut r = r0;
        if M <= 4 {
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(n_blocks);
                let w1 = row1.add(n_blocks);
                let w2 = row2.add(n_blocks);
                let w3 = row3.add(n_blocks);

                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    let mut mv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        mv[t] = _mm512_loadu_si512(mids[t].add(c) as *const __m512i);
                    }
                    let wd0 = unpack_mxfp4_32_vbmi(w0.add(b * 16), *row0.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    let wd1 = unpack_mxfp4_32_vbmi(w1.add(b * 16), *row1.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    let wd2 = unpack_mxfp4_32_vbmi(w2.add(b * 16), *row2.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    let wd3 = unpack_mxfp4_32_vbmi(w3.add(b * 16), *row3.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        let mb = std::mem::transmute::<__m512i, __m512bh>(mv[t]);
                        a0[t] = _mm512_dpbf16_ps(a0[t], wd0, mb);
                        a1[t] = _mm512_dpbf16_ps(a1[t], wd1, mb);
                        a2[t] = _mm512_dpbf16_ps(a2[t], wd2, mb);
                        a3[t] = _mm512_dpbf16_ps(a3[t], wd3, mb);
                    }
                }

                let out_col = node * h_n + r;
                for t in 0..M {
                    let wt = grp.weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * h + out_col);
                    *base_out += _mm512_reduce_add_ps(a0[t]) * wt;
                    *base_out.add(1) += _mm512_reduce_add_ps(a1[t]) * wt;
                    *base_out.add(2) += _mm512_reduce_add_ps(a2[t]) * wt;
                    *base_out.add(3) += _mm512_reduce_add_ps(a3[t]) * wt;
                }
                r += 4;
            }
        } else {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(n_blocks);
                let w1 = row1.add(n_blocks);

                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    let wd0 = unpack_mxfp4_32_vbmi(w0.add(b * 16), *row0.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    let wd1 = unpack_mxfp4_32_vbmi(w1.add(b * 16), *row1.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        let mb = std::mem::transmute::<__m512i, __m512bh>(
                            _mm512_loadu_si512(mids[t].add(c) as *const __m512i),
                        );
                        a0[t] = _mm512_dpbf16_ps(a0[t], wd0, mb);
                        a1[t] = _mm512_dpbf16_ps(a1[t], wd1, mb);
                    }
                }

                let out_col = node * h_n + r;
                for t in 0..M {
                    let wt = grp.weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * h + out_col);
                    *base_out += _mm512_reduce_add_ps(a0[t]) * wt;
                    *base_out.add(1) += _mm512_reduce_add_ps(a1[t]) * wt;
                }
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let sd_ptr = row_ptr;
            let w_ptr = row_ptr.add(n_blocks);

            let mut acc = [_mm512_setzero_ps(); M];
            for b in 0..n_blocks {
                let wd = unpack_mxfp4_32_vbmi(w_ptr.add(b * 16), *sd_ptr.add(b), qperm, shift_tbl, sel_tbl, mask1e);
                let c = b * 32;
                for t in 0..M {
                    let mb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(mids[t].add(c) as *const __m512i),
                    );
                    acc[t] = _mm512_dpbf16_ps(acc[t], wd, mb);
                }
            }

            let out_col = node * h_n + r;
            for t in 0..M {
                let val = _mm512_reduce_add_ps(acc[t]) * grp.weights[t];
                let cell = out_ptr.add((grp.tokens[t] as usize) * h + out_col);
                *cell += val;
            }
            r += 1;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_gate_up(exec: &SharedExec, node: usize, grp: &ExpertGroup, r0: usize, r1: usize, use_nta: bool) {
    unsafe {
        match grp.m {
            1 => run_gate_up_tile::<1>(exec, node, grp, r0, r1, use_nta),
            2 => run_gate_up_tile::<2>(exec, node, grp, r0, r1, use_nta),
            3 => run_gate_up_tile::<3>(exec, node, grp, r0, r1, use_nta),
            4 => run_gate_up_tile::<4>(exec, node, grp, r0, r1, use_nta),
            5 => run_gate_up_tile::<5>(exec, node, grp, r0, r1, use_nta),
            6 => run_gate_up_tile::<6>(exec, node, grp, r0, r1, use_nta),
            7 => run_gate_up_tile::<7>(exec, node, grp, r0, r1, use_nta),
            8 => run_gate_up_tile::<8>(exec, node, grp, r0, r1, use_nta),
            _ => unreachable!(),
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_down(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    use_nta: bool,
) {
    unsafe {
        match grp.m {
            1 => run_down_tile::<1>(exec, node, grp, r0, r1, out_ptr, use_nta),
            2 => run_down_tile::<2>(exec, node, grp, r0, r1, out_ptr, use_nta),
            3 => run_down_tile::<3>(exec, node, grp, r0, r1, out_ptr, use_nta),
            4 => run_down_tile::<4>(exec, node, grp, r0, r1, out_ptr, use_nta),
            5 => run_down_tile::<5>(exec, node, grp, r0, r1, out_ptr, use_nta),
            6 => run_down_tile::<6>(exec, node, grp, r0, r1, out_ptr, use_nta),
            7 => run_down_tile::<7>(exec, node, grp, r0, r1, out_ptr, use_nta),
            8 => run_down_tile::<8>(exec, node, grp, r0, r1, out_ptr, use_nta),
            _ => unreachable!(),
        }
    }
}

/// Stream-read an expert's local shard into this CCD's L2/L3 cache during the GPU attention idle window.
#[target_feature(enable = "avx512f")]
unsafe fn prestash_range_into_l3(ptr: *const u8, len: usize) -> u64 {
    unsafe {
        // Touch 1 load per 64B cache line with T1/T2 hint + real demand load so Zen 4 L2->L3 victim path populates L3.
        let mut acc = _mm512_setzero_si512();
        let mut off = 0usize;
        while off + 256 <= len {
            _mm_prefetch(ptr.add(off + 1024) as *const i8, _MM_HINT_T1);
            let v0 = _mm512_loadu_si512(ptr.add(off) as *const __m512i);
            let v1 = _mm512_loadu_si512(ptr.add(off + 64) as *const __m512i);
            let v2 = _mm512_loadu_si512(ptr.add(off + 128) as *const __m512i);
            let v3 = _mm512_loadu_si512(ptr.add(off + 192) as *const __m512i);
            acc = _mm512_xor_si512(acc, _mm512_xor_si512(_mm512_xor_si512(v0, v1), _mm512_xor_si512(v2, v3)));
            off += 256;
        }
        _mm_cvtsi128_si64(_mm512_castsi512_si128(acc)) as u64
    }
}

#[inline(always)]
fn run_worker_job(exec: &SharedExec, node: usize, lane: usize, seq: u64, blackhole: &mut u64) {
    let lanes = exec.lanes_per_node as u32;
    let i_n = exec.geom.inter / exec.num_nodes;
    let h_n = exec.geom.hidden / exec.num_nodes;

    let kind = exec.task_kind.load(Ordering::Relaxed);
    if kind == TaskKind::EmptyPing as u32 {
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::StageB12xTile as u32 {
        let cnt = exec.stage_count.load(Ordering::Relaxed) as usize;
        let slab_base = exec.stage_slab_ptr.load(Ordering::Relaxed) as *mut u8;
        if !slab_base.is_null() {
            let shard = &exec.shards[node];
            let mut slot = lane;
            while slot < cnt {
                let global_eid = exec.stage_experts[slot] as usize;
                if global_eid != u16::MAX as usize {
                    unsafe {
                        stage::repack_expert_node_to_b12x(
                            shard,
                            exec.geom,
                            &exec.stage_layout,
                            node,
                            global_eid,
                            slot,
                            slab_base,
                        );
                    }
                }
                slot += exec.lanes_per_node;
            }
        }
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::RepackSingleExpert as u32 {
        let slab_base = exec.stage_slab_ptr.load(Ordering::Relaxed) as *mut u8;
        if !slab_base.is_null() {
            let shard = &exec.shards[node];
            let global_eid = exec.stage_experts[0] as usize;
            // Partition in 32-row aligned blocks so all 8 lanes/node (64 cores) write disjoint b12x cache lines
            let gu_blks = shard.inter_per_node / 32;
            let gu_b0 = (lane * gu_blks) / exec.lanes_per_node;
            let gu_b1 = ((lane + 1) * gu_blks) / exec.lanes_per_node;
            let dn_blks = shard.hidden_per_node / 32;
            let dn_b0 = (lane * dn_blks) / exec.lanes_per_node;
            let dn_b1 = ((lane + 1) * dn_blks) / exec.lanes_per_node;
            unsafe {
                stage::repack_expert_node_range_to_b12x(
                    shard,
                    exec.geom,
                    &exec.single_layout,
                    node,
                    global_eid,
                    0,
                    slab_base,
                    gu_b0 * 32,
                    gu_b1 * 32,
                    dn_b0 * 32,
                    dn_b1 * 32,
                );
            }
        }
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::PrestashL3 as u32 {
        let cnt = exec.prestash_count.load(Ordering::Relaxed) as usize;
        let shard = &exec.shards[node];
        let bytes = shard.gate_up_bytes_per_expert + shard.down_bytes_per_expert;
        let chunk = ((bytes / exec.lanes_per_node) + 255) & !255;
        let start = lane * chunk;
        let end = (start + chunk).min(bytes);
        const STRIPE: usize = 65536; // check abort every 64 KiB (~2-3 us)
        'outer: for k in 0..cnt {
            if exec.abort_prestash.load(Ordering::Relaxed) {
                break;
            }
            let eid = exec.prestash_experts[k] as usize;
            if start < end {
                let mut cur = start;
                while cur < end {
                    if exec.abort_prestash.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    let step = (end - cur).min(STRIPE);
                    unsafe {
                        let p = shard.gate_up_ptr(eid).add(cur);
                        *blackhole ^= prestash_range_into_l3(p, step);
                    }
                    cur += step;
                }
            }
        }
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::MoeForward as u32 {
        let n_groups = exec.num_groups.load(Ordering::Relaxed) as usize;
        let use_nta_cfg = exec.use_nta_for_cold.load(Ordering::Relaxed);
        let lanes_usize = exec.lanes_per_node;

        // --- Phase A: Gate/Up + GatedAct (guided dynamic claim: long bursts -> fine 8-row tail) ---
        let total_gu_rows = n_groups * i_n;
        while let Some((mut q, q_end)) =
            claim_guided(&exec.node_phase_a_next[node].0, total_gu_rows, 8, 2, lanes_usize)
        {
            while q < q_end {
                let g = q / i_n;
                let r0 = q % i_n;
                let r1 = (r0 + (q_end - q)).min(i_n);
                let grp = &exec.groups[g];
                let use_nta = use_nta_cfg && (grp.is_l3_hot == 0);
                unsafe {
                    dispatch_gate_up(exec, node, grp, r0, r1, use_nta);
                }
                q += r1 - r0;
            }
        }

        // Local node Phase A completion + Cross-NUMA Phase A barrier!
        if exec.node_phase_a_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_a_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_phase_a_seq[node].0.store(seq, Ordering::Release);
        }
        for other in 0..exec.num_nodes {
            while exec.node_phase_a_seq[other].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }

        // --- Phase B: Down projection (race-free, zero-RFO, guided dynamic contiguous row chunks!) ---
        let h = exec.geom.hidden;
        let out_ptr = exec.out_f32.load(Ordering::Relaxed) as *mut f32;
        let out_bf16_ptr = exec.out_bf16.load(Ordering::Relaxed) as *mut u16;
        let n_tok = exec.num_tokens_active.load(Ordering::Relaxed) as usize;
        while let Some((r0, r1)) =
            claim_guided(&exec.node_phase_b_next[node].0, h_n, 8, 4, lanes_usize)
        {
            let out_col = node * h_n + r0;
            let width = r1 - r0;
            if !out_bf16_ptr.is_null() {
                unsafe {
                    for t in 0..n_tok {
                        ptr::write_bytes(out_ptr.add(t * h + out_col), 0, width);
                    }
                }
            }
            for g in 0..n_groups {
                let grp = &exec.groups[g];
                let use_nta = use_nta_cfg && (grp.is_l3_hot == 0);
                unsafe {
                    dispatch_down(exec, node, grp, r0, r1, out_ptr, use_nta);
                }
            }
            if !out_bf16_ptr.is_null() {
                unsafe {
                    for t in 0..n_tok {
                        pack_f32_to_bf16_avx512(
                            out_ptr.add(t * h + out_col),
                            out_bf16_ptr.add(t * h + out_col),
                            width,
                        );
                    }
                }
            }
        }

        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
    }
}

fn worker_main(exec: Arc<SharedExec>, node: usize, lane: usize, cpu: usize) {
    pin_current_thread(cpu);
    let mut last_seq = 0u64;
    let mut blackhole = 0u64;

    loop {
        let mut seq = exec.job_seq.0.load(Ordering::Acquire);
        while seq == last_seq {
            if exec.shutdown.load(Ordering::Relaxed) {
                std::hint::black_box(blackhole);
                return;
            }
            std::hint::spin_loop();
            seq = exec.job_seq.0.load(Ordering::Acquire);
        }
        last_seq = seq;
        run_worker_job(&exec, node, lane, seq, &mut blackhole);
    }
}

/// Configuration for `HostExpertEngine::serve_mailbox_loop_with_config`.
#[derive(Clone, Debug)]
pub struct MailboxServeConfig {
    pub num_layers: usize,
    /// Number of GPU-resident hot slots per layer (used with `seed_profile_path` to warm-start cold-tail L3 pre-stash).
    pub hot_slots: usize,
    /// Number of predicted cold experts to pre-stash into L3 during GPU attention window (0 = Phase 1 off, 4..6 = Phase 2 on).
    pub prestash_k: usize,
    /// Optional path to 40-layer profile JSON (`xflare-seed-40l.json`) to warm-start cold-tail L3 pre-stash from Step 1.
    pub seed_profile_path: Option<std::path::PathBuf>,
    /// Optional path to dump per-layer `[L][E]` CPU miss histogram JSON on shutdown.
    pub dump_profile_path: Option<std::path::PathBuf>,
    /// Optional Phase 3 Node-0 Mapped-Host double-buffered `b12x` staging slab base address (0 = disabled).
    pub stage_slab_addr: usize,
    pub stage_slab_nbytes: usize,
    /// Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swaps per decode step (0 = off, default 4).
    pub dyn_swaps_per_step: usize,
}

impl Default for MailboxServeConfig {
    fn default() -> Self {
        Self {
            num_layers: 40,
            hot_slots: 68,
            prestash_k: 0,
            seed_profile_path: None,
            dump_profile_path: None,
            stage_slab_addr: 0,
            stage_slab_nbytes: 0,
            dyn_swaps_per_step: 4,
        }
    }
}

/// Top-level 8-NUMA CPU Expert Engine handle.
/// The dispatcher thread participates inline as `(node = 0, lane = lanes_per_node - 1)`,
/// eliminating SMT contention with worker cores and achieving 100% physical core utilization.
pub struct HostExpertEngine {
    exec: Arc<SharedExec>,
    handles: Vec<JoinHandle<()>>,
    seq: u64,
    blackhole: u64,
}

impl HostExpertEngine {
    pub fn new_synthetic(
        geom: MoeGeometry,
        num_experts_per_layer: usize,
        lanes_per_node: usize,
        use_hugetlb: bool,
        use_nta_for_cold: bool,
    ) -> std::io::Result<Self> {
        let topo = NumaTopology::detect();
        let num_nodes = topo.num_nodes;
        assert_eq!(geom.inter % num_nodes, 0);
        assert_eq!(geom.hidden % num_nodes, 0);

        // Allocate shards in parallel across NUMA nodes
        let mut shard_handles = Vec::with_capacity(num_nodes);
        for n in 0..num_nodes {
            let cpu0 = topo.node_cpus[n][0];
            shard_handles.push(thread::spawn(move || {
                pin_current_thread(cpu0);
                NodeWeightShard::alloc_synthetic(geom, num_nodes, n, num_experts_per_layer, use_hugetlb)
            }));
        }
        let mut shards = Vec::with_capacity(num_nodes);
        for h in shard_handles {
            shards.push(h.join().unwrap()?);
        }

        Self::from_shards(geom, shards, lanes_per_node, use_nta_for_cold)
    }

    /// Load a full multi-layer `XFW1` striped NUMA weight pool in parallel and launch worker pool.
    pub fn from_xfw_pool(
        manifest_path: &std::path::Path,
        lanes_per_node: usize,
        use_nta_for_cold: bool,
    ) -> std::io::Result<(xfw::XfwPoolManifest, Self)> {
        let (manifest, hdr, shards) = xfw::load_pool_parallel(manifest_path)?;
        let engine = Self::from_shards(hdr.geometry(), shards, lanes_per_node, use_nta_for_cold)?;
        Ok((manifest, engine))
    }

    /// Construct a `HostExpertEngine` from pre-allocated/loaded per-NUMA `NodeWeightShard`s.
    pub fn from_shards(
        geom: MoeGeometry,
        shards: Vec<NodeWeightShard>,
        lanes_per_node: usize,
        use_nta_for_cold: bool,
    ) -> std::io::Result<Self> {
        let topo = NumaTopology::detect();
        let num_nodes = topo.num_nodes;
        assert_eq!(shards.len(), num_nodes);
        assert_eq!(geom.inter % num_nodes, 0);
        assert_eq!(geom.hidden % num_nodes, 0);

        let x_bf16 = unsafe {
            alloc_zeroed(Layout::from_size_align(MAX_TOKENS * geom.hidden * 2, 64).unwrap()) as *mut u16
        };
        let mid_bf16 = unsafe {
            alloc_zeroed(Layout::from_size_align(MAX_ROUTES * geom.inter * 2, 64).unwrap()) as *mut u16
        };

        let exec = Arc::new(SharedExec {
            geom,
            num_nodes,
            lanes_per_node,
            use_nta_for_cold: AtomicBool::new(use_nta_for_cold),
            shutdown: AtomicBool::new(false),
            abort_prestash: AtomicBool::new(false),
            job_seq: AlignedAtomicU64(AtomicU64::new(0)),
            task_kind: AtomicU32::new(0),
            num_tokens_active: AtomicU32::new(0),
            num_groups: AtomicU32::new(0),
            groups: [ExpertGroup::default(); MAX_ROUTES],
            prestash_count: AtomicU32::new(0),
            prestash_experts: [0u16; 32],
            stage_count: AtomicU32::new(0),
            stage_experts: [0u16; 32],
            stage_slab_ptr: AtomicU64::new(0),
            stage_layout: stage::StageSlabLayout::for_geometry(geom, stage::STAGE_TILE_EXPERTS),
            single_layout: stage::StageSlabLayout::for_geometry(geom, 1),
            x_bf16,
            mid_bf16,
            out_f32: AtomicU64::new(0),
            out_bf16: AtomicU64::new(0),
            node_phase_a_next: std::array::from_fn(|_| AlignedAtomicI32(AtomicI32::new(0))),
            node_phase_a_done_lanes: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            node_phase_a_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            node_phase_b_next: std::array::from_fn(|_| AlignedAtomicI32(AtomicI32::new(0))),
            node_phase_b_done_lanes: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            node_done_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            shards,
        });

        // Pick per-node CPUs: when SMT is enabled (e.g. 16 CPUs = 8 phys + 8 SMT) and lanes < 16
        // is even (12 or 14), pair physical cores with their SMT siblings so 1-2 full physical cores
        // per NUMA node stay 100% free for Helios / CUDA / Engram / OS (zero CFS preemption!).
        let pick_cpu = |cpus: &[usize], l: usize| -> usize {
            let half = cpus.len() / 2;
            if cpus.len() >= 16 && lanes_per_node > half && lanes_per_node < cpus.len() && (lanes_per_node % 2 == 0) {
                let phys_used = lanes_per_node / 2;
                if l < phys_used {
                    cpus[l]
                } else {
                    cpus[half + (l - phys_used)]
                }
            } else {
                cpus[l % cpus.len()]
            }
        };

        let mut handles = Vec::with_capacity(num_nodes * lanes_per_node - 1);
        for n in 0..num_nodes {
            let cpus = &topo.node_cpus[n];
            let spawn_lanes = if n == 0 { lanes_per_node - 1 } else { lanes_per_node };
            for l in 0..spawn_lanes {
                let cpu = pick_cpu(cpus, l);
                let e = Arc::clone(&exec);
                handles.push(thread::spawn(move || worker_main(e, n, l, cpu)));
            }
        }

        // Pin dispatcher as (node=0, lane=lanes_per_node-1)
        let disp_cpu = pick_cpu(&topo.node_cpus[0], lanes_per_node - 1);
        pin_current_thread(disp_cpu);

        Ok(Self { exec, handles, seq: 0, blackhole: 0 })
    }

    pub fn set_nta_for_cold(&self, enabled: bool) {
        self.exec.use_nta_for_cold.store(enabled, Ordering::Relaxed);
    }

    /// Repack 1 single expert across ALL 64 physical cores (8 NUMA nodes x 8 lanes) into a
    /// `StageSlabLayout::for_geometry(geom, 1)` pinned buffer in ~0.36 ms (zero cache-line sharing).
    pub fn repack_single_expert_b12x(&mut self, global_eid: usize, slab_base: *mut u8) {
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let dst = self.exec.stage_experts.as_ptr() as *mut u16;
            *dst = global_eid as u16;
        }
        self.exec.stage_count.store(1, Ordering::Relaxed);
        self.exec.stage_slab_ptr.store(slab_base as u64, Ordering::Relaxed);
        self.exec.task_kind.store(TaskKind::RepackSingleExpert as u32, Ordering::Relaxed);
        self.exec.job_seq.0.store(seq, Ordering::Release);

        let disp_lane = self.exec.lanes_per_node - 1;
        run_worker_job(&self.exec, 0, disp_lane, seq, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Measure pure dispatch + 8-NUMA barrier + wake/complete fixed overhead (no weight reads).
    pub fn empty_ping(&mut self) {
        self.seq += 1;
        let seq = self.seq;
        self.exec.task_kind.store(TaskKind::EmptyPing as u32, Ordering::Relaxed);
        self.exec.job_seq.0.store(seq, Ordering::Release);
        run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Phase 3: Repack up to `STAGE_TILE_EXPERTS` (16) experts from 8-NUMA `XFW1` RAM directly into
    /// bit-exact `b12x` W4A8 layout inside `slab_ptr` (Node-0 Mapped-Host PCIe 5.0 staging slab).
    pub fn stage_b12x_tile(&mut self, global_experts: &[u16], slab_ptr: *mut u8) {
        let cnt = global_experts.len().min(stage::STAGE_TILE_EXPERTS);
        if cnt == 0 || slab_ptr.is_null() {
            return;
        }
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let p = self.exec.stage_experts.as_ptr() as *mut u16;
            for (i, &e) in global_experts.iter().take(cnt).enumerate() {
                *p.add(i) = e;
            }
        }
        self.exec.stage_count.store(cnt as u32, Ordering::Relaxed);
        self.exec.stage_slab_ptr.store(slab_ptr as u64, Ordering::Relaxed);
        self.exec.task_kind.store(TaskKind::StageB12xTile as u32, Ordering::Relaxed);
        self.exec.job_seq.0.store(seq, Ordering::Release);
        run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Pre-stash `experts` into all 8 CCDs' L2/L3 caches during GPU attention idle window.
    pub fn prestash_l3(&mut self, experts: &[u16]) {
        let cnt = experts.len().min(32);
        self.exec.abort_prestash.store(false, Ordering::Relaxed);
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let p = self.exec.prestash_experts.as_ptr() as *mut u16;
            for (i, &e) in experts.iter().take(cnt).enumerate() {
                *p.add(i) = e;
            }
        }
        self.exec.prestash_count.store(cnt as u32, Ordering::Relaxed);
        self.exec.task_kind.store(TaskKind::PrestashL3 as u32, Ordering::Relaxed);
        self.exec.job_seq.0.store(seq, Ordering::Release);
        run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Interruptible L3 pre-stash: runs on all 8 NUMA nodes during the GPU attention window and
    /// aborts within ~3 us if `doorbell_seq` advances above `last_seq`! Returns `true` if aborted early.
    pub fn prestash_l3_interruptible(
        &mut self,
        experts: &[u16],
        doorbell_seq: &AtomicU64,
        last_seq: u64,
    ) -> bool {
        let cnt = experts.len().min(32);
        if cnt == 0 {
            return false;
        }
        self.exec.abort_prestash.store(false, Ordering::Relaxed);
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let p = self.exec.prestash_experts.as_ptr() as *mut u16;
            for (i, &e) in experts.iter().take(cnt).enumerate() {
                *p.add(i) = e;
            }
        }
        self.exec.prestash_count.store(cnt as u32, Ordering::Relaxed);
        self.exec.task_kind.store(TaskKind::PrestashL3 as u32, Ordering::Relaxed);
        self.exec.job_seq.0.store(seq, Ordering::Release);

        // Dispatcher runs its own lane (node=0, lane=lanes-1) while polling GPU doorbell every 64 KiB!
        let lanes = self.exec.lanes_per_node as u32;
        let shard = &self.exec.shards[0];
        let bytes = shard.gate_up_bytes_per_expert + shard.down_bytes_per_expert;
        let chunk = ((bytes / self.exec.lanes_per_node) + 255) & !255;
        let start = (self.exec.lanes_per_node - 1) * chunk;
        let end = (start + chunk).min(bytes);
        const STRIPE: usize = 65536;
        let mut aborted = false;

        'disp: for k in 0..cnt {
            if doorbell_seq.load(Ordering::Acquire) != last_seq {
                self.exec.abort_prestash.store(true, Ordering::Release);
                aborted = true;
                break;
            }
            let eid = self.exec.prestash_experts[k] as usize;
            let mut cur = start;
            while cur < end {
                if doorbell_seq.load(Ordering::Acquire) != last_seq {
                    self.exec.abort_prestash.store(true, Ordering::Release);
                    aborted = true;
                    break 'disp;
                }
                let step = (end - cur).min(STRIPE);
                unsafe {
                    let p = shard.gate_up_ptr(eid).add(cur);
                    self.blackhole ^= prestash_range_into_l3(p, step);
                }
                cur += step;
            }
        }
        if self.exec.node_phase_b_done_lanes[0].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            self.exec.node_phase_b_done_lanes[0].0.store(0, Ordering::Relaxed);
            self.exec.node_done_seq[0].0.store(seq, Ordering::Release);
        }
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                if !aborted && doorbell_seq.load(Ordering::Acquire) != last_seq {
                    self.exec.abort_prestash.store(true, Ordering::Release);
                    aborted = true;
                }
                std::hint::spin_loop();
            }
        }
        aborted
    }

    /// Execute full two-phase hybrid CPU MoE forward over `routes`.
    /// `x_mxfp8`: `[num_tokens, H]` E4M3 bytes, `x_scales`: `[num_tokens, H/32]` UE8M0 bytes,
    /// `out_f32`: `[num_tokens, H]` FP32 buffer (zeroed by caller).
    pub fn forward_mxfp8(
        &mut self,
        num_tokens: usize,
        x_mxfp8: &[u8],
        x_scales: &[u8],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
    ) {
        let h = self.exec.geom.hidden;
        let n_blocks = h / 32;
        // 1. Unpack MXFP8 -> BF16 once per token (exact, ~1-2 us for 6 tokens)
        unsafe {
            for t in 0..num_tokens {
                let xp = x_mxfp8.as_ptr().add(t * h);
                let sp = x_scales.as_ptr().add(t * n_blocks);
                let dp = self.exec.x_bf16.add(t * h);
                for b in 0..n_blocks {
                    unpack_mxfp8_32_to_bf16_evenodd(xp.add(b * 32), *sp.add(b), dp.add(b * 32));
                }
            }
        }
        self.execute_grouped_routes(num_tokens, routes, out_f32, ptr::null_mut());
    }

    /// Execute full two-phase hybrid CPU MoE forward directly from raw contiguous BF16 activations.
    /// If `out_bf16_opt` is non-null, Phase B tiles zero their own L1-local `out_f32` slices and
    /// pack directly into `out_bf16_opt` in parallel (zero cross-NUMA RFO, zero single-thread pack!).
    pub fn forward_bf16_direct(
        &mut self,
        num_tokens: usize,
        active_tok_mask: [u64; 4],
        x_bf16: &[u16],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
        out_bf16_opt: *mut u16,
    ) {
        let h = self.exec.geom.hidden;
        unsafe {
            for t in 0..num_tokens {
                let w = t >> 6;
                if w < 4 && (active_tok_mask[w] & (1u64 << (t & 63))) == 0 {
                    continue;
                }
                ptr::copy_nonoverlapping(x_bf16.as_ptr().add(t * h), self.exec.x_bf16.add(t * h), h);
            }
        }
        self.execute_grouped_routes(num_tokens, routes, out_f32, out_bf16_opt);
    }

    /// Execute full two-phase hybrid CPU MoE forward directly from raw contiguous BF16 activations.
    pub fn forward_bf16(
        &mut self,
        num_tokens: usize,
        x_bf16: &[u16],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
    ) {
        self.forward_bf16_direct(num_tokens, [u64::MAX; 4], x_bf16, routes, out_f32, ptr::null_mut());
    }

    fn execute_grouped_routes(&mut self, num_tokens: usize, routes: &[CpuRoute], out_f32: &mut [f32], out_bf16_opt: *mut u16) {

        // 2. Group routes by expert_id (up to MAX_GROUP_M tokens per group)
        let mut n_groups = 0usize;
        let mut row_cursor = 0usize;
        let groups_mut = unsafe {
            std::slice::from_raw_parts_mut(self.exec.groups.as_ptr() as *mut ExpertGroup, MAX_ROUTES)
        };
        for r in routes {
            let mut placed = false;
            for g in groups_mut[..n_groups].iter_mut() {
                if g.expert_id == r.expert_id && (g.m as usize) < MAX_GROUP_M {
                    let idx = g.m as usize;
                    g.tokens[idx] = r.token_id;
                    g.weights[idx] = r.weight;
                    g.m += 1;
                    g.is_l3_hot |= r.flags & 1;
                    placed = true;
                    break;
                }
            }
            if !placed {
                groups_mut[n_groups] = ExpertGroup {
                    expert_id: r.expert_id,
                    m: 1,
                    is_l3_hot: r.flags & 1,
                    row_base: 0,
                    tokens: {
                        let mut a = [0u8; MAX_GROUP_M];
                        a[0] = r.token_id;
                        a
                    },
                    weights: {
                        let mut a = [0.0f32; MAX_GROUP_M];
                        a[0] = r.weight;
                        a
                    },
                };
                n_groups += 1;
            }
        }
        if n_groups > 1 {
            groups_mut[..n_groups].sort_unstable_by_key(|g| g.expert_id);
        }
        for g in groups_mut[..n_groups].iter_mut() {
            g.row_base = row_cursor as u16;
            row_cursor += g.m as usize;
        }

        // 3. Reset per-node work claimers and ring doorbell
        for n in 0..self.exec.num_nodes {
            self.exec.node_phase_a_next[n].0.store(0, Ordering::Relaxed);
            self.exec.node_phase_b_next[n].0.store(0, Ordering::Relaxed);
        }
        self.exec.num_tokens_active.store(num_tokens as u32, Ordering::Relaxed);
        self.exec.num_groups.store(n_groups as u32, Ordering::Relaxed);
        self.exec.out_f32.store(out_f32.as_mut_ptr() as u64, Ordering::Relaxed);
        self.exec.out_bf16.store(out_bf16_opt as u64, Ordering::Relaxed);

        self.seq += 1;
        let seq = self.seq;
        self.exec.task_kind.store(TaskKind::MoeForward as u32, Ordering::Relaxed);
        self.exec.job_seq.0.store(seq, Ordering::Release);
        run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, &mut self.blackhole);

        // Wait for all 8 NUMA nodes to finish Phase B
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    pub fn num_nodes(&self) -> usize {
        self.exec.num_nodes
    }

    /// Serve requests arriving through the Node-0 Mapped-Host `XFlareMailbox` until `stop` is set.
    pub fn serve_mailbox_loop(&mut self, mb: &mailbox::XFlareMailbox, stop: &AtomicBool) {
        self.serve_mailbox_loop_with_config(mb, stop, MailboxServeConfig::default());
    }

    /// Configurable mailbox server with real-time X-ray telemetry, 40-layer miss histogram dump,
    /// and optional Phase 2 interruptible attention-window L3 pre-stashing (`prestash_k`).
    pub fn serve_mailbox_loop_with_config(
        &mut self,
        mb: &mailbox::XFlareMailbox,
        stop: &AtomicBool,
        cfg: MailboxServeConfig,
    ) {
        let h = self.exec.geom.hidden;
        let num_experts = self.exec.geom.num_experts;
        let num_layers = cfg.num_layers.max(1);
        let mut out_f32 = vec![0.0f32; mailbox::MAX_MAILBOX_TOKENS * h];
        let mut last_seq = mb.door.doorbell_seq.load(Ordering::Acquire);

        // Rolling exponentially-decayed miss score table `[L][E]` for attention-window L3 pre-stash
        let mut miss_scores = vec![vec![0.0f32; num_experts]; num_layers];
        let mut miss_counts = vec![vec![0u64; num_experts]; num_layers];

        // Optional cold-tail warm-start from `seed_profile_path` (ranks S..S+24 -> L3 pre-stash hits from Step 1!)
        if let Some(ref seed_path) = cfg.seed_profile_path {
            if let Ok(text) = std::fs::read_to_string(seed_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                    let mut seeded_layers = 0usize;
                    if let (Some(lids), Some(counts)) = (v.get("layer_ids").and_then(|x| x.as_array()), v.get("counts").and_then(|x| x.as_array())) {
                        for (idx, lid_val) in lids.iter().enumerate() {
                            let Some(lid) = lid_val.as_u64().map(|x| x as usize) else { continue; };
                            if lid >= num_layers || idx >= counts.len() {
                                continue;
                            }
                            let Some(row) = counts[idx].as_array() else { continue; };
                            let mut pairs: Vec<(usize, f64)> = row
                                .iter()
                                .enumerate()
                                .filter_map(|(e, c)| if e < num_experts { Some((e, c.as_f64().unwrap_or(0.0))) } else { None })
                                .collect();
                            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                            let start = cfg.hot_slots.min(pairs.len());
                            let end = (start + 24).min(pairs.len());
                            let top_cold = pairs.get(start).map(|x| x.1).unwrap_or(1.0).max(1e-9);
                            for &(e, cnt) in &pairs[start..end] {
                                if cnt > 0.0 {
                                    // Gentle initial prior (max 8.0) so live workload adapts smoothly within ~10 steps
                                    miss_scores[lid][e] = (8.0 * (cnt / top_cold)) as f32;
                                }
                            }
                            seeded_layers += 1;
                        }
                    }
                    if seeded_layers > 0 {
                        eprintln!(
                            "[xflare-cpu] Cold-tail L3 warm-start loaded from {:?} ({} layers, skipping top {} GPU hot slots)",
                            seed_path, seeded_layers, cfg.hot_slots
                        );
                    }
                }
            }
        }
        let mut last_prestashed_layer: usize = usize::MAX;
        let mut last_prestashed = [u16::MAX; 32];
        let mut last_prestashed_cnt: usize = 0;

        // Telemetry counters
        let mut total_calls: u64 = 0;
        let mut decode_calls: u64 = 0;
        let mut decode_tokens: u64 = 0;
        let mut decode_routes: u64 = 0;
        let mut decode_unique: u64 = 0;
        let mut decode_cpu_ns: u64 = 0;
        let mut decode_unpack_ns: u64 = 0;
        let mut decode_pack_ns: u64 = 0;
        let mut decode_max_us: f64 = 0.0;
        let mut inter_layer_ns: u64 = 0;
        let mut inter_layer_cnt: u64 = 0;
        let mut inter_step_ns: u64 = 0;
        let mut inter_step_cnt: u64 = 0;
        let mut last_done_instant: Option<std::time::Instant> = None;
        let mut last_done_layer: usize = usize::MAX;
        let mut decode_cpu_samples_us: Vec<f32> = Vec::with_capacity(16384);
        let mut prestash_calls: u64 = 0;
        let mut prestash_aborts: u64 = 0;
        let mut prestash_hits: u64 = 0;
        let mut swapper = swap::DynamicHotSwapper::new(
            self.exec.geom,
            num_layers,
            num_experts,
            cfg.dyn_swaps_per_step,
        );
        let mut stage_dma: Option<swap::StageDmaEngine> = None;
        let mut stage_dma_failed = false;

        while !stop.load(Ordering::Relaxed) {
            let seq = mb.door.doorbell_seq.load(Ordering::Acquire);
            if seq == last_seq {
                std::hint::spin_loop();
                continue;
            }
            last_seq = seq;

            if mb.abort.abort_flag.load(Ordering::Acquire) != 0 {
                mb.abort.abort_flag.store(0, Ordering::Release);
            }

            let cmd = mb.door.cmd;
            let layer_id = (mb.door.layer_id as usize).min(num_layers - 1);
            let num_tokens = (mb.door.num_tokens as usize).min(mailbox::MAX_MAILBOX_TOKENS);
            let num_routes = (mb.door.num_routes as usize).min(mailbox::MAX_MAILBOX_ROUTES);

            match cmd {
                mailbox::MAILBOX_CMD_EMPTY_PING => {
                    mb.done.status.store(0, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_PRESTASH_L3 => {
                    let mut eids = [0u16; 32];
                    let cnt = num_routes.min(32);
                    for i in 0..cnt {
                        eids[i] = mb.routes[i].expert_id;
                    }
                    self.prestash_l3(&eids[..cnt]);
                    mb.done.status.store(0, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_STAGE_B12X_TILE => {
                    let slab_id = (mb.door.flags as usize) & 1;
                    if layer_id == 0 && slab_id == 0 {
                        // Ensure any in-flight inter-step tile-map DMA has 100% landed before 16K prefill reads tiles
                        swapper.try_flush_pending(true, None);
            if let Some(ref eng) = stage_dma {
                eprintln!(
                    "[xflare-stage-dma SUMMARY] total_tiles={} lookahead_hits={} ({:.1}%)",
                    eng.total_tiles,
                    eng.lookahead_hits,
                    if eng.total_tiles > 0 { 100.0 * eng.lookahead_hits as f64 / eng.total_tiles as f64 } else { 0.0 },
                );
            }
                    }
                    let layout = self.exec.stage_layout;
                    if cfg.stage_slab_addr != 0 && cfg.stage_slab_nbytes >= layout.total_bytes {
                        let cnt = num_routes.min(stage::STAGE_TILE_EXPERTS);
                        let layer_off = (layer_id * num_experts) as u16;
                        let mut global_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                        let mut max_slot = 0usize;
                        for i in 0..cnt {
                            let r = mb.routes[i];
                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                            global_ids[pos] = layer_off + r.expert_id;
                            if pos + 1 > max_slot {
                                max_slot = pos + 1;
                            }
                        }
                        let slab_ptr = (cfg.stage_slab_addr + slab_id * layout.slab_bytes) as *mut u8;
                        self.stage_b12x_tile(&global_ids[..max_slot], slab_ptr);
                        mb.done.status.store(0, Ordering::Relaxed);
                    } else {
                        mb.done.status.store(2, Ordering::Relaxed);
                    }
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_STAGE_DMA_TILE => {
                    let buf_id = (mb.door.flags as usize) & 1;
                    if layer_id == 0 && buf_id == 0 {
                        swapper.try_flush_pending(true, None);
                    }
                    if stage_dma.is_none() && !stage_dma_failed {
                        match swap::StageDmaEngine::init(self.exec.geom) {
                            Ok(eng) => stage_dma = Some(eng),
                            Err(e) => {
                                eprintln!("[xflare-stage-dma] FATAL: {e}");
                                stage_dma_failed = true;
                            }
                        }
                    }
                    if let Some(ref mut eng) = stage_dma {
                        let layer_off = (layer_id * num_experts) as u16;
                        let mut cur_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                        let mut next_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                        let mut has_next = false;
                        for i in 0..num_routes.min(stage::STAGE_TILE_EXPERTS * 2) {
                            let r = mb.routes[i];
                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                            if (r.flags & 1) == 0 {
                                cur_ids[pos] = layer_off + r.expert_id;
                            } else {
                                next_ids[pos] = layer_off + r.expert_id;
                                has_next = true;
                            }
                        }
                        let dst = mb.stage_bufs;
                        let next_opt = if has_next { Some(&next_ids) } else { None };
                        let ok = eng.execute_tile(buf_id, &cur_ids, next_opt, &dst, |ids, slab_ptr| {
                            self.stage_b12x_tile(ids, slab_ptr);
                        });
                        mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                    } else {
                        mb.done.status.store(2, Ordering::Relaxed);
                    }
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_MOE_FORWARD => {
                    let t0 = std::time::Instant::now();
                    if num_tokens <= 32 {
                        if let Some(prev_t) = last_done_instant {
                            let gap_ns = t0.duration_since(prev_t).as_nanos() as u64;
                            if gap_ns < 50_000_000 { // ignore idle gaps > 50 ms between requests
                                if layer_id == last_done_layer + 1 {
                                    inter_layer_ns += gap_ns;
                                    inter_layer_cnt += 1;
                                } else if last_done_layer == num_layers - 1 && layer_id == 0 {
                                    inter_step_ns += gap_ns;
                                    inter_step_cnt += 1;
                                }
                            }
                        }
                    }
                    let mut unique_cnt = 0usize;
                    let mut t_after_zero_ns = 0u64;
                    let mut t_before_pack_ns = 0u64;
                    let door_flags = mb.door.flags;
                    let mut miss_local_eids = [0u16; mailbox::MAX_MAILBOX_ROUTES];
                    let mut miss_local_cnt = 0usize;
                    let mut hot_hits_snap = [0u32; mailbox::MAX_HOT_SLOTS_TRACKED];
                    if num_tokens <= 32 && (door_flags & 1) != 0 {
                        hot_hits_snap.copy_from_slice(&mb.hot_hits);
                    }
                    if num_routes > 0 && num_tokens > 0 {
                        let out_len = num_tokens * h;
                        let layer_off = layer_id * num_experts;
                        let mut routes_local = [CpuRoute::default(); mailbox::MAX_MAILBOX_ROUTES];
                        let mut seen = [0u64; 8]; // bitset up to 512 experts
                        let mut active_tok_mask = [0u64; 4]; // bitset up to 256 tokens
                        let ps_match = last_prestashed_layer == layer_id;

                        // Fast per-layer EMA (alpha=0.65 -> half-life ~1.6 steps, proven +48% to +110%
                        // more L3 hits on 15.25M real DS4.1 routes; 384 f32s = 1.5 KiB in L1, < 0.05 us!)
                        if num_tokens <= 32 {
                            for v in miss_scores[layer_id].iter_mut() {
                                *v *= 0.65;
                            }
                        }

                        for i in 0..num_routes {
                            let mut r = mb.routes[i];
                            let tid = r.token_id as usize;
                            if tid < 256 {
                                active_tok_mask[tid >> 6] |= 1u64 << (tid & 63);
                            }
                            let local_e = r.expert_id as usize;
                            if local_e < num_experts {
                                if num_tokens <= 32 && miss_local_cnt < mailbox::MAX_MAILBOX_ROUTES {
                                    miss_local_eids[miss_local_cnt] = local_e as u16;
                                    miss_local_cnt += 1;
                                }
                                miss_counts[layer_id][local_e] += 1;
                                let w = local_e >> 6;
                                let bit = 1u64 << (local_e & 63);
                                if w < 8 && (seen[w] & bit) == 0 {
                                    seen[w] |= bit;
                                    unique_cnt += 1;
                                    if num_tokens <= 32 {
                                        miss_scores[layer_id][local_e] += 1.0;
                                    }
                                    if ps_match && last_prestashed[..last_prestashed_cnt].contains(&(r.expert_id)) {
                                        prestash_hits += 1;
                                    }
                                }
                                if ps_match && last_prestashed[..last_prestashed_cnt].contains(&(r.expert_id)) {
                                    r.flags |= 1; // temporal read (already in L3!)
                                }
                            }
                            r.expert_id = (local_e + layer_off) as u16;
                            routes_local[i] = r;
                        }
                        t_after_zero_ns = t0.elapsed().as_nanos() as u64;

                        // Direct-pack Phase B: each NUMA lane zeroes its own L1 tile & packs directly -> mb.out_bf16!
                        self.forward_bf16_direct(
                            num_tokens,
                            active_tok_mask,
                            &mb.x_bf16[..num_tokens * h],
                            &routes_local[..num_routes],
                            &mut out_f32[..out_len],
                            mb.out_bf16.as_ptr() as *mut u16,
                        );
                        t_before_pack_ns = t0.elapsed().as_nanos() as u64;
                    }
                    mb.done.status.store(0, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                    let t_done = std::time::Instant::now();
                    last_done_instant = Some(t_done);
                    last_done_layer = layer_id;

                    let elapsed_ns = t_done.duration_since(t0).as_nanos() as u64;
                    total_calls += 1;
                    if num_tokens <= 32 {
                        decode_calls += 1;
                        decode_tokens += num_tokens as u64;
                        decode_routes += num_routes as u64;
                        decode_unique += unique_cnt as u64;
                        decode_cpu_ns += elapsed_ns;
                        decode_unpack_ns += t_after_zero_ns;
                        decode_pack_ns += elapsed_ns.saturating_sub(t_before_pack_ns);
                        let us = elapsed_ns as f64 / 1000.0;
                        if decode_cpu_samples_us.len() < 16384 {
                            decode_cpu_samples_us.push(us as f32);
                        }
                        if us > decode_max_us {
                            decode_max_us = us;
                        }
                        // Phase 3.5: Observe GPU hot hits + CPU misses (post-done_seq -> 0 us latency penalty!)
                        if swapper.is_enabled() && layer_id < mailbox::MAX_HOT_LAYERS {
                            swapper.observe_layer(
                                layer_id,
                                &mb.layer_hot[layer_id],
                                &mb.layer_tiles[layer_id],
                                (door_flags & 1) != 0,
                                &hot_hits_snap,
                                &miss_local_eids[..miss_local_cnt],
                            );
                            if layer_id == num_layers - 1 {
                                // Run pipelined async DMA swaps strictly inside the ~3.4-3.9 ms DSpark draft window!
                                // NEVER call CUDA driver APIs during layers 0..38 so `gpu_inter_layer` stays at 0 overhead!
                                swapper.run_inter_step_swaps(
                                    &mb.door.doorbell_seq,
                                    last_seq,
                                    &mut miss_scores,
                                    |global_eid, slab_ptr| {
                                        self.repack_single_expert_b12x(global_eid, slab_ptr);
                                    },
                                );
                            }
                        }
                        // Phase 2: Interruptible attention-window L3 pre-stash for Layer (L+1)!
                        if cfg.prestash_k > 0 {
                            let next_l = (layer_id + 1) % num_layers;
                            let k = cfg.prestash_k.min(16);
                            let scores = &miss_scores[next_l];
                            // Fast O(E * K) top-K selection (E=384, K=5..8 -> < 0.3 us!)
                            let mut top_idx = [0u16; 16];
                            let mut top_val = [0.0f32; 16];
                            let mut found = 0usize;
                            for (e, &sc) in scores.iter().enumerate() {
                                if sc <= 1e-4 {
                                    continue;
                                }
                                if found < k {
                                    top_idx[found] = e as u16;
                                    top_val[found] = sc;
                                    found += 1;
                                } else {
                                    let mut min_j = 0usize;
                                    for j in 1..k {
                                        if top_val[j] < top_val[min_j] {
                                            min_j = j;
                                        }
                                    }
                                    if sc > top_val[min_j] {
                                        top_idx[min_j] = e as u16;
                                        top_val[min_j] = sc;
                                    }
                                }
                            }
                            // Insertion-sort top `found` descending so highest-probability cold experts
                            // are ALWAYS pre-stashed first before any early GPU doorbell interrupt!
                            for a in 1..found {
                                let v = top_val[a];
                                let idx = top_idx[a];
                                let mut b = a;
                                while b > 0 && top_val[b - 1] < v {
                                    top_val[b] = top_val[b - 1];
                                    top_idx[b] = top_idx[b - 1];
                                    b -= 1;
                                }
                                top_val[b] = v;
                                top_idx[b] = idx;
                            }
                            if found > 0 {
                                let next_off = (next_l * num_experts) as u16;
                                let mut global_ids = [0u16; 16];
                                for j in 0..found {
                                    last_prestashed[j] = top_idx[j];
                                    global_ids[j] = next_off + top_idx[j];
                                }
                                last_prestashed_layer = next_l;
                                last_prestashed_cnt = found;
                                prestash_calls += 1;
                                if self.prestash_l3_interruptible(&global_ids[..found], &mb.door.doorbell_seq, last_seq) {
                                    prestash_aborts += 1;
                                }
                            } else {
                                last_prestashed_layer = usize::MAX;
                                last_prestashed_cnt = 0;
                            }
                        }
                        if decode_calls % 4000 == 0 {
                            let avg_us = (decode_cpu_ns as f64) / (decode_calls as f64 * 1000.0);
                            let avg_r = (decode_routes as f64) / (decode_calls as f64);
                            let avg_u = (decode_unique as f64) / (decode_calls as f64);
                            let tot_obs = swapper.total_hot_hits + swapper.total_cold_misses;
                            let hit_pct = if tot_obs > 0 {
                                100.0 * (swapper.total_hot_hits as f64) / (tot_obs as f64)
                            } else {
                                0.0
                            };
                            eprintln!(
                                "[xflare-cpu] decode_calls={} avg_cpu={:.1}us max={:.1}us avg_routes={:.2} avg_uniq={:.2} prestash={}(aborts={},hits={}) dyn_swaps={}(hit={:.1}%,aborts={})",
                                decode_calls, avg_us, decode_max_us, avg_r, avg_u, prestash_calls, prestash_aborts, prestash_hits,
                                swapper.total_swaps, hit_pct, swapper.total_aborts
                            );
                        }
                    }
                }
                _ => {
                    mb.done.status.store(2, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
            }
        }

        if total_calls > 0 {
            let dc = decode_calls.max(1) as f64;
            let avg_us = (decode_cpu_ns as f64) / (dc * 1000.0);
            let avg_zero_us = (decode_unpack_ns as f64) / (dc * 1000.0);
            let avg_pack_us = (decode_pack_ns as f64) / (dc * 1000.0);
            let avg_tok = (decode_tokens as f64) / dc;
            let avg_r = (decode_routes as f64) / dc;
            let avg_u = (decode_unique as f64) / dc;
            let avg_gap_us = if inter_layer_cnt > 0 { (inter_layer_ns as f64) / (inter_layer_cnt as f64 * 1000.0) } else { 0.0 };
            let avg_step_gap_us = if inter_step_cnt > 0 { (inter_step_ns as f64) / (inter_step_cnt as f64 * 1000.0) } else { 0.0 };
            let est_step_ms = (40.0 * avg_us + 39.0 * avg_gap_us + avg_step_gap_us) / 1000.0;
            let (p50, p95, p99) = if !decode_cpu_samples_us.is_empty() {
                decode_cpu_samples_us.sort_by(|a, b| a.total_cmp(b));
                let n = decode_cpu_samples_us.len();
                (
                    decode_cpu_samples_us[n * 50 / 100],
                    decode_cpu_samples_us[n * 95 / 100],
                    decode_cpu_samples_us[n * 99 / 100],
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            swapper.try_flush_pending(true, None);
            if let Some(ref eng) = stage_dma {
                eprintln!(
                    "[xflare-stage-dma SUMMARY] total_tiles={} lookahead_hits={} ({:.1}%)",
                    eng.total_tiles,
                    eng.lookahead_hits,
                    if eng.total_tiles > 0 { 100.0 * eng.lookahead_hits as f64 / eng.total_tiles as f64 } else { 0.0 },
                );
            }
            let tot_obs = swapper.total_hot_hits + swapper.total_cold_misses;
            let hit_pct = if tot_obs > 0 {
                100.0 * (swapper.total_hot_hits as f64) / (tot_obs as f64)
            } else {
                0.0
            };
            let sw_n = swapper.total_swaps.max(1) as f64;
            eprintln!(
                "[xflare-cpu SUMMARY] total_calls={} decode_calls={} avg_tok={:.2} avg_routes={:.2} avg_uniq={:.2} | avg_cpu={:.1}us (p50={:.1} p95={:.1} p99={:.1} prep={:.1} pack={:.1} max={:.1}us) | gpu_inter_layer={:.1}us gpu_inter_step={:.1}us | est_step={:.2}ms | prestash={}(aborts={},hits={}) | dyn_swaps={}(gpu_hit={:.1}%,aborts={},evict={:.0}us,repack={:.0}us,dma={:.0}us,pub={:.0}us)",
                total_calls, decode_calls, avg_tok, avg_r, avg_u,
                avg_us, p50, p95, p99, avg_zero_us, avg_pack_us, decode_max_us,
                avg_gap_us, avg_step_gap_us, est_step_ms,
                prestash_calls, prestash_aborts, prestash_hits,
                swapper.total_swaps, hit_pct, swapper.total_aborts,
                swapper.evict_ns as f64 / (sw_n * 1000.0),
                swapper.repack_ns as f64 / (sw_n * 1000.0),
                swapper.dma_enq_ns as f64 / (sw_n * 1000.0),
                swapper.pub_ns as f64 / (sw_n * 1000.0),
            );
        }
        if let Some(ref dump_path) = cfg.dump_profile_path {
            let payload = serde_json::json!({
                "num_layers": num_layers,
                "num_experts": num_experts,
                "decode_calls": decode_calls,
                "miss_counts": miss_counts,
            });
            if let Ok(s) = serde_json::to_string(&payload) {
                let _ = std::fs::write(dump_path, s);
                eprintln!("[xflare-cpu] Dumped 40-layer miss histogram -> {:?}", dump_path);
            }
        }
    }

    /// Reference scalar FP32 verification of a single route against the exact packed shard.
    pub fn forward_scalar_ref(&self, x_mxfp8: &[u8], x_scales: &[u8], routes: &[CpuRoute], num_tokens: usize) -> Vec<f32> {
        let h = self.exec.geom.hidden;
        let i_total = self.exec.geom.inter;
        let i_n = i_total / self.exec.num_nodes;
        let h_n = h / self.exec.num_nodes;
        let h_blks = h / 32;
        let i_blks = i_total / 32;
        let gu_rb = self.exec.geom.gate_up_row_bytes();
        let dn_rb = self.exec.geom.down_row_bytes();
        let limit = match self.exec.geom.act {
            GatedAct::ClampedSwiGlu { limit } => limit,
            GatedAct::SwiGlu => 0.0,
        };

        // Unpack x_mxfp8 -> exact f32 via bf16 unpacker
        let mut x_f32 = vec![0.0f32; num_tokens * h];
        let mut tmp_bf16 = [0u16; 32];
        for t in 0..num_tokens {
            for b in 0..h_blks {
                unsafe {
                    unpack_mxfp8_32_to_bf16(x_mxfp8.as_ptr().add(t * h + b * 32), x_scales[t * h_blks + b], tmp_bf16.as_mut_ptr());
                }
                for j in 0..32 {
                    x_f32[t * h + b * 32 + j] = f32::from_bits((tmp_bf16[j] as u32) << 16);
                }
            }
        }

        let mut out = vec![0.0f32; num_tokens * h];
        for route in routes {
            let e = route.expert_id as usize;
            let t = route.token_id as usize;
            let mut mid = vec![0.0f32; i_total];
            for n in 0..self.exec.num_nodes {
                let shard = &self.exec.shards[n];
                let base = unsafe { shard.gate_up_ptr(e) };
                for r in 0..i_n {
                    let rp = unsafe { base.add(r * gu_rb) };
                    let mut g_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    for b in 0..h_blks {
                        let sg = unsafe { *rp.add(b) };
                        let su = unsafe { *rp.add(h_blks + b) };
                        let wp = unsafe { rp.add(2 * h_blks + b * 32) };
                        for j in 0..32 {
                            let bg = unsafe { *wp.add(j / 2) };
                            let bu = unsafe { *wp.add(16 + j / 2) };
                            let ng = if (j & 1) == 0 { bg & 0xF } else { bg >> 4 } as usize;
                            let nu = if (j & 1) == 0 { bu & 0xF } else { bu >> 4 } as usize;
                            let wg = f32::from_bits((MXFP4_LUT.tbl[sg as usize][ng] as u32) << 16);
                            let wu = f32::from_bits((MXFP4_LUT.tbl[su as usize][nu] as u32) << 16);
                            let xv = x_f32[t * h + b * 32 + j];
                            g_acc += wg * xv;
                            u_acc += wu * xv;
                        }
                    }
                    if limit > 0.0 {
                        u_acc = u_acc.clamp(-limit, limit);
                        if g_acc > limit { g_acc = limit; }
                    }
                    let mv = f32::from_bits((f32_to_bf16(fast_silu(g_acc) * u_acc) as u32) << 16);
                    mid[n * i_n + r] = mv;
                }
            }
            for n in 0..self.exec.num_nodes {
                let shard = &self.exec.shards[n];
                let base = unsafe { shard.down_ptr(e) };
                for r in 0..h_n {
                    let rp = unsafe { base.add(r * dn_rb) };
                    let mut acc = 0.0f32;
                    for b in 0..i_blks {
                        let sd = unsafe { *rp.add(b) };
                        let wp = unsafe { rp.add(i_blks + b * 16) };
                        for j in 0..32 {
                            let bd = unsafe { *wp.add(j / 2) };
                            let nd = if (j & 1) == 0 { bd & 0xF } else { bd >> 4 } as usize;
                            let wd = f32::from_bits((MXFP4_LUT.tbl[sd as usize][nd] as u32) << 16);
                            acc += wd * mid[b * 32 + j];
                        }
                    }
                    out[t * h + n * h_n + r] += acc * route.weight;
                }
            }
        }
        out
    }
}

impl Drop for HostExpertEngine {
    fn drop(&mut self) {
        self.exec.shutdown.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
