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

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::arch::x86_64::*;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

pub const MAX_NODES: usize = 16;
pub const MAX_TOKENS: usize = 24;
pub const MAX_ROUTES: usize = 192; // 24 tokens * 8 top_k max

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

/// Unpack 32 MXFP4 weights (16 packed bytes + 1 UE8M0 scale byte) into two 256-bit BF16 vectors
/// `(even_16, odd_16)` using zero-cross-lane `vpmovzxbw` + 256-bit `vpermw`.
/// Measured 0.71 ns/block (M=1) and 0.96 ns/block (M=2) on Zen 4 EPYC 9334.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn unpack_mxfp4_32_256(p: *const u8, scale: u8, mask0f: __m256i) -> (__m256bh, __m256bh) {
    unsafe {
        let bytes16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p as *const __m128i));
        let lut = _mm256_load_si256(MXFP4_LUT.tbl[scale as usize].as_ptr() as *const __m256i);
        let lo_idx = _mm256_and_si256(bytes16, mask0f);
        let hi_idx = _mm256_srli_epi16(bytes16, 4);
        let w_lo = _mm256_permutexvar_epi16(lo_idx, lut);
        let w_hi = _mm256_permutexvar_epi16(hi_idx, lut);
        (
            std::mem::transmute::<__m256i, __m256bh>(w_lo),
            std::mem::transmute::<__m256i, __m256bh>(w_hi),
        )
    }
}

#[repr(C, align(64))]
struct EvenOddPerm([i16; 32]);

static EVEN_ODD_PERM: EvenOddPerm = EvenOddPerm([
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
]);

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let s2 = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

/// Exact 32-wide block-32 MXFP8 (`E4M3FN + UE8M0`) -> BF16 decode stored in even/odd split order
/// `[e0,e2..e30, e1,e3..e31]` for zero-overhead 256-bit `vpermw` against native b12x MXFP4 weights.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
pub unsafe fn unpack_mxfp8_32_to_bf16_evenodd(p: *const u8, scale: u8, dst: *mut u16) {
    unsafe {
        let mut tmp = [0u16; 32];
        unpack_mxfp8_32_to_bf16(p, scale, tmp.as_mut_ptr());
        let v = _mm512_loadu_si512(tmp.as_ptr() as *const __m512i);
        let perm = _mm512_load_si512(EVEN_ODD_PERM.0.as_ptr() as *const __m512i);
        let eo = _mm512_permutexvar_epi16(perm, v);
        _mm512_storeu_si512(dst as *mut __m512i, eo);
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

fn pin_current_thread(cpu: usize) {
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
                // MADV_POPULATE_WRITE = 23 (Linux 5.14+)
                if libc::madvise(aligned_ptr as *mut c_void, aligned_len, 23) != 0 {
                    for off in (0..aligned_len).step_by(4096) {
                        ptr::write_volatile(aligned_ptr.add(off), 0);
                    }
                }
            }
        } else {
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
}

/// Shared execution context polled by all worker threads (spin-first, zero OS syscall during decode).
struct SharedExec {
    geom: MoeGeometry,
    num_nodes: usize,
    lanes_per_node: usize,
    use_nta_for_cold: AtomicBool,
    shutdown: AtomicBool,

    // Job doorbell (1 cache line)
    job_seq: AlignedAtomicU64,
    task_kind: AtomicU32,

    // Active job payload (written before job_seq.store(Release))
    num_groups: AtomicU32,
    groups: [ExpertGroup; MAX_ROUTES],
    prestash_count: AtomicU32,
    prestash_experts: [u16; 32],

    // Input activations (unpacked BF16 [MAX_TOKENS, H]) and shared intermediate [MAX_ROUTES, I] BF16
    x_bf16: *mut u16,
    mid_bf16: *mut u16,
    // Output pointer (disjoint H/num_nodes slices per node!)
    out_f32: AtomicU64,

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
/// Uses 256-bit `vpmovzxbw + vpermw + vdpbf16ps` with `R=2` row blocking for `M <= 2`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn run_gate_up_tile<const M: usize>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    use_nta: bool,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let i_n = i_total / exec.num_nodes;
        let n_blocks = h / 32;
        let row_bytes = exec.geom.gate_up_row_bytes();
        let shard = &exec.shards[node];
        let base_ptr = shard.gate_up_ptr(grp.expert_id as usize);
        let mask0f = _mm256_set1_epi16(0x000f);

        let mut xs: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            xs[t] = exec.x_bf16.add((grp.tokens[t] as usize) * h);
        }

        let limit = match exec.geom.act {
            GatedAct::ClampedSwiGlu { limit } => limit,
            GatedAct::SwiGlu => 0.0,
        };

        let mut r = r0;
        if M == 1 {
            // M=1: R=2 rows x 2 matrices (gate+up) x 2 (lo/hi) = 8 YMM accumulators -> 0 spills!
            let x0 = xs[0];
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let sg0 = row0;
                let su0 = row0.add(n_blocks);
                let w0 = row0.add(2 * n_blocks);

                let row1 = row0.add(row_bytes);
                let sg1 = row1;
                let su1 = row1.add(n_blocks);
                let w1 = row1.add(2 * n_blocks);

                let mut ag0l = _mm256_setzero_ps();
                let mut ag0h = _mm256_setzero_ps();
                let mut au0l = _mm256_setzero_ps();
                let mut au0h = _mm256_setzero_ps();
                let mut ag1l = _mm256_setzero_ps();
                let mut ag1h = _mm256_setzero_ps();
                let mut au1l = _mm256_setzero_ps();
                let mut au1h = _mm256_setzero_ps();

                for b in 0..n_blocks {
                    if (b & 1) == 0 && b + 16 < n_blocks {
                        let pf0 = w0.add((b + 16) * 32) as *const i8;
                        let pf1 = w1.add((b + 16) * 32) as *const i8;
                        if use_nta {
                            _mm_prefetch(pf0, _MM_HINT_NTA);
                            _mm_prefetch(pf1, _MM_HINT_NTA);
                        } else {
                            _mm_prefetch(pf0, _MM_HINT_T0);
                            _mm_prefetch(pf1, _MM_HINT_T0);
                        }
                    }
                    let c = b * 32;
                    let xlb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x0.add(c) as *const __m256i));
                    let xhb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x0.add(c + 16) as *const __m256i));
                    let wp0 = w0.add(b * 32);
                    let (wg0l, wg0h) = unpack_mxfp4_32_256(wp0, *sg0.add(b), mask0f);
                    let (wu0l, wu0h) = unpack_mxfp4_32_256(wp0.add(16), *su0.add(b), mask0f);
                    ag0l = _mm256_dpbf16_ps(ag0l, wg0l, xlb);
                    ag0h = _mm256_dpbf16_ps(ag0h, wg0h, xhb);
                    au0l = _mm256_dpbf16_ps(au0l, wu0l, xlb);
                    au0h = _mm256_dpbf16_ps(au0h, wu0h, xhb);
                    let wp1 = w1.add(b * 32);
                    let (wg1l, wg1h) = unpack_mxfp4_32_256(wp1, *sg1.add(b), mask0f);
                    let (wu1l, wu1h) = unpack_mxfp4_32_256(wp1.add(16), *su1.add(b), mask0f);
                    ag1l = _mm256_dpbf16_ps(ag1l, wg1l, xlb);
                    ag1h = _mm256_dpbf16_ps(ag1h, wg1h, xhb);
                    au1l = _mm256_dpbf16_ps(au1l, wu1l, xlb);
                    au1h = _mm256_dpbf16_ps(au1h, wu1h, xhb);
                }

                let col0 = node * i_n + r;
                let dst_col0 = (col0 & !31) + ((col0 & 1) << 4) + ((col0 & 31) >> 1);
                let col1 = col0 + 1;
                let dst_col1 = (col1 & !31) + ((col1 & 1) << 4) + ((col1 & 31) >> 1);
                let mut g0 = hsum256_ps(_mm256_add_ps(ag0l, ag0h));
                let mut u0 = hsum256_ps(_mm256_add_ps(au0l, au0h));
                let mut g1 = hsum256_ps(_mm256_add_ps(ag1l, ag1h));
                let mut u1 = hsum256_ps(_mm256_add_ps(au1l, au1h));
                if limit > 0.0 {
                    u0 = u0.clamp(-limit, limit);
                    if g0 > limit { g0 = limit; }
                    u1 = u1.clamp(-limit, limit);
                    if g1 > limit { g1 = limit; }
                }
                let row_off = (grp.row_base as usize) * i_total;
                *exec.mid_bf16.add(row_off + dst_col0) = f32_to_bf16(fast_silu(g0) * u0);
                *exec.mid_bf16.add(row_off + dst_col1) = f32_to_bf16(fast_silu(g1) * u1);
                r += 2;
            }
        } else if M == 2 {
            // M=2: R=1 row x 2 matrices (gate+up) x 2 tokens x 2 (lo/hi) = 8 scalar YMM accumulators -> 0 spills!
            let x0 = xs[0];
            let x1 = xs[1];
            while r < r1 {
                let row_ptr = base_ptr.add(r * row_bytes);
                let sg_ptr = row_ptr;
                let su_ptr = row_ptr.add(n_blocks);
                let w_ptr = row_ptr.add(2 * n_blocks);

                let mut ag0l = _mm256_setzero_ps();
                let mut ag0h = _mm256_setzero_ps();
                let mut au0l = _mm256_setzero_ps();
                let mut au0h = _mm256_setzero_ps();
                let mut ag1l = _mm256_setzero_ps();
                let mut ag1h = _mm256_setzero_ps();
                let mut au1l = _mm256_setzero_ps();
                let mut au1h = _mm256_setzero_ps();

                for b in 0..n_blocks {
                    if (b & 1) == 0 && b + 16 < n_blocks {
                        let pf = w_ptr.add((b + 16) * 32) as *const i8;
                        if use_nta {
                            _mm_prefetch(pf, _MM_HINT_NTA);
                        } else {
                            _mm_prefetch(pf, _MM_HINT_T0);
                        }
                    }
                    let c = b * 32;
                    let x0l = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x0.add(c) as *const __m256i));
                    let x0h = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x0.add(c + 16) as *const __m256i));
                    let x1l = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x1.add(c) as *const __m256i));
                    let x1h = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x1.add(c + 16) as *const __m256i));
                    let wp = w_ptr.add(b * 32);
                    let (wgl, wgh) = unpack_mxfp4_32_256(wp, *sg_ptr.add(b), mask0f);
                    let (wul, wuh) = unpack_mxfp4_32_256(wp.add(16), *su_ptr.add(b), mask0f);
                    ag0l = _mm256_dpbf16_ps(ag0l, wgl, x0l);
                    ag0h = _mm256_dpbf16_ps(ag0h, wgh, x0h);
                    au0l = _mm256_dpbf16_ps(au0l, wul, x0l);
                    au0h = _mm256_dpbf16_ps(au0h, wuh, x0h);
                    ag1l = _mm256_dpbf16_ps(ag1l, wgl, x1l);
                    ag1h = _mm256_dpbf16_ps(ag1h, wgh, x1h);
                    au1l = _mm256_dpbf16_ps(au1l, wul, x1l);
                    au1h = _mm256_dpbf16_ps(au1h, wuh, x1h);
                }

                let col = node * i_n + r;
                let dst_col = (col & !31) + ((col & 1) << 4) + ((col & 31) >> 1);
                let mut g0 = hsum256_ps(_mm256_add_ps(ag0l, ag0h));
                let mut u0 = hsum256_ps(_mm256_add_ps(au0l, au0h));
                let mut g1 = hsum256_ps(_mm256_add_ps(ag1l, ag1h));
                let mut u1 = hsum256_ps(_mm256_add_ps(au1l, au1h));
                if limit > 0.0 {
                    u0 = u0.clamp(-limit, limit);
                    if g0 > limit { g0 = limit; }
                    u1 = u1.clamp(-limit, limit);
                    if g1 > limit { g1 = limit; }
                }
                let base0 = (grp.row_base as usize) * i_total;
                *exec.mid_bf16.add(base0 + dst_col) = f32_to_bf16(fast_silu(g0) * u0);
                *exec.mid_bf16.add(base0 + i_total + dst_col) = f32_to_bf16(fast_silu(g1) * u1);
                r += 1;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let sg_ptr = row_ptr;
            let su_ptr = row_ptr.add(n_blocks);
            let w_ptr = row_ptr.add(2 * n_blocks);

            let mut ag = [_mm256_setzero_ps(); M];
            let mut au = [_mm256_setzero_ps(); M];

            for b in 0..n_blocks {
                if (b & 1) == 0 && b + 16 < n_blocks {
                    let pf = w_ptr.add((b + 16) * 32) as *const i8;
                    if use_nta {
                        _mm_prefetch(pf, _MM_HINT_NTA);
                    } else {
                        _mm_prefetch(pf, _MM_HINT_T0);
                    }
                }
                let wp = w_ptr.add(b * 32);
                let (wgl, wgh) = unpack_mxfp4_32_256(wp, *sg_ptr.add(b), mask0f);
                let (wul, wuh) = unpack_mxfp4_32_256(wp.add(16), *su_ptr.add(b), mask0f);
                let c = b * 32;
                for t in 0..M {
                    let xlb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(xs[t].add(c) as *const __m256i));
                    let xhb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(xs[t].add(c + 16) as *const __m256i));
                    ag[t] = _mm256_dpbf16_ps(ag[t], wgl, xlb);
                    au[t] = _mm256_dpbf16_ps(au[t], wul, xlb);
                    ag[t] = _mm256_dpbf16_ps(ag[t], wgh, xhb);
                    au[t] = _mm256_dpbf16_ps(au[t], wuh, xhb);
                }
            }

            let col = node * i_n + r;
            let dst_col = (col & !31) + ((col & 1) << 4) + ((col & 31) >> 1);
            for t in 0..M {
                let mut g = hsum256_ps(ag[t]);
                let mut u = hsum256_ps(au[t]);
                if limit > 0.0 {
                    u = u.clamp(-limit, limit);
                    if g > limit { g = limit; }
                }
                let val = fast_silu(g) * u;
                let dst = exec.mid_bf16.add((grp.row_base as usize + t) * i_total + dst_col);
                *dst = f32_to_bf16(val);
            }
            r += 1;
        }
    }
}

/// Phase B kernel: Down projection using 256-bit `vpmovzxbw + vpermw + vdpbf16ps` with
/// `R=4` split-accumulator row blocking for `M <= 2` and `R=2` for `M <= 4`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn run_down_tile<const M: usize>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    use_nta: bool,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let h_n = h / exec.num_nodes;
        let n_blocks = i_total / 32;
        let row_bytes = exec.geom.down_row_bytes();
        let shard = &exec.shards[node];
        let base_ptr = shard.down_ptr(grp.expert_id as usize);
        let mask0f = _mm256_set1_epi16(0x000f);

        let mut mids: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            mids[t] = exec.mid_bf16.add((grp.row_base as usize + t) * i_total);
        }

        let mut r = r0;
        if M <= 2 {
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(n_blocks);
                let w1 = row1.add(n_blocks);
                let w2 = row2.add(n_blocks);
                let w3 = row3.add(n_blocks);

                let mut a0l = [_mm256_setzero_ps(); M];
                let mut a0h = [_mm256_setzero_ps(); M];
                let mut a1l = [_mm256_setzero_ps(); M];
                let mut a1h = [_mm256_setzero_ps(); M];
                let mut a2l = [_mm256_setzero_ps(); M];
                let mut a2h = [_mm256_setzero_ps(); M];
                let mut a3l = [_mm256_setzero_ps(); M];
                let mut a3h = [_mm256_setzero_ps(); M];

                for b in 0..n_blocks {
                    if (b & 3) == 0 && b + 16 < n_blocks {
                        let off = (b + 16) * 16;
                        if use_nta {
                            _mm_prefetch(w0.add(off) as *const i8, _MM_HINT_NTA);
                            _mm_prefetch(w1.add(off) as *const i8, _MM_HINT_NTA);
                            _mm_prefetch(w2.add(off) as *const i8, _MM_HINT_NTA);
                            _mm_prefetch(w3.add(off) as *const i8, _MM_HINT_NTA);
                        } else {
                            _mm_prefetch(w0.add(off) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(w1.add(off) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(w2.add(off) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(w3.add(off) as *const i8, _MM_HINT_T0);
                        }
                    }
                    let c = b * 32;
                    let mut ml = [_mm256_setzero_si256(); M];
                    let mut mh = [_mm256_setzero_si256(); M];
                    for t in 0..M {
                        ml[t] = _mm256_loadu_si256(mids[t].add(c) as *const __m256i);
                        mh[t] = _mm256_loadu_si256(mids[t].add(c + 16) as *const __m256i);
                    }
                    let (wd0l, wd0h) = unpack_mxfp4_32_256(w0.add(b * 16), *row0.add(b), mask0f);
                    let (wd1l, wd1h) = unpack_mxfp4_32_256(w1.add(b * 16), *row1.add(b), mask0f);
                    for t in 0..M {
                        let mlb = std::mem::transmute::<__m256i, __m256bh>(ml[t]);
                        let mhb = std::mem::transmute::<__m256i, __m256bh>(mh[t]);
                        a0l[t] = _mm256_dpbf16_ps(a0l[t], wd0l, mlb);
                        a0h[t] = _mm256_dpbf16_ps(a0h[t], wd0h, mhb);
                        a1l[t] = _mm256_dpbf16_ps(a1l[t], wd1l, mlb);
                        a1h[t] = _mm256_dpbf16_ps(a1h[t], wd1h, mhb);
                    }
                    let (wd2l, wd2h) = unpack_mxfp4_32_256(w2.add(b * 16), *row2.add(b), mask0f);
                    let (wd3l, wd3h) = unpack_mxfp4_32_256(w3.add(b * 16), *row3.add(b), mask0f);
                    for t in 0..M {
                        let mlb = std::mem::transmute::<__m256i, __m256bh>(ml[t]);
                        let mhb = std::mem::transmute::<__m256i, __m256bh>(mh[t]);
                        a2l[t] = _mm256_dpbf16_ps(a2l[t], wd2l, mlb);
                        a2h[t] = _mm256_dpbf16_ps(a2h[t], wd2h, mhb);
                        a3l[t] = _mm256_dpbf16_ps(a3l[t], wd3l, mlb);
                        a3h[t] = _mm256_dpbf16_ps(a3h[t], wd3h, mhb);
                    }
                }

                let out_col = node * h_n + r;
                for t in 0..M {
                    let wt = grp.weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * h + out_col);
                    *base_out += hsum256_ps(_mm256_add_ps(a0l[t], a0h[t])) * wt;
                    *base_out.add(1) += hsum256_ps(_mm256_add_ps(a1l[t], a1h[t])) * wt;
                    *base_out.add(2) += hsum256_ps(_mm256_add_ps(a2l[t], a2h[t])) * wt;
                    *base_out.add(3) += hsum256_ps(_mm256_add_ps(a3l[t], a3h[t])) * wt;
                }
                r += 4;
            }
        } else if M <= 4 {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(n_blocks);
                let w1 = row1.add(n_blocks);

                let mut a0 = [_mm256_setzero_ps(); M];
                let mut a1 = [_mm256_setzero_ps(); M];

                for b in 0..n_blocks {
                    if (b & 3) == 0 && b + 16 < n_blocks {
                        let off = (b + 16) * 16;
                        if use_nta {
                            _mm_prefetch(w0.add(off) as *const i8, _MM_HINT_NTA);
                            _mm_prefetch(w1.add(off) as *const i8, _MM_HINT_NTA);
                        } else {
                            _mm_prefetch(w0.add(off) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(w1.add(off) as *const i8, _MM_HINT_T0);
                        }
                    }
                    let c = b * 32;
                    let (wd0l, wd0h) = unpack_mxfp4_32_256(w0.add(b * 16), *row0.add(b), mask0f);
                    let (wd1l, wd1h) = unpack_mxfp4_32_256(w1.add(b * 16), *row1.add(b), mask0f);
                    for t in 0..M {
                        let mlb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(mids[t].add(c) as *const __m256i));
                        let mhb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(mids[t].add(c + 16) as *const __m256i));
                        a0[t] = _mm256_dpbf16_ps(a0[t], wd0l, mlb);
                        a1[t] = _mm256_dpbf16_ps(a1[t], wd1l, mlb);
                        a0[t] = _mm256_dpbf16_ps(a0[t], wd0h, mhb);
                        a1[t] = _mm256_dpbf16_ps(a1[t], wd1h, mhb);
                    }
                }

                let out_col = node * h_n + r;
                for t in 0..M {
                    let wt = grp.weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * h + out_col);
                    *base_out += hsum256_ps(a0[t]) * wt;
                    *base_out.add(1) += hsum256_ps(a1[t]) * wt;
                }
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let sd_ptr = row_ptr;
            let w_ptr = row_ptr.add(n_blocks);

            let mut acc = [_mm256_setzero_ps(); M];
            for b in 0..n_blocks {
                if (b & 3) == 0 && b + 16 < n_blocks {
                    let pf = w_ptr.add((b + 16) * 16) as *const i8;
                    if use_nta {
                        _mm_prefetch(pf, _MM_HINT_NTA);
                    } else {
                        _mm_prefetch(pf, _MM_HINT_T0);
                    }
                }
                let (wdl, wdh) = unpack_mxfp4_32_256(w_ptr.add(b * 16), *sd_ptr.add(b), mask0f);
                let c = b * 32;
                for t in 0..M {
                    let mlb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(mids[t].add(c) as *const __m256i));
                    let mhb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(mids[t].add(c + 16) as *const __m256i));
                    acc[t] = _mm256_dpbf16_ps(acc[t], wdl, mlb);
                    acc[t] = _mm256_dpbf16_ps(acc[t], wdh, mhb);
                }
            }

            let out_col = node * h_n + r;
            for t in 0..M {
                let val = hsum256_ps(acc[t]) * grp.weights[t];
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
    const GU_GRAIN: usize = 18; // 288 / 18 = 16 tiles/expert/node (exact multiple of 8, divisible by R=2)
    const DN_GRAIN: usize = 16; // 640 / 16 = 40 tiles/expert/node (exact multiple of 8, divisible by R=4)

    let kind = exec.task_kind.load(Ordering::Relaxed);
    if kind == TaskKind::EmptyPing as u32 {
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
        for k in 0..cnt {
            let eid = exec.prestash_experts[k] as usize;
            if start < end {
                unsafe {
                    let p = shard.gate_up_ptr(eid).add(start);
                    *blackhole ^= prestash_range_into_l3(p, end - start);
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

        // --- Phase A: Gate/Up + GatedAct (dynamic tile claiming per node) ---
        let gu_tiles_per_grp = (i_n + GU_GRAIN - 1) / GU_GRAIN;
        let total_gu_tiles = (n_groups * gu_tiles_per_grp) as i32;
        loop {
            let idx = exec.node_phase_a_next[node].0.fetch_add(1, Ordering::Relaxed);
            if idx >= total_gu_tiles {
                break;
            }
            let g = (idx as usize) / gu_tiles_per_grp;
            let t_idx = (idx as usize) % gu_tiles_per_grp;
            let r0 = t_idx * GU_GRAIN;
            let r1 = (r0 + GU_GRAIN).min(i_n);
            let grp = &exec.groups[g];
            let use_nta = use_nta_cfg && (grp.is_l3_hot == 0);
            unsafe {
                dispatch_gate_up(exec, node, grp, r0, r1, use_nta);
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

        // --- Phase B: Down projection (disjoint H/num_nodes output columns per node!) ---
        let out_ptr = exec.out_f32.load(Ordering::Relaxed) as *mut f32;
        let dn_tiles_per_grp = (h_n + DN_GRAIN - 1) / DN_GRAIN;
        let total_dn_tiles = (n_groups * dn_tiles_per_grp) as i32;
        loop {
            let idx = exec.node_phase_b_next[node].0.fetch_add(1, Ordering::Relaxed);
            if idx >= total_dn_tiles {
                break;
            }
            let g = (idx as usize) / dn_tiles_per_grp;
            let t_idx = (idx as usize) % dn_tiles_per_grp;
            let r0 = t_idx * DN_GRAIN;
            let r1 = (r0 + DN_GRAIN).min(h_n);
            let grp = &exec.groups[g];
            let use_nta = use_nta_cfg && (grp.is_l3_hot == 0);
            unsafe {
                dispatch_down(exec, node, grp, r0, r1, out_ptr, use_nta);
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
            job_seq: AlignedAtomicU64(AtomicU64::new(0)),
            task_kind: AtomicU32::new(0),
            num_groups: AtomicU32::new(0),
            groups: [ExpertGroup::default(); MAX_ROUTES],
            prestash_count: AtomicU32::new(0),
            prestash_experts: [0u16; 32],
            x_bf16,
            mid_bf16,
            out_f32: AtomicU64::new(0),
            node_phase_a_next: std::array::from_fn(|_| AlignedAtomicI32(AtomicI32::new(0))),
            node_phase_a_done_lanes: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            node_phase_a_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            node_phase_b_next: std::array::from_fn(|_| AlignedAtomicI32(AtomicI32::new(0))),
            node_phase_b_done_lanes: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            node_done_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            shards,
        });

        let mut handles = Vec::with_capacity(num_nodes * lanes_per_node - 1);
        for n in 0..num_nodes {
            let cpus = &topo.node_cpus[n];
            let spawn_lanes = if n == 0 { lanes_per_node - 1 } else { lanes_per_node };
            for l in 0..spawn_lanes {
                let cpu = cpus[l % cpus.len()];
                let e = Arc::clone(&exec);
                handles.push(thread::spawn(move || worker_main(e, n, l, cpu)));
            }
        }

        // Pin dispatcher as (node=0, lane=lanes_per_node-1) -> 0 SMT collision at lanes=8!
        let disp_cpu = topo.node_cpus[0][(lanes_per_node - 1) % topo.node_cpus[0].len()];
        pin_current_thread(disp_cpu);

        Ok(Self { exec, handles, seq: 0, blackhole: 0 })
    }

    pub fn set_nta_for_cold(&self, enabled: bool) {
        self.exec.use_nta_for_cold.store(enabled, Ordering::Relaxed);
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

    /// Pre-stash `experts` into all 8 CCDs' L2/L3 caches during GPU attention idle window.
    pub fn prestash_l3(&mut self, experts: &[u16]) {
        let cnt = experts.len().min(32);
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
        for g in groups_mut[..n_groups].iter_mut() {
            g.row_base = row_cursor as u16;
            row_cursor += g.m as usize;
        }

        // 3. Reset per-node work claimers and ring doorbell
        for n in 0..self.exec.num_nodes {
            self.exec.node_phase_a_next[n].0.store(0, Ordering::Relaxed);
            self.exec.node_phase_b_next[n].0.store(0, Ordering::Relaxed);
        }
        self.exec.num_groups.store(n_groups as u32, Ordering::Relaxed);
        self.exec.out_f32.store(out_f32.as_mut_ptr() as u64, Ordering::Relaxed);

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
