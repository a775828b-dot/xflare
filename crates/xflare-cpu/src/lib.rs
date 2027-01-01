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

pub mod cold_tier;
pub mod gpu_numa;
#[cfg(feature = "bench-ffi")]
pub mod bench_ffi;
pub mod mailbox;
pub mod sam;
pub mod stage;
pub mod swap;
pub mod xfw;

use serde::{Deserialize, Serialize};
use std::arch::x86_64::*;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const MAX_NODES: usize = 16;
pub const MAX_LANES_PER_NODE: usize = 128;
pub const MAX_TOKENS: usize = 256;
pub const MAX_ROUTES: usize = 4096; // 256 tokens * 16 top_k max (ABI v9 `routes_ext`)

const DEFAULT_IDLE_PARK_MS: u64 = 200;
const IDLE_DISPATCH_SLEEP: Duration = Duration::from_micros(500);

/// Configurable idle park threshold (`XFLARE_IDLE_PARK_MS`, default 200 ms; `0` disables parking).
/// Keeps physical workers hot across 512K KV attention, Vision ViT frames, and chunked prefill gaps,
/// then parks them in lockless `FUTEX_WAIT_PRIVATE` after a turn finishes.
#[inline]
fn idle_park_window() -> Option<Duration> {
    let ms = std::env::var("XFLARE_IDLE_PARK_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(DEFAULT_IDLE_PARK_MS);
    if ms == 0 {
        None
    } else {
        Some(Duration::from_millis(ms.clamp(1, 10_000)))
    }
}

/// Per-layer expert weight quantization format (100% model-agnostic).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertFormat {
    /// Block-32 E2M1 + UE8M0 scale (`MXFP4`), 0-byte expert metadata prefix.
    Mxfp4Block32 = 0,
    /// Block-16 E2M1 + E4M3FN scale + FP32 outer `(amax, denom)` (`NVFP4`), 64-byte `Nvfp4ExpertMeta` prefix.
    Nvfp4Block16 = 1,
    /// Block-32 E4M3FN + UE8M0 scale (`MXFP8`), 0-byte expert metadata prefix.
    Mxfp8Block32 = 2,
    /// Block-16 E2M1 + E4M3FN scale + FP32 per-projection `(scale_up, scale_gu, scale_dn)` (`b12x` ModelOpt NVFP4),
    /// 64-byte `Nvfp4ExpertMeta` prefix, plain row-major `[up, gate]` FP4 + CUTLASS 128x4 swizzled block scales on GPU.
    Nvfp4B12xBlock16 = 3,
    /// Block-32 E2M1 + lossless `2-bit + tag=0xFF sidecar` `UE8M0` scale (`0-ULP`, `0x00/0xFF` & `span>3` -> `tag=0xFF`),
    /// 0-byte expert metadata prefix; wire-compatible with `Mxfp4Block32` (`b12x` W4A8) on GPU.
    Mxfp4Scale2b = 4,
}

pub const MXFP4_S2B_CHUNK_BLOCKS: usize = 80;
pub const MAX_MXFP4_SCALE_BLOCKS: usize = 512; // supports up to hidden/inter <= 16384

impl ExpertFormat {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_code(v: u8) -> Self {
        match v {
            1 => Self::Nvfp4Block16,
            2 => Self::Mxfp8Block32,
            3 => Self::Nvfp4B12xBlock16,
            4 => Self::Mxfp4Scale2b,
            _ => Self::Mxfp4Block32,
        }
    }

    /// GPU wire / staging slab format (maps host-compressed `Mxfp4Scale2b` to `Mxfp4Block32` `b12x` layout).
    #[inline]
    pub const fn gpu_wire_format(self) -> Self {
        match self {
            Self::Mxfp4Scale2b => Self::Mxfp4Block32,
            other => other,
        }
    }

    #[inline]
    pub const fn is_nvfp4(self) -> bool {
        matches!(self, Self::Nvfp4Block16 | Self::Nvfp4B12xBlock16)
    }

    #[inline]
    pub const fn is_mxfp4(self) -> bool {
        matches!(self, Self::Mxfp4Block32 | Self::Mxfp4Scale2b)
    }

    #[inline]
    pub const fn meta_bytes(self) -> usize {
        match self {
            Self::Nvfp4Block16 | Self::Nvfp4B12xBlock16 => std::mem::size_of::<Nvfp4ExpertMeta>(),
            Self::Mxfp4Block32 | Self::Mxfp8Block32 | Self::Mxfp4Scale2b => 0,
        }
    }

    /// Encoded byte length of one `n_blocks` UE8M0 scale vector in `Mxfp4Scale2b`:
    /// Split into chunks of `<= 80` blocks; each chunk is `1B tag + max(ceil(m/4), 4)B payload`.
    #[inline]
    pub const fn mxfp4_s2b_scale_vec_bytes(n_blocks: usize) -> usize {
        let mut rem = n_blocks;
        let mut total = 0usize;
        while rem > 0 {
            let m = if rem > MXFP4_S2B_CHUNK_BLOCKS { MXFP4_S2B_CHUNK_BLOCKS } else { rem };
            let p = (m + 3) / 4;
            let payload = if p < 4 { 4 } else { p };
            total += 1 + payload;
            rem -= m;
        }
        total
    }

    #[inline]
    pub const fn mxfp4_s2b_gu_scale_header_bytes(hidden: usize) -> usize {
        let vec_b = Self::mxfp4_s2b_scale_vec_bytes(hidden / 32);
        (2 * vec_b + 7) & !7
    }

    #[inline]
    pub const fn mxfp4_s2b_dn_scale_header_bytes(inter: usize) -> usize {
        let vec_b = Self::mxfp4_s2b_scale_vec_bytes(inter / 32);
        (vec_b + 7) & !7
    }

    #[inline]
    pub const fn gate_up_row_bytes(self, hidden: usize) -> usize {
        match self {
            // [sg: H/32] + [su: H/32] + [interleaved (16B gate, 16B up) * (H/32)]
            Self::Mxfp4Block32 => (hidden / 32) * 2 + hidden,
            // [8B-aligned (sg_s2b + su_s2b)] + [interleaved (16B gate, 16B up) * (H/32)]
            Self::Mxfp4Scale2b => Self::mxfp4_s2b_gu_scale_header_bytes(hidden) + hidden,
            // [sg: H/16] + [su: H/16] + [interleaved (16B gate, 16B up) * (H/32)]
            Self::Nvfp4Block16 | Self::Nvfp4B12xBlock16 => (hidden / 16) * 2 + hidden,
            // [sg: H/32] + [su: H/32] + [interleaved (32B gate, 32B up) * (H/32)]
            Self::Mxfp8Block32 => (hidden / 32) * 2 + (hidden * 2),
        }
    }

    #[inline]
    pub const fn down_row_bytes(self, inter: usize) -> usize {
        match self {
            // [sd: I/32] + [down: I/2]
            Self::Mxfp4Block32 => (inter / 32) + (inter / 2),
            // [8B-aligned sd_s2b] + [down: I/2]
            Self::Mxfp4Scale2b => Self::mxfp4_s2b_dn_scale_header_bytes(inter) + (inter / 2),
            // [sd: I/16] + [down: I/2]
            Self::Nvfp4Block16 | Self::Nvfp4B12xBlock16 => (inter / 16) + (inter / 2),
            // [sd: I/32] + [down: I]
            Self::Mxfp8Block32 => (inter / 32) + inter,
        }
    }
}

/// Encode `raw_scales` (`n_blocks` UE8M0 bytes) into `Mxfp4Scale2b` fixed-size header `dst_hdr`.
/// Guardrail 3: ANY chunk containing `0x00` or `0xFF` OR having `max_s - min_s > 3` uniformly sets
/// `tag = 0xFF` and stores raw uncompressed bytes via `append_escape`, writing the `u32` sidecar offset
/// into `chunk_dst[1..5]`. Inline chunks (`tag in 0x01..=0xFE`) are 100% 0-ULP lossless.
#[inline]
pub fn encode_ue8m0_s2b_vec<F: FnMut(&[u8]) -> u32>(
    raw_scales: &[u8],
    dst_hdr: &mut [u8],
    mut append_escape: F,
) {
    let n_blocks = raw_scales.len();
    let mut c_off = 0usize;
    let mut d_off = 0usize;
    while c_off < n_blocks {
        let m = (n_blocks - c_off).min(MXFP4_S2B_CHUNK_BLOCKS);
        let payload_len = ((m + 3) / 4).max(4);
        let c_len = 1 + payload_len;
        let chunk_raw = &raw_scales[c_off..c_off + m];
        let chunk_dst = &mut dst_hdr[d_off..d_off + c_len];
        chunk_dst.fill(0);

        let mut min_s = 0xFFu8;
        let mut max_s = 0x00u8;
        for &s in chunk_raw {
            if s < min_s {
                min_s = s;
            }
            if s > max_s {
                max_s = s;
            }
        }

        if min_s >= 0x01 && max_s <= 0xFE && (max_s - min_s) <= 3 {
            chunk_dst[0] = min_s;
            for (idx, &s) in chunk_raw.iter().enumerate() {
                let delta = (s - min_s) & 0x03;
                chunk_dst[1 + (idx >> 2)] |= delta << ((idx & 3) * 2);
            }
        } else {
            let esc_off = append_escape(chunk_raw);
            chunk_dst[0] = 0xFF;
            chunk_dst[1..5].copy_from_slice(&esc_off.to_le_bytes());
        }

        c_off += m;
        d_off += c_len;
    }
}

/// Fast AVX-512 VBMI `Mxfp4Scale2b` decoder (`vpmovzxwq + vpmultishiftqb + vpandd + vpaddb`, 64 scales in 4 ops!).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub unsafe fn decode_ue8m0_s2b_vec_avx512(
    src_hdr: *const u8,
    n_blocks: usize,
    shard: &NodeWeightShard,
    dst_scales: *mut u8,
) {
    unsafe {
        let shift_2b = _mm512_set1_epi64(0x0e0c_0a08_0604_0200_i64);
        let mask_03 = _mm512_set1_epi8(0x03);
        let shift_2b_xmm = _mm_set1_epi64x(0x0e0c_0a08_0604_0200_i64);
        let mask_03_xmm = _mm_set1_epi8(0x03);

        let mut c_off = 0usize;
        let mut s_off = 0usize;
        while c_off < n_blocks {
            let m = (n_blocks - c_off).min(MXFP4_S2B_CHUNK_BLOCKS);
            let payload_len = ((m + 3) / 4).max(4);
            let c_ptr = src_hdr.add(s_off);
            let tag = *c_ptr;
            let out_p = dst_scales.add(c_off);

            if tag != 0xFF {
                let mut done = 0usize;
                if m >= 64 {
                    let v = _mm512_cvtepu16_epi64(_mm_loadu_si128(c_ptr.add(1) as *const __m128i));
                    let sh = _mm512_multishift_epi64_epi8(shift_2b, v);
                    let deltas = _mm512_and_si512(sh, mask_03);
                    let vals = _mm512_add_epi8(deltas, _mm512_set1_epi8(tag as i8));
                    _mm512_storeu_si512(out_p as *mut __m512i, vals);
                    done = 64;
                }
                if m - done == 16 {
                    let packed4 = ptr::read_unaligned(c_ptr.add(1 + (done >> 2)) as *const u32);
                    let qv = _mm_set_epi64x((packed4 >> 16) as i64, (packed4 & 0xFFFF) as i64);
                    let sh = _mm_multishift_epi64_epi8(shift_2b_xmm, qv);
                    let deltas = _mm_and_si128(sh, mask_03_xmm);
                    let vals = _mm_add_epi8(deltas, _mm_set1_epi8(tag as i8));
                    _mm_storeu_si128(out_p.add(done) as *mut __m128i, vals);
                    done += 16;
                } else if m - done == 8 {
                    let packed2 = ptr::read_unaligned(c_ptr.add(1 + (done >> 2)) as *const u16);
                    let qv = _mm_cvtsi64_si128(packed2 as i64);
                    let sh = _mm_multishift_epi64_epi8(shift_2b_xmm, qv);
                    let deltas = _mm_and_si128(sh, mask_03_xmm);
                    let vals = _mm_add_epi8(deltas, _mm_set1_epi8(tag as i8));
                    _mm_storel_epi64(out_p.add(done) as *mut __m128i, vals);
                    done += 8;
                }
                while done < m {
                    let byte = *c_ptr.add(1 + (done >> 2));
                    let delta = (byte >> ((done & 3) * 2)) & 0x03;
                    *out_p.add(done) = tag.wrapping_add(delta);
                    done += 1;
                }
            } else {
                let esc_off = u32::from_le_bytes([
                    *c_ptr.add(1),
                    *c_ptr.add(2),
                    *c_ptr.add(3),
                    *c_ptr.add(4),
                ]);
                let esc_ptr = shard.resolve_escape_ptr(esc_off, m);
                ptr::copy_nonoverlapping(esc_ptr, out_p, m);
            }

            c_off += m;
            s_off += 1 + payload_len;
        }
    }
}

/// 64-byte cache-line-aligned per-expert outer scale metadata stored at offset 0 of each
/// `ExpertFormat::Nvfp4Block16` / `Nvfp4B12xBlock16` expert shard (preserves exact outer scales for lossless GPU<->RAM swap).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Nvfp4ExpertMeta {
    pub w13_amax: f32,
    pub w13_denom: f32,
    pub w2_amax: f32,
    pub w2_denom: f32,
    pub scale_gu: f32,
    pub scale_dn: f32,
    /// Optional independent `up_proj` outer scale (`weight_scale_2`) for `Nvfp4B12xBlock16`.
    /// When `0.0`, falls back to `scale_gu` for bit-exact compatibility with `Nvfp4Block16`.
    pub scale_up: f32,
    pub _pad: [u32; 9],
}

impl Nvfp4ExpertMeta {
    #[inline(always)]
    pub fn effective_scale_up(self) -> f32 {
        if self.scale_up != 0.0 { self.scale_up } else { self.scale_gu }
    }
}

const _: () = {
    assert!(std::mem::size_of::<Nvfp4ExpertMeta>() == 64);
};

/// Activation function kind (model-agnostic).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GatedAct {
    SwiGlu,
    /// Clamped SwiGLU: up clamped to [-limit, limit], gate clamped to (-inf, limit].
    ClampedSwiGlu { limit: f32 },
    /// Soft-capped SiLU-Tanh Gated Unit: `(gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))`.
    SiTU { gate_cap: f32, up_cap: f32 },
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

/// Grouped expert execution unit: up to `MAX_GROUP_M` tokens sharing one expert (single weight pass!).
const MAX_GROUP_M: usize = 12;

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct ExpertGroup {
    expert_id: u16,
    m: u8,
    is_l3_hot: u8,
    row_base: u16, // offset in intermediate buffer `mid[row_base..row_base+m]`
    tokens: [u16; MAX_GROUP_M],
    weights: [f32; MAX_GROUP_M],
}

const _: () = {
    assert!(std::mem::size_of::<ExpertGroup>() == 128);
};

/// Single-pass wide-M expert span for `forward_bf16_batch_prefill` (`len` up to `BATCH_SPAN_MAX_M`).
/// Eliminates redundant DDR5 weight reads & NVFP4/MXFP4 VBMI unpacks when an expert hits >12 tokens!
const BATCH_SPAN_MAX_M: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BatchExpertSpan {
    expert_id: u16,
    is_l3_hot: u8,
    _pad: u8,
    row_base: u16,
    len: u16,
    start: u32,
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

#[inline]
pub const fn e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let mag = b & 0x7F;
    if mag == 0x7F || mag == 0 {
        0.0f32
    } else if mag < 8 {
        sign * (mag as f32) * (1.0 / 512.0)
    } else {
        let e = (mag >> 3) as i32;
        let m = (mag & 7) as f32;
        sign * (1.0 + m * 0.125) * f32::from_bits(((e - 7 + 127) as u32) << 23)
    }
}

/// Precomputed BF16 lookup table for NVFP4 inner block-16 dequant: `NVFP4_LUT.tbl[e4m3_scale][e2m1_nibble]`.
/// Fits completely in 8 KiB of L1D cache!
const fn build_nvfp4_lut() -> Mxfp4Lut {
    const FP4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut tbl = [[0u16; 16]; 256];
    let mut s = 0usize;
    while s < 256 {
        let scale_f32 = e4m3fn_to_f32(s as u8);
        let mut q = 0usize;
        while q < 16 {
            tbl[s][q] = f32_to_bf16(scale_f32 * FP4[q]);
            q += 1;
        }
        s += 1;
    }
    Mxfp4Lut { tbl }
}

static NVFP4_LUT: Mxfp4Lut = build_nvfp4_lut();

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

/// 3-op AVX-512 VBMI MXFP4 unpacker (32 weights -> 1 ZMM BF16 in natural order 0..31):
/// Replaces `_mm_loadu_si128 + vpermq` (`qperm`) with memory-folded `vpmovzxwq zmm, [p]` +
/// `vpmultishiftqb` + `vpternlogd` + `vpermb` (frees 1 ZMM register and removes 1 cross-lane `vpermq` uop/block).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn unpack_mxfp4_32_vbmi(
    p: *const u8,
    scale: u8,
    shift_tbl: __m512i,
    sel_tbl: __m512i,
    mask1e: __m512i,
) -> __m512bh {
    unsafe {
        let v = _mm512_cvtepu16_epi64(_mm_loadu_si128(p as *const __m128i));
        let shifted = _mm512_multishift_epi64_epi8(shift_tbl, v);
        let idx = _mm512_ternarylogic_epi32(shifted, mask1e, sel_tbl, 0xEA); // (shifted & 0x1E) | (b & 1)
        let lut = _mm512_castsi256_si512(
            _mm256_load_si256(MXFP4_LUT.tbl[scale as usize].as_ptr() as *const __m256i),
        );
        std::mem::transmute::<__m512i, __m512bh>(_mm512_permutexvar_epi8(idx, lut))
    }
}

/// Pure-256-bit AVX-512VL+VBMI Block-16 NVFP4 unpacker (16 E2M1 weights `8 B` + 1 E4M3FN scale -> 16 BF16 in `__m256bh`):
/// Eliminates ALL 512-bit cross-lane shuffle bottlenecks on AMD Zen 4 (`vpermq zmm`, `vinserti64x4 zmm`, `vpermb zmm`)!
/// Uses `vpbroadcastq ymm` (0 shuffle uops) + in-lane 256-bit `vpermb ymm` (1-cycle throughput vs 3-4 cycles on 512-bit!).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn unpack_nvfp4_16_vbmi_ymm(
    p8: *const u8,
    scale: u8,
    shift_tbl: __m256i,
    sel_tbl: __m256i,
    mask1e: __m256i,
) -> __m256bh {
    unsafe {
        let v = _mm256_set1_epi64x(ptr::read_unaligned(p8 as *const i64));
        let shifted = _mm256_multishift_epi64_epi8(shift_tbl, v);
        let idx = _mm256_ternarylogic_epi32(shifted, mask1e, sel_tbl, 0xEA);
        let lut = _mm256_load_si256(NVFP4_LUT.tbl[scale as usize].as_ptr() as *const __m256i);
        std::mem::transmute::<__m256i, __m256bh>(_mm256_permutexvar_epi8(idx, lut))
    }
}

/// Combine two contiguous 16-element NVFP4 blocks into one 32-element `__m512bh` for L1D 4x6 ZMM GEMM.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn unpack_nvfp4_32_vbmi_zmm(
    p16: *const u8,
    s_lo: u8,
    s_hi: u8,
    shift_tbl: __m256i,
    sel_tbl: __m256i,
    mask1e: __m256i,
) -> __m512bh {
    unsafe {
        let lo = std::mem::transmute::<__m256bh, __m256i>(
            unpack_nvfp4_16_vbmi_ymm(p16, s_lo, shift_tbl, sel_tbl, mask1e),
        );
        let hi = std::mem::transmute::<__m256bh, __m256i>(
            unpack_nvfp4_16_vbmi_ymm(p16.add(8), s_hi, shift_tbl, sel_tbl, mask1e),
        );
        std::mem::transmute::<__m512i, __m512bh>(
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi),
        )
    }
}

/// 4-way SIMD horizontal reduction for 256-bit `__m256` accumulators -> `__m128`.
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn hsum4_ps_ymm(a0: __m256, a1: __m256, a2: __m256, a3: __m256) -> __m128 {
    let c0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
    let c1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps::<1>(a1));
    let c2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps::<1>(a2));
    let c3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps::<1>(a3));
    let t0 = _mm_unpacklo_ps(c0, c1);
    let t1 = _mm_unpackhi_ps(c0, c1);
    let t2 = _mm_unpacklo_ps(c2, c3);
    let t3 = _mm_unpackhi_ps(c2, c3);
    let s01 = _mm_add_ps(t0, t1);
    let s23 = _mm_add_ps(t2, t3);
    let lo = _mm_movelh_ps(s01, s23);
    let hi = _mm_movehl_ps(s23, s01);
    _mm_add_ps(lo, hi)
}

/// Scalar horizontal reduction for one 256-bit `__m256` accumulator -> `f32`.
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn hsum1_ps_ymm(a: __m256) -> f32 {
    let c = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let shuf = _mm_movehdup_ps(c);
    let sums = _mm_add_ps(c, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Ultra-fast 9-instruction AVX-512 VBMI block-32 MXFP8 (`E4M3FN + UE8M0`) -> `__m512bh` unpacker:
/// Collapses 5 cross-lane shuffle uops (`9` shuffle cycles/block on Zen 4) down to 2 (`vpmovsxbw` + `vpermt2b`),
/// using sign-extended `i8 -> i16` so high bytes (`0x00` or `0xFF`) naturally index `0` or `127` (`-> 0`) in `vpermt2b`!
#[repr(C, align(64))]
struct Aligned128Bytes([u8; 128]);

const fn build_mxfp8_vbmi_adj() -> Aligned128Bytes {
    const SUB_ADJ: [u8; 9] = [24, 23, 22, 21, 20, 17, 14, 7, 0];
    let mut t = [0u8; 128];
    let mut m = 1usize;
    while m < 127 {
        let idx = if m < 8 { 8 - m } else { 0 };
        t[m] = (m as u8).wrapping_add(SUB_ADJ[idx]);
        m += 1;
    }
    Aligned128Bytes(t)
}

#[repr(C, align(64))]
struct Mxfp8BiasLut([[i16; 32]; 256]);

const fn build_mxfp8_bias_lut() -> Mxfp8BiasLut {
    let mut tbl = [[0i16; 32]; 256];
    let mut s = 0usize;
    while s < 256 {
        let v = if s == 255 { -32768i16 } else { (((s as i32) - 10) << 7) as i16 };
        let mut k = 0usize;
        while k < 32 {
            tbl[s][k] = v;
            k += 1;
        }
        s += 1;
    }
    Mxfp8BiasLut(tbl)
}

static MXFP8_VBMI_ADJ: Aligned128Bytes = build_mxfp8_vbmi_adj();
static MXFP8_BIAS_LUT: Mxfp8BiasLut = build_mxfp8_bias_lut();

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn unpack_mxfp8_32_fast(
    p: *const u8,
    scale: u8,
    t_lo: __m512i,
    t_hi: __m512i,
    one512: __m512i,
    zero512: __m512i,
    sign_8000: __m512i,
) -> __m512bh {
    unsafe {
        let r16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(p as *const __m256i));
        let adj16 = _mm512_permutex2var_epi8(t_lo, r16, t_hi);
        let nz16 = _mm512_sub_epi16(zero512, _mm512_min_epu16(adj16, one512));
        let bias = _mm512_load_si512(MXFP8_BIAS_LUT.0[scale as usize].as_ptr() as *const __m512i);
        let clamped = _mm512_min_epi16(
            _mm512_max_epi16(_mm512_adds_epi16(_mm512_slli_epi16(adj16, 4), bias), zero512),
            _mm512_set1_epi16(0x7F80),
        );
        let exp_mant = _mm512_and_si512(clamped, nz16);
        let out = _mm512_ternarylogic_epi32(exp_mant, r16, _mm512_and_si512(nz16, sign_8000), 0xF8);
        std::mem::transmute::<__m512i, __m512bh>(out)
    }
}

/// Register-only 9-instruction AVX-512 block-32 MXFP8 (`E4M3FN + UE8M0`) -> `__m512bh` BF16 unpacker.
#[allow(dead_code)]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn unpack_mxfp8_32_reg(p: *const u8, scale: u8) -> __m512bh {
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
            return std::mem::transmute::<__m512i, __m512bh>(signed);
        }
        let mut tmp = [0u16; 32];
        unpack_mxfp8_32_to_bf16(p, scale, tmp.as_mut_ptr());
        std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(tmp.as_ptr() as *const __m512i))
    }
}

/// Guided dynamic row-range claimer: starts with long contiguous chunks (`remaining / (2 * lanes)`)
/// to saturate DDR5 row buffers & Zen 4 L2 stream prefetchers, shrinking to `grain` at the tail.
#[inline(always)]
fn claim_guided_capped(counter: &AtomicI32, total: usize, grain: usize, max_chunk: usize, unit: usize, lanes: usize) -> Option<(usize, usize)> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if (cur as usize) >= total {
            return None;
        }
        let rem = total - (cur as usize);
        let raw = (rem / (2 * lanes).max(1)) / unit * unit;
        let size = raw.max(grain).min(max_chunk).min(rem);
        let next = (cur as usize + size) as i32;
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((cur as usize, cur as usize + size)),
            Err(actual) => cur = actual,
        }
    }
}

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

/// NUMA topology detected from `/sys/devices/system/node` filtered by process affinity.
#[derive(Clone, Debug)]
pub struct NumaTopology {
    pub num_nodes: usize,
    pub node_cpus: Vec<Vec<usize>>, // physical cores first, then SMT siblings
    pub phys_node_ids: Vec<usize>,  // physical Linux NUMA node ID for each entry in `node_cpus`
}

fn read_allowed_cpu_set() -> Option<std::collections::HashSet<usize>> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            let list = parse_cpu_list(rest.trim());
            if !list.is_empty() {
                return Some(list.into_iter().collect());
            }
        }
    }
    None
}

fn read_env_numa_filter() -> Option<std::collections::HashSet<usize>> {
    let v = std::env::var("XFLARE_NUMA_NODE").ok()?;
    let list = parse_cpu_list(&v);
    if list.is_empty() { None } else { Some(list.into_iter().collect()) }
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

fn order_node_cpus_phys_ccd_strided(cpus: &[usize]) -> Vec<usize> {
    use std::collections::BTreeMap;
    let mut phys_by_l3: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut smt_by_l3: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &c in cpus {
        let sib_path = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        let is_phys = std::fs::read_to_string(&sib_path)
            .ok()
            .and_then(|t| parse_cpu_list(&t).first().copied())
            .map(|first| first == c)
            .unwrap_or(true);
        let l3_path = format!("/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list");
        let l3_key = std::fs::read_to_string(&l3_path)
            .ok()
            .and_then(|t| parse_cpu_list(&t).first().copied())
            .unwrap_or(0);
        if is_phys {
            phys_by_l3.entry(l3_key).or_default().push(c);
        } else {
            smt_by_l3.entry(l3_key).or_default().push(c);
        }
    }
    let mut out = Vec::with_capacity(cpus.len());
    for groups in [phys_by_l3, smt_by_l3] {
        let vecs: Vec<Vec<usize>> = groups.into_values().collect();
        let max_len = vecs.iter().map(|v| v.len()).max().unwrap_or(0);
        for k in 0..max_len {
            for v in &vecs {
                if k < v.len() {
                    out.push(v[k]);
                }
            }
        }
    }
    if out.len() == cpus.len() { out } else { cpus.to_vec() }
}

impl NumaTopology {
    pub fn detect() -> Self {
        let allowed = read_allowed_cpu_set();
        let env_nodes = read_env_numa_filter();
        let mut all_nodes: Vec<(usize, Vec<usize>)> = Vec::new();
        for n in 0..MAX_NODES {
            let path = format!("/sys/devices/system/node/node{n}/cpulist");
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let raw_cpus = parse_cpu_list(&text);
            if raw_cpus.is_empty() {
                continue;
            }
            all_nodes.push((n, raw_cpus));
        }
        let mut node_cpus = Vec::new();
        let mut phys_node_ids = Vec::new();
        for (n, raw_cpus) in &all_nodes {
            if let Some(ref nf) = env_nodes {
                if !nf.contains(n) {
                    continue;
                }
            }
            let filtered: Vec<usize> = match allowed {
                Some(ref set) => raw_cpus.iter().copied().filter(|c| set.contains(c)).collect(),
                None => raw_cpus.clone(),
            };
            if !filtered.is_empty() {
                node_cpus.push(order_node_cpus_phys_ccd_strided(&filtered));
                phys_node_ids.push(*n);
            }
        }
        if node_cpus.is_empty() {
            for (n, raw_cpus) in all_nodes {
                node_cpus.push(order_node_cpus_phys_ccd_strided(&raw_cpus));
                phys_node_ids.push(n);
            }
        }
        assert!(!node_cpus.is_empty(), "No NUMA nodes detected");
        Self { num_nodes: node_cpus.len(), node_cpus, phys_node_ids }
    }

    /// Map a physical Linux NUMA node ID to its local index in `self.node_cpus`.
    pub fn index_for_phys_node(&self, phys_node: usize) -> usize {
        if let Some(idx) = self.phys_node_ids.iter().position(|&p| p == phys_node) {
            return idx;
        }
        phys_node.min(self.node_cpus.len().saturating_sub(1))
    }
}

/// Select spare SMT CPUs for Helios Engram delivery threads, strictly excluding CPU 0 (OS IRQs),
/// active `xflare-cpu` worker lanes (`0..lanes_per_node` per NUMA node, which includes the main
/// mailbox dispatcher on Node 0), `xflare-stage-ring-r0`, and `xflare-sam` (`sam_pin`).
/// Pure planner for P2-1 / T4-1 `pregate` candidates:
/// - Deduplicates up to 8 valid expert IDs (`< num_experts`) preserving top-confidence order;
/// - Builds `pin_mask` covering ALL valid raw candidates (merged with caller's `swap_pin_mask`)
///   so background `O_DIRECT` cold-tail eviction NEVER evicts any RAM expert needed by this layer;
/// - Selects AT MOST 1 highest-confidence non-RAM-resident expert within `raw_eids[..raw_cnt.min(adaptive_k)]`
///   when `allow_cold_lookahead` is true (Guardrail 4-1A & 4-1C: 1 expert ~250-280us fits inside the
///   272.5us Attention window; >=2 experts ~550us would stall 112-core Pass-1!);
/// - Filters up to `adaptive_k` strictly RAM-resident experts from `raw_eids[..raw_cnt]` for L3 prestash.
#[inline]
pub(crate) fn plan_pregate_targets<F>(
    raw_in: &[u16],
    num_experts: usize,
    adaptive_k: usize,
    allow_cold_lookahead: bool,
    mut is_ram_resident: F,
    pin_mask: &mut [u64; cold_tier::EXPERT_PIN_MASK_WORDS],
) -> (Option<u16>, [u16; 8], usize)
where
    F: FnMut(usize) -> bool,
{
    let mut raw_eids = [0u16; 8];
    let mut raw_cnt = 0usize;
    for &eid in raw_in.iter().take(8) {
        if (eid as usize) < num_experts && !raw_eids[..raw_cnt].contains(&eid) {
            raw_eids[raw_cnt] = eid;
            raw_cnt += 1;
        }
    }
    for &eid in &raw_eids[..raw_cnt] {
        cold_tier::pin_active_expert(pin_mask, eid as usize);
    }
    let k_cap = adaptive_k.min(8);
    let mut cold_cand: Option<u16> = None;
    let mut ram_eids = [0u16; 8];
    let mut ram_cnt = 0usize;
    for (idx, &eid) in raw_eids[..raw_cnt].iter().enumerate() {
        if is_ram_resident(eid as usize) {
            if ram_cnt < k_cap {
                ram_eids[ram_cnt] = eid;
                ram_cnt += 1;
            }
        } else if allow_cold_lookahead && cold_cand.is_none() && idx < k_cap {
            cold_cand = Some(eid);
        }
    }
    (cold_cand, ram_eids, ram_cnt)
}

pub fn pick_engram_spare_cpus(
    topo: &NumaTopology,
    lanes_per_node: usize,
    want: usize,
) -> Vec<usize> {
    use std::collections::HashSet;
    if want == 0 || topo.node_cpus.is_empty() {
        return Vec::new();
    }
    let mut excluded: HashSet<usize> = HashSet::new();
    excluded.insert(0);
    for cpus in &topo.node_cpus {
        let used = lanes_per_node.min(cpus.len());
        for &c in &cpus[..used] {
            excluded.insert(c);
        }
    }
    // Mirror `serve_mailbox_loop_with_config`'s rank-0 `r0_ded` and `sam_pin` selection so
    // Engram readers never collide with Stage-Ring or Host SAM threads on any host topology.
    let mut all_spare = Vec::new();
    for cpus in &topo.node_cpus {
        if cpus.len() > lanes_per_node {
            all_spare.extend_from_slice(&cpus[lanes_per_node..]);
        }
    }
    let n0_cpus = &topo.node_cpus[0];
    let r0_spare: Vec<usize> = if n0_cpus.len() > lanes_per_node + 8 {
        n0_cpus[lanes_per_node..].to_vec()
    } else if all_spare.len() >= 4 {
        all_spare.clone()
    } else {
        n0_cpus.iter().copied().skip(1).collect()
    };
    if let Some(&r0_ded) = r0_spare.last() {
        excluded.insert(r0_ded);
        let mut r0_pool_last: Option<usize> = None;
        let mut pool_cnt = 0usize;
        for &c in &r0_spare {
            if c != r0_ded && pool_cnt < 32 {
                r0_pool_last = Some(c);
                pool_cnt += 1;
            }
        }
        if let Some(sam_pin) = r0_pool_last {
            excluded.insert(sam_pin);
        }
    }

    let mut out = Vec::with_capacity(want);
    for &c in &all_spare {
        if !excluded.contains(&c) && !out.contains(&c) {
            out.push(c);
            if out.len() >= want {
                break;
            }
        }
    }
    out
}

/// Construct an `mbind` / `set_mempolicy` physical NUMA bitmask from `phys_node_ids`.
/// When `exclude_first_when_gt2` is `true` and `phys_node_ids.len() > 2`, excludes `phys_node_ids[0]`
/// so the primary GPU/mailbox NUMA node keeps headroom (`[4, 5, 6, 7] -> 0xE0`, `[0..=7] -> 0xFE`,
/// `[0, 1] -> 0x03`, `[4, 5] -> 0x30`, `[4] -> 0x10`). When `false`, includes all `phys_node_ids`
/// (`[4, 5, 6, 7] -> 0xF0`).
#[inline]
pub fn build_phys_numa_mask(phys_node_ids: &[usize], exclude_first_when_gt2: bool) -> u64 {
    let mut all = 0u64;
    for &p in phys_node_ids {
        if p < 63 {
            all |= 1u64 << p;
        }
    }
    if all == 0 {
        return 0x01;
    }
    if exclude_first_when_gt2 && phys_node_ids.len() > 2 {
        let first = phys_node_ids[0].min(62);
        let excl = all & !(1u64 << first);
        if excl != 0 { excl } else { all }
    } else {
        all
    }
}

/// Compute `(spill_mask, same_socket_sibling_mask, sibling_phys_node, remote_socket_mask)`
/// for `NumaBuffer::alloc_inner` when reserving headroom on the primary physical NUMA node.
#[inline]
pub fn compute_primary_numa_spill_masks(
    node: usize,
    phys_node_ids: &[usize],
) -> Option<(u64, u64, Option<usize>, u64)> {
    if phys_node_ids.len() < 2 {
        return None;
    }
    let first_phys = phys_node_ids[0];
    if node != first_phys || node >= 63 {
        return None;
    }
    let all_mask = build_phys_numa_mask(phys_node_ids, false);
    let spill_mask = all_mask & !(1u64 << node);
    if spill_mask == 0 {
        return None;
    }
    if phys_node_ids.len() >= 8 {
        let mut s_local = 0u64;
        for &p in &phys_node_ids[1..4] {
            if p < 63 {
                s_local |= 1u64 << p;
            }
        }
        let mut s_remote = 0u64;
        for &p in &phys_node_ids[4..] {
            if p < 63 {
                s_remote |= 1u64 << p;
            }
        }
        let rem = if s_remote != 0 { s_remote } else { spill_mask };
        Some((spill_mask, s_local, Some(phys_node_ids[1]), rem))
    } else {
        Some((spill_mask, 0, None, spill_mask))
    }
}

fn read_cpu_phys_core_id(cpu: usize) -> u32 {
    let p = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
    if let Ok(s) = std::fs::read_to_string(&p) {
        if let Some(&first) = parse_cpu_list(&s).iter().min() {
            return first as u32;
        }
    }
    cpu as u32
}

/// Compute topology-adaptive per-lane static partition prefix weights (`w_cum[0..=lanes]`):
/// - Solo physical core (1 active lane among `0..lanes` on that physical core): weight `19`
/// - SMT-paired sibling core (2 active lanes sharing the same physical core): weight `10` each
///   (`10 + 10 = 20 ≈ 1.053×` solo, eliminating the old `12:10 = +20%` SMT overload tail!)
/// - 3+ way SMT (if any): weight `7` each
/// Naturally degenerates to exact uniform `1 : 1` when all active lanes are solo (e.g. `lanes=8`
/// or pure-physical 9K65) or all active lanes are paired SMT (e.g. `lanes=16` on 8-core CCD).
#[inline]
pub fn compute_topology_lane_weights(
    core_ids: &[u32],
    lanes: usize,
    w_cum: &mut [usize],
) -> usize {
    let n = lanes.min(core_ids.len()).min(w_cum.len().saturating_sub(1));
    w_cum[0] = 0;
    for l in 0..n {
        let cid = core_ids[l];
        let mut sharing = 0usize;
        for k in 0..n {
            if core_ids[k] == cid {
                sharing += 1;
            }
        }
        let lw = match sharing {
            0 | 1 => 19usize,
            2 => 10usize,
            _ => 7usize,
        };
        w_cum[l + 1] = w_cum[l] + lw;
    }
    w_cum[n].max(1)
}

/// Allocate a 4 KiB-page `MPOL_INTERLEAVE` zeroed buffer striped across all active physical NUMA
/// nodes (`phys_node_ids`), preventing cross-socket xGMI hotspot contention on Node 0 without
/// allocating hugetlb pages (`HugePages_Total` remains `0`).
unsafe fn alloc_interleaved_4k_zeroed(byte_len: usize, phys_node_ids: &[usize]) -> (*mut u8, usize) {
    let map_len = ((byte_len.max(4096) + 4095) & !4095) as usize;
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED || raw.is_null() {
        panic!("alloc_interleaved_4k_zeroed: mmap({map_len}) failed");
    }
    unsafe {
        // Force 4 KiB base pages so small shared activation buffers (2.5-10 MiB) interleave
        // evenly across all active NUMA nodes instead of collapsing onto 1-2 THP 2 MiB pages.
        let _ = libc::madvise(raw, map_len, libc::MADV_NOHUGEPAGE);
        if phys_node_ids.len() > 1 {
            let mask = build_phys_numa_mask(phys_node_ids, false);
            let _ = libc::syscall(
                libc::SYS_mbind,
                raw,
                map_len,
                3i32, // MPOL_INTERLEAVE
                &mask as *const u64,
                64usize,
                0u32,
            );
        }
        let p = raw as *mut u8;
        let mut off = 0usize;
        while off < map_len {
            p.add(off).write_volatile(0u8);
            off += 4096;
        }
        (p, map_len)
    }
}

fn detect_phys_cores_on_node(cpus: &[usize]) -> usize {
    let mut leaders = Vec::with_capacity(cpus.len());
    for &c in cpus {
        let first = read_cpu_phys_core_id(c) as usize;
        if !leaders.contains(&first) {
            leaders.push(first);
        }
    }
    leaders.len().max(1)
}

pub(crate) fn pin_current_thread(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

pub(crate) fn set_thread_affinity_cpus(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            if c < 1024 {
                libc::CPU_SET(c, &mut set);
            }
        }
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

fn read_numa_node_memtotal_bytes(node: usize) -> Option<usize> {
    let text = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/meminfo")).ok()?;
    for line in text.lines() {
        if line.contains("MemTotal:") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            for i in 0..parts.len() {
                if parts[i] == "MemTotal:" && i + 1 < parts.len() {
                    if let Ok(kb) = parts[i + 1].parse::<usize>() {
                        return Some(kb.saturating_mul(1024));
                    }
                }
            }
        }
    }
    None
}

/// Bind `[base, base + total_len)` evenly across every NUMA node set in `mask` using
/// strict per-node `MPOL_BIND` chunks (2 MiB aligned when possible).
///
/// Linux 6.x `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` on an `MPOL_INTERLEAVE` VMA can fall
/// back to the calling thread's local NUMA node and dump multi-GiB spills onto Node 0 or a
/// single remote node, causing localized swap thrashing even when other nodes have 20+ GiB
/// free. Splitting into contiguous `MPOL_BIND` chunks guarantees exact per-node placement.
/// Parse per-NUMA-node available bytes (`MemFree + 90% clean non-shmem file page cache`)
/// from `/sys/devices/system/node/node{N}/meminfo` text.
///
/// Counting clean reclaimable `Active(file) + Inactive(file)` (strictly excluding `Shmem`,
/// `Dirty`, and `Writeback`) prevents warm Linux page cache after disk I/O or model switches
/// from artificially collapsing `plan_stage_slabs` (e.g. 150 -> 68 slabs) while guaranteeing
/// `0 B` swap on `MPOL_BIND` page faults (Linux reclaims clean file cache before swapping).
pub(crate) fn parse_numa_node_avail_bytes(text: &str) -> Option<usize> {
    let mut mem_free: Option<usize> = None;
    let mut active_file = 0usize;
    let mut inactive_file = 0usize;
    let mut dirty = 0usize;
    let mut writeback = 0usize;
    let mut shmem = 0usize;
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        for i in 0..parts.len().saturating_sub(1) {
            let val_kb = || parts[i + 1].parse::<usize>().ok().map(|kb| kb.saturating_mul(1024));
            match parts[i] {
                "MemFree:" => {
                    if let Some(b) = val_kb() {
                        mem_free = Some(b);
                    }
                }
                "Active(file):" => {
                    if let Some(b) = val_kb() {
                        active_file = b;
                    }
                }
                "Inactive(file):" => {
                    if let Some(b) = val_kb() {
                        inactive_file = b;
                    }
                }
                "Dirty:" => {
                    if let Some(b) = val_kb() {
                        dirty = b;
                    }
                }
                "Writeback:" => {
                    if let Some(b) = val_kb() {
                        writeback = b;
                    }
                }
                "Shmem:" => {
                    if let Some(b) = val_kb() {
                        shmem = b;
                    }
                }
                _ => {}
            }
        }
    }
    let free = mem_free?;
    let clean_file = active_file
        .saturating_add(inactive_file)
        .saturating_sub(shmem)
        .saturating_sub(dirty)
        .saturating_sub(writeback);
    Some(free.saturating_add((clean_file / 10).saturating_mul(9)))
}

pub(crate) fn read_numa_node_memfree_bytes(node: usize) -> Option<usize> {
    let text = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/meminfo")).ok()?;
    parse_numa_node_avail_bytes(&text)
}

/// Pure helper computing proportional 2 MiB-aligned per-node byte chunks from live `MemFree`
/// minus `per_node_reserve`, ensuring congested nodes (e.g. Node 0 holding Host-RAM KV) receive
/// zero or minimal allocation and NEVER trigger localized swap thrashing.
pub(crate) fn compute_proportional_node_chunks(
    total_len: usize,
    nodes_and_free: &[(usize, usize)],
    per_node_reserve: usize,
) -> Vec<(usize, usize)> {
    if total_len == 0 || nodes_and_free.is_empty() {
        return Vec::new();
    }
    const TWO_MB: usize = 2 << 20;
    const PAGE: usize = 4096;
    let align = if total_len >= nodes_and_free.len() * TWO_MB && (total_len & (TWO_MB - 1)) == 0 {
        TWO_MB
    } else {
        PAGE
    };
    let total_units = total_len / align;
    let weights: Vec<(usize, usize)> = nodes_and_free
        .iter()
        .map(|&(n, free_b)| (n, free_b.saturating_sub(per_node_reserve)))
        .filter(|&(_, w)| w > 0)
        .collect();
    let sum_w: u128 = weights.iter().map(|&(_, w)| w as u128).sum();
    if sum_w == 0 {
        return Vec::new();
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(weights.len());
    let mut assigned_units = 0usize;
    for (idx, &(n, w)) in weights.iter().enumerate() {
        let units = if idx + 1 == weights.len() {
            total_units.saturating_sub(assigned_units)
        } else {
            (((total_units as u128) * (w as u128)) / sum_w) as usize
        };
        assigned_units += units;
        let bytes = units.saturating_mul(align);
        if bytes > 0 {
            out.push((n, bytes));
        }
    }
    // Absorb any sub-align tail into the node with the largest headroom
    let sum_b: usize = out.iter().map(|&(_, b)| b).sum();
    if sum_b < total_len {
        if let Some(last) = out.last_mut() {
            last.1 += total_len - sum_b;
        }
    }
    out
}

/// Bind `[base, base + total_len)` across NUMA nodes in `mask` proportionally to each node's
/// `(MemFree - per_node_reserve)` using strict `MPOL_BIND` chunks, preventing Node-0 Host-KV
/// swap spillover when allocating large (`30..90 GiB`) pinned Stage-DMA slab caches.
/// Assign each slab `0..num_slabs` to a NUMA node in round-robin order while strictly respecting
/// each node's `(MemFree - per_node_reserve)` byte quota, so consecutive slabs (including the
/// Rolling Zone `[pin_slabs .. num_slabs)`) ALWAYS live on distinct DDR5 memory controllers
/// instead of bunching on a single node (eliminating PCIe-DMA vs repack memory-controller contention!).
#[cfg(test)]
pub(crate) fn plan_slab_interleaved_nodes(
    num_slabs: usize,
    slab_stride: usize,
    nodes_and_free: &[(usize, usize)],
    per_node_reserve: usize,
) -> Vec<usize> {
    plan_slab_interleaved_nodes_zoned(num_slabs, 0, slab_stride, nodes_and_free, per_node_reserve, None)
}

/// Zoned per-slab NUMA placement: allocates the Rolling Zone `[pin_slabs .. num_slabs)` FIRST
/// in round-robin order across the GPU's local-socket NUMA nodes (`preferred_numa / 4`) within
/// each node's `(MemFree - per_node_reserve)` safe quota (so 100% of dynamic `T=4096` repacks and
/// trailing unpinned layers hit local IMCs at 57.5 GB/s with zero xGMI hops!), then allocates the
/// Pin Zone `[0 .. pin_slabs)` round-robin across all nodes within remaining safe quotas.
pub(crate) fn plan_slab_interleaved_nodes_zoned(
    num_slabs: usize,
    pin_slabs: usize,
    slab_stride: usize,
    nodes_and_free: &[(usize, usize)],
    per_node_reserve: usize,
    preferred_numa: Option<usize>,
) -> Vec<usize> {
    if num_slabs == 0 || slab_stride == 0 || nodes_and_free.is_empty() {
        return Vec::new();
    }
    let mut rem: Vec<(usize, usize)> = nodes_and_free
        .iter()
        .map(|&(n, free_b)| (n, free_b.saturating_sub(per_node_reserve) / slab_stride))
        .filter(|&(_, q)| q > 0)
        .collect();
    if rem.is_empty() {
        return Vec::new();
    }
    let pin = pin_slabs.min(num_slabs);
    let mut plan: Vec<usize> = vec![usize::MAX; num_slabs];

    // Phase 1: Rolling Zone `[pin .. num_slabs)` — prioritize GPU's local socket IMCs first!
    if pin < num_slabs {
        let local_sock = preferred_numa.map(|p| p / 4);
        let mut s = pin;
        if let Some(sock) = local_sock {
            // On Socket 0 (sock == 0), prefer non-Node-0 local IMCs (Nodes 1..3) first so Rolling Zone
            // never contends with Helios Host-KV on Node 0; fall back to all local-socket nodes if needed.
            let mut local_idxs: Vec<usize> = rem
                .iter()
                .enumerate()
                .filter(|&(_, &(n, _))| n / 4 == sock && !(sock == 0 && n == 0))
                .map(|(i, _)| i)
                .collect();
            if local_idxs.is_empty() {
                local_idxs = rem
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(n, _))| n / 4 == sock)
                    .map(|(i, _)| i)
                    .collect();
            }
            if !local_idxs.is_empty() {
                while s < num_slabs {
                    let mut progressed = false;
                    for &idx in &local_idxs {
                        if rem[idx].1 > 0 {
                            plan[s] = rem[idx].0;
                            rem[idx].1 -= 1;
                            s += 1;
                            progressed = true;
                            if s >= num_slabs {
                                break;
                            }
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
            }
        }
        // Spill any remaining rolling slabs across all remaining nodes with safe quota
        while s < num_slabs {
            let mut progressed = false;
            for entry in rem.iter_mut() {
                if entry.1 > 0 {
                    plan[s] = entry.0;
                    entry.1 -= 1;
                    s += 1;
                    progressed = true;
                    if s >= num_slabs {
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }

    // Phase 2: Pin Zone `[0 .. pin)` — round-robin across all nodes with remaining safe quota
    if pin > 0 {
        let mut s = 0usize;
        while s < pin {
            let mut progressed = false;
            for entry in rem.iter_mut() {
                if entry.1 > 0 {
                    plan[s] = entry.0;
                    entry.1 -= 1;
                    s += 1;
                    progressed = true;
                    if s >= pin {
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }

    // Phase 3: Tail remainder fallback if integer rounding left 1..N unassigned slabs
    if plan.iter().any(|&n| n == usize::MAX) {
        let mut by_headroom: Vec<(usize, usize)> = nodes_and_free
            .iter()
            .map(|&(n, free_b)| (n, free_b.saturating_sub(per_node_reserve)))
            .filter(|&(_, h)| h > 0)
            .collect();
        by_headroom.sort_by(|a, b| b.1.cmp(&a.1));
        if by_headroom.is_empty() {
            return Vec::new();
        }
        let mut cursor = 0usize;
        for slot in plan.iter_mut() {
            if *slot == usize::MAX {
                *slot = by_headroom[cursor % by_headroom.len()].0;
                cursor += 1;
            }
        }
    }
    plan
}

/// Bind `[base, base + total_len)` slab-by-slab in zoned round-robin order across NUMA nodes in `mask`
/// within each node's `(MemFree - per_node_reserve)` quota: Rolling Zone `[pin_slabs .. num_slabs)`
/// is pinned preferentially to local-socket IMCs (`start_node_hint / 4`), while Pin Zone `[0..pin_slabs)`
/// interleaves across all remaining safe-quota nodes so congested nodes (e.g. Node 0 Host-KV) never swap!
pub(crate) unsafe fn mbind_slab_interleaved_per_node(
    base: *mut u8,
    total_len: usize,
    num_slabs: usize,
    pin_slabs: usize,
    slab_stride: usize,
    mask: u64,
    per_node_reserve: usize,
    start_node_hint: Option<usize>,
    flags: u32,
) -> libc::c_long {
    if total_len == 0 || mask == 0 {
        return 0;
    }
    let mut nodes_free: Vec<(usize, usize)> = Vec::with_capacity(8);
    for bit in 0..64usize {
        if (mask & (1u64 << bit)) != 0 {
            if let Some(fb) = read_numa_node_memfree_bytes(bit) {
                nodes_free.push((bit, fb));
            }
        }
    }
    if let Some(sn) = start_node_hint {
        if let Some(pos) = nodes_free.iter().position(|&(n, _)| n == sn) {
            nodes_free.rotate_left(pos);
        }
    }
    let plan = plan_slab_interleaved_nodes_zoned(
        num_slabs,
        pin_slabs,
        slab_stride,
        &nodes_free,
        per_node_reserve,
        start_node_hint,
    );
    if plan.len() == num_slabs && pin_slabs > 0 && pin_slabs < num_slabs {
        eprintln!(
            "[xflare-stage-dma] Zoned NUMA slab bind: pin=[0..{}) rolling=[{}..{}) nodes={:?} (stride={:.0} MiB, 2MiB-THP aligned={})",
            pin_slabs,
            pin_slabs,
            num_slabs,
            &plan[pin_slabs..num_slabs],
            slab_stride as f64 / (1024.0 * 1024.0),
            (base as usize % (2 * 1024 * 1024) == 0) && (slab_stride % (2 * 1024 * 1024) == 0),
        );
    }
    if plan.len() != num_slabs {
        return unsafe { mbind_proportional_per_node_chunks(base, total_len, mask, per_node_reserve, flags) };
    }
    for (s, &n) in plan.iter().enumerate() {
        let off = s.saturating_mul(slab_stride);
        if off >= total_len {
            break;
        }
        let len = if s + 1 == num_slabs {
            total_len.saturating_sub(off)
        } else {
            slab_stride.min(total_len.saturating_sub(off))
        };
        if len == 0 {
            continue;
        }
        let nmask: u64 = 1u64 << n;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                base.add(off) as *mut c_void,
                len,
                2i32, // MPOL_BIND
                &nmask as *const u64,
                64usize,
                flags,
            )
        };
        if rc != 0 {
            return rc;
        }
    }
    0
}

pub(crate) unsafe fn mbind_proportional_per_node_chunks(
    base: *mut u8,
    total_len: usize,
    mask: u64,
    per_node_reserve: usize,
    flags: u32,
) -> libc::c_long {
    if total_len == 0 || mask == 0 {
        return 0;
    }
    let mut nodes_free: Vec<(usize, usize)> = Vec::with_capacity(8);
    for bit in 0..64usize {
        if (mask & (1u64 << bit)) != 0 {
            if let Some(fb) = read_numa_node_memfree_bytes(bit) {
                nodes_free.push((bit, fb));
            }
        }
    }
    let chunks = compute_proportional_node_chunks(total_len, &nodes_free, per_node_reserve);
    if chunks.is_empty() {
        return unsafe { mbind_strict_per_node_chunks(base, total_len, mask, flags) };
    }
    let mut off = 0usize;
    for (n, chunk) in chunks {
        if chunk == 0 {
            continue;
        }
        let nmask: u64 = 1u64 << n;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                base.add(off) as *mut c_void,
                chunk,
                2i32, // MPOL_BIND
                &nmask as *const u64,
                64usize,
                flags,
            )
        };
        if rc != 0 {
            return rc;
        }
        off += chunk;
    }
    0
}

pub(crate) unsafe fn mbind_strict_per_node_chunks(
    base: *mut u8,
    total_len: usize,
    mask: u64,
    flags: u32,
) -> libc::c_long {
    if total_len == 0 || mask == 0 {
        return 0;
    }
    let mut nodes: Vec<usize> = Vec::with_capacity(8);
    for bit in 0..64usize {
        if (mask & (1u64 << bit)) != 0 {
            nodes.push(bit);
        }
    }
    if nodes.is_empty() {
        return 0;
    }
    const TWO_MB: usize = 2 << 20;
    const PAGE: usize = 4096;
    let align = if total_len >= nodes.len() * TWO_MB && (total_len & (TWO_MB - 1)) == 0 {
        TWO_MB
    } else {
        PAGE
    };
    let total_units = total_len / align;
    let base_units = total_units / nodes.len();
    let rem_units = total_units % nodes.len();
    let mut off = 0usize;
    for (idx, &n) in nodes.iter().enumerate() {
        let units = base_units + usize::from(idx < rem_units);
        let chunk = if idx + 1 == nodes.len() {
            total_len.saturating_sub(off)
        } else {
            units.saturating_mul(align)
        };
        if chunk == 0 {
            continue;
        }
        let nmask: u64 = 1u64 << n;
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                base.add(off) as *mut c_void,
                chunk,
                2i32, // MPOL_BIND
                &nmask as *const u64,
                64usize,
                flags,
            )
        };
        if rc != 0 {
            return rc;
        }
        off += chunk;
    }
    0
}

impl NumaBuffer {
    pub fn alloc_on_node(node: usize, len: usize, use_hugetlb: bool) -> std::io::Result<Self> {
        Self::alloc_inner(node, len, use_hugetlb, true, 1, 0)
    }

    /// Allocate a `MPOL_BIND` + `MADV_HUGEPAGE` mapping without faulting pages yet so caller
    /// threads on the target NUMA node can fault + `O_DIRECT` DMA-fill sub-slices in parallel.
    pub fn alloc_on_node_unfaulted(node: usize, len: usize) -> std::io::Result<Self> {
        Self::alloc_inner(node, len, false, false, 1, 0)
    }

    /// Like `alloc_on_node_unfaulted`, but when `node == 0 && reserve_bytes > 0` and Node 0's
    /// local capacity after reserving `reserve_bytes` (e.g. for Helios's GPU-0 `HOST_NUMA`
    /// pinned Host-RAM KV slab + OS margin) is smaller than `len`, binds the prefix strictly
    /// to Node 0 and interleaves only the overflow tail across Nodes `1..num_nodes` (`0xFE` on
    /// 8-NUMA) so Linux never swaps Node 0 weight pages to disk.
    pub fn alloc_on_node_unfaulted_with_reserve(
        node: usize,
        len: usize,
        num_nodes: usize,
        reserve_bytes: usize,
    ) -> std::io::Result<Self> {
        Self::alloc_inner(node, len, false, false, num_nodes, reserve_bytes)
    }

    fn alloc_inner(
        node: usize,
        len: usize,
        use_hugetlb: bool,
        populate: bool,
        num_nodes: usize,
        reserve_bytes: usize,
    ) -> std::io::Result<Self> {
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

        let mut split_local_len: Option<(usize, u64, u64, Option<usize>, u64)> = None;
        if !use_hugetlb && num_nodes >= 2 && reserve_bytes > 0 {
            let topo = NumaTopology::detect();
            if let Some((spill_mask, s_local_mask, sib_phys, rem_sock_mask)) =
                compute_primary_numa_spill_masks(node, &topo.phys_node_ids)
            {
                if let Some(primary_total) = read_numa_node_memtotal_bytes(node) {
                    let local_cap = primary_total.saturating_sub(reserve_bytes) & !(TWO_MB - 1);
                    if aligned_len > local_cap {
                        split_local_len =
                            Some((local_cap, spill_mask, s_local_mask, sib_phys, rem_sock_mask));
                    }
                }
            }
        }

        if let Some((local_cap, spill_mask, s0_mask, sib_phys_opt, rem_sock_mask)) = split_local_len {
            let mask0: u64 = 1u64 << node;
            if local_cap > 0 {
                let rc0 = unsafe {
                    libc::syscall(
                        libc::SYS_mbind,
                        aligned_ptr as *mut c_void,
                        local_cap,
                        2i32, // MPOL_BIND
                        &mask0 as *const u64,
                        64usize,
                        1u32, // MPOL_MF_STRICT
                    )
                };
                if rc0 != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe { libc::munmap(raw, map_len); }
                    return Err(err);
                }
            }
            let spill_len = aligned_len - local_cap;
            // On 8-NUMA dual-socket (NPS=4), prefer same-socket sibling nodes (`s0_mask`)
            // to avoid cross-socket xGMI hops at the 8-NUMA barrier, overflowing to `rem_sock_mask` only
            // if local-socket sibling headroom (leaving >= 2.25 GiB free/node) is exceeded!
            let s0_spill = if s0_mask != 0 {
                let n_s0 = s0_mask.count_ones() as usize;
                let n_rem = rem_sock_mask.count_ones() as usize;
                if let Some(sib_total) = sib_phys_opt.and_then(read_numa_node_memtotal_bytes) {
                    let soft_margin = (3usize << 30) + (512usize << 20); // 3.5 GiB/node same-socket preference
                    let hard_margin = 2usize << 30; // 2.0 GiB/node floor before overflowing
                    let soft_avail = sib_total.saturating_sub(aligned_len.saturating_add(soft_margin));
                    let hard_avail = sib_total.saturating_sub(aligned_len.saturating_add(hard_margin));
                    let s0_soft_cap = soft_avail.saturating_mul(n_s0) & !(TWO_MB - 1);
                    let s0_hard_cap = hard_avail.saturating_mul(n_s0) & !(TWO_MB - 1);
                    if spill_len <= s0_soft_cap || n_rem == 0 {
                        spill_len.min(s0_hard_cap) & !(TWO_MB - 1)
                    } else {
                        // Balance evenly across all sibling nodes (both sockets) so remote nodes
                        // never starve and swap while local-socket siblings sit with 3+ GiB idle.
                        let prop = (spill_len.saturating_mul(n_s0) / (n_s0 + n_rem)) & !(TWO_MB - 1);
                        prop.max(s0_soft_cap).min(s0_hard_cap).min(spill_len) & !(TWO_MB - 1)
                    }
                } else if n_rem > 0 {
                    (spill_len.saturating_mul(n_s0) / (n_s0 + n_rem)) & !(TWO_MB - 1)
                } else {
                    0
                }
            } else {
                0
            };
            if s0_spill > 0 {
                let rc1 = unsafe {
                    mbind_strict_per_node_chunks(
                        aligned_ptr.add(local_cap),
                        s0_spill,
                        s0_mask,
                        1u32, // MPOL_MF_STRICT
                    )
                };
                if rc1 != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe { libc::munmap(raw, map_len); }
                    return Err(err);
                }
            }
            let rem_spill = spill_len - s0_spill;
            let eff_rem_mask: u64 = if s0_spill > 0 { rem_sock_mask } else { spill_mask };
            if rem_spill > 0 {
                let rc2 = unsafe {
                    mbind_strict_per_node_chunks(
                        aligned_ptr.add(local_cap + s0_spill),
                        rem_spill,
                        eff_rem_mask,
                        1u32, // MPOL_MF_STRICT
                    )
                };
                if rc2 != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe { libc::munmap(raw, map_len); }
                    return Err(err);
                }
            }
            eprintln!(
                "[xflare-cpu] Node {} NUMA spill: {:.2} GiB local (Node {}) + {:.2} GiB same-socket (0x{:x}) + {:.2} GiB spill (mask=0x{:x}, reserved {:.2} GiB for Host-RAM KV + OS)",
                node,
                local_cap as f64 / (1024.0 * 1024.0 * 1024.0),
                node,
                s0_spill as f64 / (1024.0 * 1024.0 * 1024.0),
                s0_mask,
                rem_spill as f64 / (1024.0 * 1024.0 * 1024.0),
                eff_rem_mask,
                reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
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

/// Per-node weight shard for an MoE weight pool (supports mixed per-layer `ExpertFormat`,
/// non-uniform 32-row NUMA column splits, VRAM-exclusive slot remapping, and 4 KiB O_DIRECT cold-tail slots).
pub struct NodeWeightShard {
    pub buf: NumaBuffer,
    pub expert_stride: usize,
    pub gate_up_bytes_per_expert: usize,
    pub down_bytes_per_expert: usize,
    pub inter_col_offset: usize,
    pub inter_per_node: usize,
    pub hidden_col_offset: usize,
    pub hidden_per_node: usize,
    pub slot_byte_off: Box<[AtomicUsize]>,
    pub disk_byte_off: Box<[u64]>,
    pub expert_fmt: Box<[ExpertFormat]>,
    pub gu_bytes_lut: Box<[u32]>,
    pub dn_bytes_lut: Box<[u32]>,
    pub stride_lut: Box<[u32]>,
    pub layer_ram_base: Box<[usize]>,
    pub layer_stride: Box<[u32]>,
    pub layer_ram_slots: Box<[u16]>,
    pub escape_static: Box<[u8]>,
    pub escape_dyn: Box<[u8]>,
    pub escape_dyn_cursor: AtomicUsize,
    pub escape_dyn_dedup: std::sync::Mutex<std::collections::HashMap<Box<[u8]>, u32>>,
}

pub const ESCAPE_DYN_CAP_BYTES: usize = 8 << 20;

impl NodeWeightShard {
    pub fn alloc_synthetic(
        geom: MoeGeometry,
        num_nodes: usize,
        node: usize,
        num_experts: usize,
        use_hugetlb: bool,
    ) -> std::io::Result<Self> {
        Self::alloc_synthetic_with_formats(
            geom,
            num_nodes,
            node,
            &[ExpertFormat::Mxfp4Block32],
            num_experts,
            use_hugetlb,
        )
    }

    pub fn alloc_synthetic_with_formats(
        geom: MoeGeometry,
        num_nodes: usize,
        node: usize,
        layer_formats: &[ExpertFormat],
        experts_per_layer: usize,
        use_hugetlb: bool,
    ) -> std::io::Result<Self> {
        let inter_per_node = geom.inter / num_nodes;
        let hidden_per_node = geom.hidden / num_nodes;
        Self::alloc_synthetic_nonuniform(
            geom,
            node,
            node * inter_per_node,
            inter_per_node,
            node * hidden_per_node,
            hidden_per_node,
            layer_formats,
            experts_per_layer,
            use_hugetlb,
        )
    }

    pub fn alloc_synthetic_nonuniform(
        geom: MoeGeometry,
        node: usize,
        inter_col_offset: usize,
        inter_per_node: usize,
        hidden_col_offset: usize,
        hidden_per_node: usize,
        layer_formats: &[ExpertFormat],
        experts_per_layer: usize,
        use_hugetlb: bool,
    ) -> std::io::Result<Self> {
        let num_layers = layer_formats.len().max(1);
        let total_experts = num_layers * experts_per_layer;
        let mut slot_byte_off = Vec::with_capacity(total_experts);
        let mut disk_byte_off = Vec::with_capacity(total_experts);
        let mut expert_fmt = Vec::with_capacity(total_experts);
        let mut gu_bytes_lut = Vec::with_capacity(total_experts);
        let mut dn_bytes_lut = Vec::with_capacity(total_experts);
        let mut stride_lut = Vec::with_capacity(total_experts);
        let mut layer_ram_base = Vec::with_capacity(num_layers);
        let mut layer_stride = Vec::with_capacity(num_layers);
        let layer_ram_slots = vec![experts_per_layer as u16; num_layers];

        let mut cur_off = 0usize;
        let mut max_stride = 0usize;
        let mut first_gu = 0usize;
        let mut first_dn = 0usize;

        for (l, &fmt) in layer_formats.iter().enumerate() {
            let meta = fmt.meta_bytes();
            let gu = inter_per_node * fmt.gate_up_row_bytes(geom.hidden);
            let dn = hidden_per_node * fmt.down_row_bytes(geom.inter);
            let align = if layer_formats.len() == 1 && fmt == ExpertFormat::Mxfp4Block32 { 64 } else { 4096 };
            let stride = (meta + gu + dn + (align - 1)) & !(align - 1);
            layer_ram_base.push(cur_off);
            layer_stride.push(stride as u32);
            if l == 0 {
                first_gu = gu;
                first_dn = dn;
            }
            if stride > max_stride {
                max_stride = stride;
            }
            for _ in 0..experts_per_layer {
                slot_byte_off.push(AtomicUsize::new(cur_off));
                disk_byte_off.push((4096 + cur_off) as u64);
                expert_fmt.push(fmt);
                gu_bytes_lut.push(gu as u32);
                dn_bytes_lut.push(dn as u32);
                stride_lut.push(stride as u32);
                cur_off += stride;
            }
        }

        let total = cur_off.max(4096);
        let buf = NumaBuffer::alloc_on_node(node, total, use_hugetlb)?;

        unsafe {
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ (node as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let words = std::slice::from_raw_parts_mut(buf.ptr as *mut u64, total / 8);
            for w in words.iter_mut() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Keep bytes in 0x76..0x7D (118..125 -> UE8M0 2^-9..2^-2, and non-NaN normal E4M3FN)
                *w = (rng & 0x0505_0505_0505_0505) | 0x7878_7878_7878_7878;
            }
            // Populate realistic scales + outer scale metadata per expert format
            for eid in 0..total_experts {
                let off = slot_byte_off[eid].load(Ordering::Relaxed);
                match expert_fmt[eid] {
                    ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                        // Rewrite NVFP4 bytes into modest E4M3FN range (0x30..0x3F -> 0.5..1.875) + varied nibbles
                        let len = stride_lut[eid] as usize;
                        let ew = std::slice::from_raw_parts_mut(buf.ptr.add(off) as *mut u64, len / 8);
                        for w in ew.iter_mut() {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            *w = (rng & 0x8F8F_8F8F_8F8F_8F8F) & !0x7070_7070_7070_7070 | 0x3030_3030_3030_3030;
                        }
                        let meta_p = buf.ptr.add(off) as *mut Nvfp4ExpertMeta;
                        let w13_amax = 0.75f32 + ((eid % 7) as f32) * 0.05f32;
                        let w13_denom = 6.0f32;
                        let w2_amax = 0.60f32 + ((eid % 5) as f32) * 0.05f32;
                        let w2_denom = 6.0f32;
                        let scale_up = if expert_fmt[eid] == ExpertFormat::Nvfp4B12xBlock16 {
                            (w13_amax * 1.17f32) / w13_denom
                        } else {
                            0.0f32
                        };
                        *meta_p = Nvfp4ExpertMeta {
                            w13_amax,
                            w13_denom,
                            w2_amax,
                            w2_denom,
                            scale_gu: w13_amax / w13_denom,
                            scale_dn: w2_amax / w2_denom,
                            scale_up,
                            _pad: [0; 9],
                        };
                    }
                    ExpertFormat::Mxfp8Block32 => {
                        // Keep UE8M0 scales in 120..125 (2^-7..2^-2) and signed E4M3FN weights in +-0.25..2.0
                        let gu_rb = ExpertFormat::Mxfp8Block32.gate_up_row_bytes(geom.hidden);
                        let dn_rb = ExpertFormat::Mxfp8Block32.down_row_bytes(geom.inter);
                        let h_b32 = geom.hidden / 32;
                        let i_b32 = geom.inter / 32;
                        let gu_p = buf.ptr.add(off);
                        for r in 0..inter_per_node {
                            let rp = gu_p.add(r * gu_rb);
                            for b in 0..(2 * h_b32) {
                                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                                *rp.add(b) = 121 + ((rng >> 56) as u8 % 4);
                            }
                            for k in (2 * h_b32)..gu_rb {
                                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                                *rp.add(k) = (((rng >> 48) as u8) & 0x8F) | 0x30;
                            }
                        }
                        let dn_p = gu_p.add(gu_bytes_lut[eid] as usize);
                        for r in 0..hidden_per_node {
                            let rp = dn_p.add(r * dn_rb);
                            for b in 0..i_b32 {
                                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                                *rp.add(b) = 121 + ((rng >> 56) as u8 % 4);
                            }
                            for k in i_b32..dn_rb {
                                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                                *rp.add(k) = (((rng >> 48) as u8) & 0x8F) | 0x30;
                            }
                        }
                    }
                    ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {}
                }
            }
        }
        let has_s2b = layer_formats.contains(&ExpertFormat::Mxfp4Scale2b);
        let escape_dyn = if has_s2b {
            vec![0u8; ESCAPE_DYN_CAP_BYTES].into_boxed_slice()
        } else {
            Vec::new().into_boxed_slice()
        };

        Ok(Self {
            buf,
            expert_stride: max_stride,
            gate_up_bytes_per_expert: first_gu,
            down_bytes_per_expert: first_dn,
            inter_col_offset,
            inter_per_node,
            hidden_col_offset,
            hidden_per_node,
            slot_byte_off: slot_byte_off.into_boxed_slice(),
            disk_byte_off: disk_byte_off.into_boxed_slice(),
            expert_fmt: expert_fmt.into_boxed_slice(),
            gu_bytes_lut: gu_bytes_lut.into_boxed_slice(),
            dn_bytes_lut: dn_bytes_lut.into_boxed_slice(),
            stride_lut: stride_lut.into_boxed_slice(),
            layer_ram_base: layer_ram_base.into_boxed_slice(),
            layer_stride: layer_stride.into_boxed_slice(),
            layer_ram_slots: layer_ram_slots.into_boxed_slice(),
            escape_static: Vec::new().into_boxed_slice(),
            escape_dyn,
            escape_dyn_cursor: AtomicUsize::new(0),
            escape_dyn_dedup: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }

    /// Resolve a `u32` escape offset (`bit 31 == 0`: static file trailer; `bit 31 == 1`: dynamic D2H arena).
    #[inline(always)]
    pub unsafe fn resolve_escape_ptr(&self, esc_off: u32, len: usize) -> *const u8 {
        if (esc_off & 0x8000_0000) == 0 {
            let off = esc_off as usize;
            debug_assert!(off + len <= self.escape_static.len(), "static escape out of bounds");
            unsafe { self.escape_static.as_ptr().add(off) }
        } else {
            let off = (esc_off & 0x7FFF_FFFF) as usize;
            debug_assert!(off + len <= self.escape_dyn.len(), "dynamic escape out of bounds");
            unsafe { self.escape_dyn.as_ptr().add(off) }
        }
    }

    /// Exact content-deduplicated, non-wrapping allocation in `escape_dyn` for D2H hot-swap
    /// escape scales (`tag = 0xFF`). Because expert weights are immutable during inference,
    /// deduplicating `72B/80B` outlier vectors caps lifetime usage to `< ~100 KiB` out of the
    /// `8 MiB` arena even across millions of `vram_exclusive` D2H swap cycles, and strictly
    /// panics rather than silently wrapping around to `0` so `0-ULP` can never be corrupted.
    #[inline]
    pub fn alloc_escape_dyn(&self, raw: &[u8]) -> u32 {
        let cap = self.escape_dyn.len();
        assert!(cap >= raw.len() + 256, "escape_dyn not initialized for Mxfp4Scale2b shard");
        let len = raw.len();
        let mut dedup = self.escape_dyn_dedup.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&existing) = dedup.get(raw) {
            return existing;
        }
        let base = loop {
            let cur = self.escape_dyn_cursor.load(Ordering::Relaxed);
            let next = cur.checked_add(len).expect("escape_dyn cursor overflow");
            assert!(
                next <= cap,
                "escape_dyn 8 MiB arena exhausted ({cur} + {len} > {cap}); refusing silent wraparound to preserve 0-ULP"
            );
            if self
                .escape_dyn_cursor
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                unsafe {
                    ptr::copy_nonoverlapping(raw.as_ptr(), (self.escape_dyn.as_ptr() as *mut u8).add(cur), len);
                }
                break cur;
            }
        };
        let tagged = 0x8000_0000u32 | (base as u32);
        dedup.insert(Box::<[u8]>::from(raw), tagged);
        tagged
    }

    #[inline(always)]
    pub fn slot_offset_for(&self, layer_id: usize, slot_idx: u16) -> usize {
        self.layer_ram_base[layer_id] + (slot_idx as usize) * (self.layer_stride[layer_id] as usize)
    }

    #[inline(always)]
    pub fn expert_format(&self, expert_id: usize) -> ExpertFormat {
        self.expert_fmt[expert_id]
    }

    #[inline(always)]
    pub fn is_ram_resident(&self, expert_id: usize) -> bool {
        expert_id < self.slot_byte_off.len()
            && self.slot_byte_off[expert_id].load(Ordering::Relaxed) != usize::MAX
    }

    #[inline(always)]
    pub fn total_expert_bytes(&self, expert_id: usize) -> usize {
        self.expert_fmt[expert_id].meta_bytes()
            + (self.gu_bytes_lut[expert_id] as usize)
            + (self.dn_bytes_lut[expert_id] as usize)
    }

    #[inline(always)]
    pub unsafe fn raw_slot_ptr(&self, expert_id: usize) -> *const u8 {
        let off = self.slot_byte_off[expert_id].load(Ordering::Relaxed);
        assert_ne!(off, usize::MAX, "Expert {expert_id} is not RAM-resident");
        unsafe { self.buf.ptr.add(off) }
    }

    #[inline(always)]
    pub unsafe fn nvfp4_meta(&self, expert_id: usize) -> Nvfp4ExpertMeta {
        let off = self.slot_byte_off[expert_id].load(Ordering::Relaxed);
        assert_ne!(off, usize::MAX, "Expert {expert_id} is not RAM-resident");
        unsafe { *(self.buf.ptr.add(off) as *const Nvfp4ExpertMeta) }
    }

    #[inline(always)]
    pub unsafe fn gate_up_ptr(&self, expert_id: usize) -> *const u8 {
        let off = self.slot_byte_off[expert_id].load(Ordering::Relaxed);
        assert_ne!(off, usize::MAX, "Expert {expert_id} is not RAM-resident");
        let meta = self.expert_fmt[expert_id].meta_bytes();
        unsafe { self.buf.ptr.add(off + meta) }
    }

    #[inline(always)]
    pub unsafe fn down_ptr(&self, expert_id: usize) -> *const u8 {
        let off = self.slot_byte_off[expert_id].load(Ordering::Relaxed);
        assert_ne!(off, usize::MAX, "Expert {expert_id} is not RAM-resident");
        let meta = self.expert_fmt[expert_id].meta_bytes();
        let gu = self.gu_bytes_lut[expert_id] as usize;
        unsafe { self.buf.ptr.add(off + meta + gu) }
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
    UnpackSingleExpert = 6,
    RepackTpSingleExpert = 7,
}

/// Shared execution context polled by all worker threads (spin-first, zero OS syscall during decode).
struct SharedExec {
    geom: MoeGeometry,
    topo: NumaTopology,
    num_nodes: usize,
    lanes_per_node: usize,
    max_lanes_per_node: usize,
    active_lanes_per_node: AtomicUsize,
    phys_cores_per_node: usize,
    smt_route_thresh: usize,
    m1_phys_only: bool,
    prestash_phys_only: bool,
    force_guided: bool,
    use_nta_for_cold: AtomicBool,
    batch_stream_nta: AtomicBool,
    shutdown: AtomicBool,
    abort_prestash: AtomicBool,

    // Job doorbell (1 cache line) + lockless idle futex + elastic SMT sibling doorbell/futex
    job_seq: AlignedAtomicU64,
    worker_futex: AlignedAtomicU32,
    sleeping_workers: AlignedAtomicU32,
    smt_job_seq: AlignedAtomicU64,
    smt_futex: AlignedAtomicU32,
    smt_parked: AlignedAtomicU32,
    smt_wake_calls: AtomicU64,

    // Active job payload (written before job_seq.store(Release))
    num_tokens_active: AtomicU32,
    num_groups: AtomicU32,
    groups: Box<[ExpertGroup]>,
    batch_span_mode: AtomicBool,
    batch_toks_ptr: AtomicU64,
    batch_wts_ptr: AtomicU64,
    batch_spans: Box<[BatchExpertSpan]>,
    prestash_count: AtomicU32,
    prestash_completed: AtomicU32,
    prestash_expert_done_lanes: [AtomicU32; 32],
    prestash_experts: [u16; 32],
    // Phase 3 double-buffered GPU H2D staging parameters
    stage_start: AtomicU32,
    stage_count: AtomicU32,
    stage_experts: [u16; 32],
    stage_slab_ptr: AtomicU64,
    stage_tp_rank: AtomicU32,
    stage_tp_world: AtomicU32,
    stage_g1_cols: AtomicU32,
    unpack_layer_id: AtomicU32,
    unpack_ram_slot: AtomicU32,
    stage_layout: stage::StageSlabLayout,
    #[allow(dead_code)]
    single_layout: stage::StageSlabLayout,

    // Input activations (internal BF16 scratch [MAX_TOKENS, H] OR zero-copy external pointer `x_bf16_ext`)
    // and shared intermediate [MAX_ROUTES, I] BF16
    x_bf16: *mut u16,
    x_bf16_map_len: usize,
    x_bf16_ext: AtomicU64,
    active_tok_mask: [AtomicU64; 4],
    skip_inactive_zero: AtomicBool,
    all_tokens_active: AtomicBool,
    phase_b_zero_f32: AtomicBool,
    use_static_partition: AtomicBool,
    lane_phys_core_id: [[u32; MAX_LANES_PER_NODE]; MAX_NODES],
    phase_a_lane_q: [[AtomicU32; MAX_LANES_PER_NODE + 1]; MAX_NODES],
    phase_b_lane_r: [[AtomicU32; MAX_LANES_PER_NODE + 1]; MAX_NODES],
    mid_bf16: *mut u16,
    mid_bf16_map_len: usize,
    // Output pointers (disjoint H/num_nodes slices per node!)
    out_f32: AtomicU64,
    out_bf16: AtomicU64, // optional: if non-zero, Phase B lanes zero out_f32 & pack directly -> out_bf16!

    // Per-node dynamic work claimers for Phase A (Gate/Up) & Phase B (Down)
    node_phase_a_next: [AlignedAtomicI32; MAX_NODES],
    node_phase_a_done_lanes: [AlignedAtomicU32; MAX_NODES],
    // Cross-NUMA Phase A completion flags (1 cache line per node) + local CCD release flag (8x less XGMI traffic!)
    node_phase_a_seq: [AlignedAtomicU64; MAX_NODES],
    node_phase_a_all_seq: [AlignedAtomicU64; MAX_NODES],

    node_phase_b_next: [AlignedAtomicI32; MAX_NODES],
    node_phase_b_done_lanes: [AlignedAtomicU32; MAX_NODES],
    node_done_seq: [AlignedAtomicU64; MAX_NODES],

    // Inline Pass-1 cold-tail O_DIRECT pread slots executed by each node's helper lane
    // (`lane == job_lanes`) in parallel with `lanes 0..job_lanes` compute ONLY when the exact
    // `seq`'s `pack_job` word carries `JOB_COLD_IO_PASS1_BIT` (eliminating subset-lane data races!).
    cold_io_ops: [std::cell::UnsafeCell<Vec<cold_tier::ColdIoReadOp>>; MAX_NODES],
    cold_io_err: [AtomicI32; MAX_NODES],
    node_cold_io_done_seq: [AlignedAtomicU64; MAX_NODES],

    // Shards per NUMA node
    shards: Vec<NodeWeightShard>,
}

unsafe impl Send for SharedExec {}
unsafe impl Sync for SharedExec {}

const JOB_COLD_IO_PASS1_BIT: u64 = 1u64 << 16;

/// Clamp `lanes_per_node` into the valid `1..=MAX_LANES_PER_NODE (128)` range.
#[inline(always)]
pub const fn clamp_lanes_per_node(lanes_per_node: usize) -> usize {
    if lanes_per_node < 1 {
        1
    } else if lanes_per_node > MAX_LANES_PER_NODE {
        MAX_LANES_PER_NODE
    } else {
        lanes_per_node
    }
}

/// Compute `max_lanes_per_node` bounded strictly to `1..=MAX_LANES_PER_NODE (128)`.
#[inline(always)]
pub fn compute_max_lanes_per_node(
    lanes_per_node: usize,
    elastic_req: usize,
    min_node_cpus: usize,
) -> usize {
    let base = clamp_lanes_per_node(lanes_per_node);
    if elastic_req > base {
        elastic_req.min(min_node_cpus).clamp(base, MAX_LANES_PER_NODE)
    } else {
        base
    }
}

/// Atomically pack `(47-bit seq, 1-bit cold_io_pass1, 8-bit active_lanes, 8-bit task_kind)` into a
/// single 64-bit doorbell word so subset-lane jobs (`PrestashL3`, `M=1` downshift, `set_active_lanes_per_node`,
/// and Pass-1 `cold_io_pass1`) are 100% race-free even if a skipped lane wakes after the next job publishes.
#[inline(always)]
const fn pack_job(seq: u64, job_lanes: usize, kind: TaskKind, cold_io_pass1: bool) -> u64 {
    (seq << 17)
        | (if cold_io_pass1 { JOB_COLD_IO_PASS1_BIT } else { 0 })
        | (((job_lanes as u64) & 0xFF) << 8)
        | ((kind as u64) & 0xFF)
}

#[inline(always)]
const fn unpack_job(packed: u64) -> (u64, usize, u32, bool) {
    (
        packed >> 17,
        ((packed >> 8) & 0xFF) as usize,
        (packed & 0xFF) as u32,
        (packed & JOB_COLD_IO_PASS1_BIT) != 0,
    )
}

impl SharedExec {
    #[inline]
    fn publish_job(&self, seq: u64, job_lanes: usize, kind: TaskKind) {
        self.publish_job_ex(seq, job_lanes, kind, false);
    }

    #[inline]
    fn publish_job_ex(&self, seq: u64, job_lanes: usize, kind: TaskKind, cold_io_pass1: bool) {
        self.job_seq
            .0
            .swap(pack_job(seq, job_lanes, kind, cold_io_pass1), Ordering::SeqCst);
        if self.sleeping_workers.0.load(Ordering::SeqCst) != 0 {
            self.worker_futex.0.fetch_add(1, Ordering::SeqCst);
            futex_wake_all(&self.worker_futex);
        }
    }

    #[inline]
    fn record_prestash_expert_lane_done(&self, k: usize, total_active_lanes: u32) {
        if k < 32 {
            if self.prestash_expert_done_lanes[k].fetch_add(1, Ordering::AcqRel) + 1 == total_active_lanes {
                self.prestash_completed.fetch_max((k + 1) as u32, Ordering::Release);
            }
        }
    }

    #[inline]
    fn set_active_lanes_per_node(&self, lanes: usize) -> usize {
        let cap = self.max_lanes_per_node.min(MAX_LANES_PER_NODE).max(1);
        let clamped = lanes.clamp(1, cap);
        self.active_lanes_per_node.store(clamped, Ordering::Release);
        clamped
    }
}

impl Drop for SharedExec {
    fn drop(&mut self) {
        unsafe {
            if !self.x_bf16.is_null() && self.x_bf16_map_len > 0 {
                libc::munmap(self.x_bf16 as *mut c_void, self.x_bf16_map_len);
            }
            if !self.mid_bf16.is_null() && self.mid_bf16_map_len > 0 {
                libc::munmap(self.mid_bf16 as *mut c_void, self.mid_bf16_map_len);
            }
        }
    }
}

/// Pure-Rust inline degree-6 Cody-Waite `exp(x)` (`< 2e-7` rel err, 0 `libm` calls, 0 AVX-512 ZMM clobbers).
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let xc = x.clamp(-87.3f32, 88.0f32);
    let kf = (xc * std::f32::consts::LOG2_E).round_ties_even();
    let r = (xc - kf * 0.693145751953125f32) - kf * 1.428606765330187045e-6f32;
    let mut p = 1.38888889e-3f32;
    p = p * r + 8.33333333e-3f32;
    p = p * r + 4.16666667e-2f32;
    p = p * r + 1.66666667e-1f32;
    p = p * r + 0.5f32;
    p = p * r + 1.0f32;
    p = p * r + 1.0f32;
    let ki = kf as i32;
    let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
    p * pow2k
}

#[inline(always)]
fn fast_silu(x: f32) -> f32 {
    x / (1.0 + fast_exp_f32(-x))
}

#[inline(always)]
fn fast_tanh_f32(z: f32) -> f32 {
    let az = z.abs();
    if az < 0.002f32 {
        z * (1.0f32 - z * z * (1.0f32 / 3.0f32))
    } else {
        let e = fast_exp_f32(-2.0f32 * az);
        ((1.0f32 - e) / (1.0f32 + e)).copysign(z)
    }
}

#[inline(always)]
pub fn apply_gated_act(act: GatedAct, mut g: f32, mut u: f32) -> f32 {
    match act {
        GatedAct::SwiGlu => fast_silu(g) * u,
        GatedAct::ClampedSwiGlu { limit } => {
            if limit > 0.0 {
                u = u.clamp(-limit, limit);
                if g > limit {
                    g = limit;
                }
            }
            fast_silu(g) * u
        }
        GatedAct::SiTU { gate_cap, up_cap } => {
            let gc = gate_cap * fast_tanh_f32(g / gate_cap);
            let uc = up_cap * fast_tanh_f32(u / up_cap);
            let sig = 1.0 / (1.0 + fast_exp_f32(-g));
            gc * sig * uc
        }
    }
}

/// 4-wide SIMD inline `exp(x)` (`__m128` -> `__m128`, `< 2e-7` rel err, zero `libm` calls / ZMM spills).
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn fast_exp4_ps(x: __m128) -> __m128 {
    let xc = _mm_max_ps(_mm_min_ps(x, _mm_set1_ps(88.0f32)), _mm_set1_ps(-87.3f32));
    let kf = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm_mul_ps(xc, _mm_set1_ps(std::f32::consts::LOG2_E)),
    );
    let r = _mm_fnmadd_ps(
        kf,
        _mm_set1_ps(1.428606765330187045e-6f32),
        _mm_fnmadd_ps(kf, _mm_set1_ps(0.693145751953125f32), xc),
    );
    let mut p = _mm_set1_ps(1.38888889e-3f32);
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(8.33333333e-3f32));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(4.16666667e-2f32));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.66666667e-1f32));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(0.5f32));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f32));
    p = _mm_fmadd_ps(p, r, _mm_set1_ps(1.0f32));
    let ki = _mm_cvtps_epi32(kf);
    let pow2k = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23));
    _mm_mul_ps(p, pow2k)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn fast_tanh4_ps(z: __m128) -> __m128 {
    unsafe {
        let sign_bit = _mm_set1_ps(-0.0f32);
        let az = _mm_andnot_ps(sign_bit, z);
        let sign = _mm_and_ps(sign_bit, z);
        let e = fast_exp4_ps(_mm_mul_ps(_mm_set1_ps(-2.0f32), az));
        let one = _mm_set1_ps(1.0f32);
        let big = _mm_or_ps(_mm_div_ps(_mm_sub_ps(one, e), _mm_add_ps(one, e)), sign);
        let z2 = _mm_mul_ps(z, z);
        let small = _mm_mul_ps(z, _mm_fnmadd_ps(z2, _mm_set1_ps(1.0f32 / 3.0f32), one));
        let is_small = _mm_cmplt_ps(az, _mm_set1_ps(0.002f32));
        _mm_blendv_ps(big, small, is_small)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
unsafe fn apply_gated_act4_store_bf16(act: GatedAct, mut g: __m128, mut u: __m128, dst: *mut u16) {
    unsafe {
        let one = _mm_set1_ps(1.0f32);
        let neg_zero = _mm_set1_ps(-0.0f32);
        let out = match act {
            GatedAct::SwiGlu => {
                let sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
                _mm_mul_ps(_mm_mul_ps(g, sig), u)
            }
            GatedAct::ClampedSwiGlu { limit } => {
                if limit > 0.0 {
                    let lim = _mm_set1_ps(limit);
                    let nlim = _mm_set1_ps(-limit);
                    u = _mm_max_ps(_mm_min_ps(u, lim), nlim);
                    g = _mm_min_ps(g, lim);
                }
                let sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
                _mm_mul_ps(_mm_mul_ps(g, sig), u)
            }
            GatedAct::SiTU { gate_cap, up_cap } => {
                let gc_v = _mm_set1_ps(gate_cap);
                let uc_v = _mm_set1_ps(up_cap);
                let gc = _mm_mul_ps(gc_v, fast_tanh4_ps(_mm_mul_ps(g, _mm_set1_ps(1.0f32 / gate_cap))));
                let uc = _mm_mul_ps(uc_v, fast_tanh4_ps(_mm_mul_ps(u, _mm_set1_ps(1.0f32 / up_cap))));
                let sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
                _mm_mul_ps(_mm_mul_ps(gc, sig), uc)
            }
        };
        let bf = std::mem::transmute::<__m128bh, __m128i>(_mm_cvtneps_pbh(out));
        _mm_storel_epi64(dst as *mut __m128i, bf);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx512bf16")]
unsafe fn apply_gated_act2_store_bf16(act: GatedAct, gu: __m128, dst: *mut u16) {
    unsafe {
        let mut g = gu;
        let mut u = _mm_movehl_ps(gu, gu);
        let one = _mm_set1_ps(1.0f32);
        let neg_zero = _mm_set1_ps(-0.0f32);
        let out = match act {
            GatedAct::SwiGlu => {
                let sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
                _mm_mul_ps(_mm_mul_ps(g, sig), u)
            }
            GatedAct::ClampedSwiGlu { limit } => {
                if limit > 0.0 {
                    let lim = _mm_set1_ps(limit);
                    let nlim = _mm_set1_ps(-limit);
                    u = _mm_max_ps(_mm_min_ps(u, lim), nlim);
                    g = _mm_min_ps(g, lim);
                }
                let sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
                _mm_mul_ps(_mm_mul_ps(g, sig), u)
            }
            GatedAct::SiTU { gate_cap, up_cap } => {
                let gc_v = _mm_set1_ps(gate_cap);
                let uc_v = _mm_set1_ps(up_cap);
                let gc = _mm_mul_ps(gc_v, fast_tanh4_ps(_mm_mul_ps(g, _mm_set1_ps(1.0f32 / gate_cap))));
                let uc = _mm_mul_ps(uc_v, fast_tanh4_ps(_mm_mul_ps(u, _mm_set1_ps(1.0f32 / up_cap))));
                let sig = _mm_div_ps(one, _mm_add_ps(one, fast_exp4_ps(_mm_xor_ps(g, neg_zero))));
                _mm_mul_ps(_mm_mul_ps(gc, sig), uc)
            }
        };
        let bf = std::mem::transmute::<__m128bh, __m128i>(_mm_cvtneps_pbh(out));
        ptr::write_unaligned(dst as *mut u32, _mm_cvtsi128_si32(bf) as u32);
    }
}

/// 4-way SIMD horizontal reduction: reduces four `__m512` accumulators `[a0, a1, a2, a3]`
/// into one `__m128` `[sum(a0), sum(a1), sum(a2), sum(a3)]` (~4x fewer shuffle ops than 4x reduce_add!).
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn hsum4_ps(a0: __m512, a1: __m512, a2: __m512, a3: __m512) -> __m128 {
    unsafe {
        let b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps::<1>(a0));
        let b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps::<1>(a1));
        let b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps::<1>(a2));
        let b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps::<1>(a3));
        let c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps::<1>(b0));
        let c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps::<1>(b1));
        let c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps::<1>(b2));
        let c3 = _mm_add_ps(_mm256_castps256_ps128(b3), _mm256_extractf128_ps::<1>(b3));
        let t0 = _mm_unpacklo_ps(c0, c1);
        let t1 = _mm_unpackhi_ps(c0, c1);
        let t2 = _mm_unpacklo_ps(c2, c3);
        let t3 = _mm_unpackhi_ps(c2, c3);
        let s01 = _mm_add_ps(t0, t1);
        let s23 = _mm_add_ps(t2, t3);
        let lo = _mm_movelh_ps(s01, s23);
        let hi = _mm_movehl_ps(s23, s01);
        _mm_add_ps(lo, hi)
    }
}

/// Phase A kernel: Gate/Up + GatedAct for one expert group (`M` tokens) on `rows [r0..r1)` of this NUMA node.
/// Uses 4-instruction AVX-512 VBMI unpack (`vpermq + vpmultishiftqb + vpternlogd + vpermb`) + `_mm512_dpbf16_ps`.
#[inline(always)]
unsafe fn prefetch_nta_cl(p: *const u8, ahead_bytes: usize) {
    unsafe {
        _mm_prefetch(p.wrapping_add(ahead_bytes) as *const i8, _MM_HINT_NTA);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_gate_up_tile<const M: usize, const SCALE_2B: bool, const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let n_blocks = h / 32;
        let s2b_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(n_blocks);
        let gu_hdr_b = if SCALE_2B {
            ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h)
        } else {
            2 * n_blocks
        };
        let row_bytes = if SCALE_2B {
            ExpertFormat::Mxfp4Scale2b.gate_up_row_bytes(h)
        } else {
            exec.geom.gate_up_row_bytes()
        };
        let shard = &exec.shards[node];
        let node_col_off = shard.inter_col_offset;
        let base_ptr = shard.gate_up_ptr(grp.expert_id as usize);
        let shift_tbl = _mm512_set1_epi64(0x0b0b_0707_0303_3f3f_i64);
        let sel_tbl = _mm512_set1_epi16(0x0100);
        let mask1e = _mm512_set1_epi8(0x1E);

        let x_ext = exec.x_bf16_ext.load(Ordering::Relaxed) as *const u16;
        let x_base = if x_ext.is_null() { exec.x_bf16 as *const u16 } else { x_ext };
        let mut xs: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            xs[t] = x_base.add((grp.tokens[t] as usize) * h);
        }

        let act = exec.geom.act;
        let mut sg_s = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 4];
        let mut su_s = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 4];

        let mut r = r0;
        if M == 1 {
            let x0 = xs[0];
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let (sg0, su0, sg1, su1, sg2, su2, sg3, su3) = if SCALE_2B {
                    decode_ue8m0_s2b_vec_avx512(row0, n_blocks, shard, sg_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row0.add(s2b_vec_b), n_blocks, shard, su_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1, n_blocks, shard, sg_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1.add(s2b_vec_b), n_blocks, shard, su_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row2, n_blocks, shard, sg_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row2.add(s2b_vec_b), n_blocks, shard, su_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row3, n_blocks, shard, sg_s[3].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row3.add(s2b_vec_b), n_blocks, shard, su_s[3].as_mut_ptr());
                    (
                        sg_s[0].as_ptr(),
                        su_s[0].as_ptr(),
                        sg_s[1].as_ptr(),
                        su_s[1].as_ptr(),
                        sg_s[2].as_ptr(),
                        su_s[2].as_ptr(),
                        sg_s[3].as_ptr(),
                        su_s[3].as_ptr(),
                    )
                } else {
                    (
                        row0,
                        row0.add(n_blocks),
                        row1,
                        row1.add(n_blocks),
                        row2,
                        row2.add(n_blocks),
                        row3,
                        row3.add(n_blocks),
                    )
                };
                let w0 = row0.add(gu_hdr_b);
                let w1 = row1.add(gu_hdr_b);
                let w2 = row2.add(gu_hdr_b);
                let w3 = row3.add(gu_hdr_b);

                let mut ag0 = _mm512_setzero_ps();
                let mut au0 = _mm512_setzero_ps();
                let mut ag1 = _mm512_setzero_ps();
                let mut au1 = _mm512_setzero_ps();
                let mut ag2 = _mm512_setzero_ps();
                let mut au2 = _mm512_setzero_ps();
                let mut ag3 = _mm512_setzero_ps();
                let mut au3 = _mm512_setzero_ps();

                for b in 0..n_blocks {
                    let c = b * 32;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                        prefetch_nta_cl(w2.wrapping_add(c), 256);
                        prefetch_nta_cl(w3.wrapping_add(c), 256);
                    }
                    let xb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(x0.add(c) as *const __m512i),
                    );
                    let wp0 = w0.add(c);
                    let wg0 = unpack_mxfp4_32_vbmi(wp0, *sg0.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu0 = unpack_mxfp4_32_vbmi(wp0.add(16), *su0.add(b), shift_tbl, sel_tbl, mask1e);
                    ag0 = _mm512_dpbf16_ps(ag0, wg0, xb);
                    au0 = _mm512_dpbf16_ps(au0, wu0, xb);

                    let wp1 = w1.add(c);
                    let wg1 = unpack_mxfp4_32_vbmi(wp1, *sg1.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu1 = unpack_mxfp4_32_vbmi(wp1.add(16), *su1.add(b), shift_tbl, sel_tbl, mask1e);
                    ag1 = _mm512_dpbf16_ps(ag1, wg1, xb);
                    au1 = _mm512_dpbf16_ps(au1, wu1, xb);

                    let wp2 = w2.add(c);
                    let wg2 = unpack_mxfp4_32_vbmi(wp2, *sg2.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu2 = unpack_mxfp4_32_vbmi(wp2.add(16), *su2.add(b), shift_tbl, sel_tbl, mask1e);
                    ag2 = _mm512_dpbf16_ps(ag2, wg2, xb);
                    au2 = _mm512_dpbf16_ps(au2, wu2, xb);

                    let wp3 = w3.add(c);
                    let wg3 = unpack_mxfp4_32_vbmi(wp3, *sg3.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu3 = unpack_mxfp4_32_vbmi(wp3.add(16), *su3.add(b), shift_tbl, sel_tbl, mask1e);
                    ag3 = _mm512_dpbf16_ps(ag3, wg3, xb);
                    au3 = _mm512_dpbf16_ps(au3, wu3, xb);
                }

                let g_v = hsum4_ps(ag0, ag1, ag2, ag3);
                let u_v = hsum4_ps(au0, au1, au2, au3);
                let row_off = (grp.row_base as usize) * i_total + node_col_off + r;
                apply_gated_act4_store_bf16(act, g_v, u_v, exec.mid_bf16.add(row_off));
                r += 4;
            }
        } else if M == 2 {
            // R=4 unrolled Gate/Up for M=2: 16 ZMM accumulators + 2 xv + 4 lut + 2 w = 24 ZMM (<32, 0 spills!)
            // Halves BF16 activation loads and hides Zen 4 dpbf16 latency completely!
            let x0 = xs[0];
            let x1 = xs[1];
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let (sg0, su0, sg1, su1, sg2, su2, sg3, su3) = if SCALE_2B {
                    decode_ue8m0_s2b_vec_avx512(row0, n_blocks, shard, sg_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row0.add(s2b_vec_b), n_blocks, shard, su_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1, n_blocks, shard, sg_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1.add(s2b_vec_b), n_blocks, shard, su_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row2, n_blocks, shard, sg_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row2.add(s2b_vec_b), n_blocks, shard, su_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row3, n_blocks, shard, sg_s[3].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row3.add(s2b_vec_b), n_blocks, shard, su_s[3].as_mut_ptr());
                    (
                        sg_s[0].as_ptr(),
                        su_s[0].as_ptr(),
                        sg_s[1].as_ptr(),
                        su_s[1].as_ptr(),
                        sg_s[2].as_ptr(),
                        su_s[2].as_ptr(),
                        sg_s[3].as_ptr(),
                        su_s[3].as_ptr(),
                    )
                } else {
                    (
                        row0,
                        row0.add(n_blocks),
                        row1,
                        row1.add(n_blocks),
                        row2,
                        row2.add(n_blocks),
                        row3,
                        row3.add(n_blocks),
                    )
                };
                let w0 = row0.add(gu_hdr_b);
                let w1 = row1.add(gu_hdr_b);
                let w2 = row2.add(gu_hdr_b);
                let w3 = row3.add(gu_hdr_b);

                let mut ag0_0 = _mm512_setzero_ps();
                let mut au0_0 = _mm512_setzero_ps();
                let mut ag0_1 = _mm512_setzero_ps();
                let mut au0_1 = _mm512_setzero_ps();
                let mut ag1_0 = _mm512_setzero_ps();
                let mut au1_0 = _mm512_setzero_ps();
                let mut ag1_1 = _mm512_setzero_ps();
                let mut au1_1 = _mm512_setzero_ps();
                let mut ag2_0 = _mm512_setzero_ps();
                let mut au2_0 = _mm512_setzero_ps();
                let mut ag2_1 = _mm512_setzero_ps();
                let mut au2_1 = _mm512_setzero_ps();
                let mut ag3_0 = _mm512_setzero_ps();
                let mut au3_0 = _mm512_setzero_ps();
                let mut ag3_1 = _mm512_setzero_ps();
                let mut au3_1 = _mm512_setzero_ps();

                for b in 0..n_blocks {
                    let c = b * 32;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                        prefetch_nta_cl(w2.wrapping_add(c), 256);
                        prefetch_nta_cl(w3.wrapping_add(c), 256);
                    }
                    let xb0 = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(x0.add(c) as *const __m512i),
                    );
                    let xb1 = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(x1.add(c) as *const __m512i),
                    );

                    let wp0 = w0.add(c);
                    let wg0 = unpack_mxfp4_32_vbmi(wp0, *sg0.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu0 = unpack_mxfp4_32_vbmi(wp0.add(16), *su0.add(b), shift_tbl, sel_tbl, mask1e);
                    ag0_0 = _mm512_dpbf16_ps(ag0_0, wg0, xb0);
                    au0_0 = _mm512_dpbf16_ps(au0_0, wu0, xb0);
                    ag0_1 = _mm512_dpbf16_ps(ag0_1, wg0, xb1);
                    au0_1 = _mm512_dpbf16_ps(au0_1, wu0, xb1);

                    let wp1 = w1.add(c);
                    let wg1 = unpack_mxfp4_32_vbmi(wp1, *sg1.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu1 = unpack_mxfp4_32_vbmi(wp1.add(16), *su1.add(b), shift_tbl, sel_tbl, mask1e);
                    ag1_0 = _mm512_dpbf16_ps(ag1_0, wg1, xb0);
                    au1_0 = _mm512_dpbf16_ps(au1_0, wu1, xb0);
                    ag1_1 = _mm512_dpbf16_ps(ag1_1, wg1, xb1);
                    au1_1 = _mm512_dpbf16_ps(au1_1, wu1, xb1);

                    let wp2 = w2.add(c);
                    let wg2 = unpack_mxfp4_32_vbmi(wp2, *sg2.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu2 = unpack_mxfp4_32_vbmi(wp2.add(16), *su2.add(b), shift_tbl, sel_tbl, mask1e);
                    ag2_0 = _mm512_dpbf16_ps(ag2_0, wg2, xb0);
                    au2_0 = _mm512_dpbf16_ps(au2_0, wu2, xb0);
                    ag2_1 = _mm512_dpbf16_ps(ag2_1, wg2, xb1);
                    au2_1 = _mm512_dpbf16_ps(au2_1, wu2, xb1);

                    let wp3 = w3.add(c);
                    let wg3 = unpack_mxfp4_32_vbmi(wp3, *sg3.add(b), shift_tbl, sel_tbl, mask1e);
                    let wu3 = unpack_mxfp4_32_vbmi(wp3.add(16), *su3.add(b), shift_tbl, sel_tbl, mask1e);
                    ag3_0 = _mm512_dpbf16_ps(ag3_0, wg3, xb0);
                    au3_0 = _mm512_dpbf16_ps(au3_0, wu3, xb0);
                    ag3_1 = _mm512_dpbf16_ps(ag3_1, wg3, xb1);
                    au3_1 = _mm512_dpbf16_ps(au3_1, wu3, xb1);
                }

                let col0 = node_col_off + r;
                let off0 = (grp.row_base as usize) * i_total + col0;
                let off1 = (grp.row_base as usize + 1) * i_total + col0;
                apply_gated_act4_store_bf16(act, hsum4_ps(ag0_0, ag1_0, ag2_0, ag3_0), hsum4_ps(au0_0, au1_0, au2_0, au3_0), exec.mid_bf16.add(off0));
                apply_gated_act4_store_bf16(act, hsum4_ps(ag0_1, ag1_1, ag2_1, ag3_1), hsum4_ps(au0_1, au1_1, au2_1, au3_1), exec.mid_bf16.add(off1));
                r += 4;
            }
        } else if M <= 4 {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let (sg0, su0, sg1, su1) = if SCALE_2B {
                    decode_ue8m0_s2b_vec_avx512(row0, n_blocks, shard, sg_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row0.add(s2b_vec_b), n_blocks, shard, su_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1, n_blocks, shard, sg_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1.add(s2b_vec_b), n_blocks, shard, su_s[1].as_mut_ptr());
                    (sg_s[0].as_ptr(), su_s[0].as_ptr(), sg_s[1].as_ptr(), su_s[1].as_ptr())
                } else {
                    (row0, row0.add(n_blocks), row1, row1.add(n_blocks))
                };
                let w0 = row0.add(gu_hdr_b);
                let w1 = row1.add(gu_hdr_b);

                let mut ag0 = [_mm512_setzero_ps(); M];
                let mut au0 = [_mm512_setzero_ps(); M];
                let mut ag1 = [_mm512_setzero_ps(); M];
                let mut au1 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                    }
                    let mut xv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        xv[t] = _mm512_loadu_si512(xs[t].add(c) as *const __m512i);
                    }
                    let wp0 = w0.add(b * 32);
                    let wg0 = unpack_mxfp4_32_vbmi(wp0, *sg0.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        ag0[t] = _mm512_dpbf16_ps(ag0[t], wg0, std::mem::transmute::<__m512i, __m512bh>(xv[t]));
                    }
                    let wu0 = unpack_mxfp4_32_vbmi(wp0.add(16), *su0.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        au0[t] = _mm512_dpbf16_ps(au0[t], wu0, std::mem::transmute::<__m512i, __m512bh>(xv[t]));
                    }
                    let wp1 = w1.add(b * 32);
                    let wg1 = unpack_mxfp4_32_vbmi(wp1, *sg1.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        ag1[t] = _mm512_dpbf16_ps(ag1[t], wg1, std::mem::transmute::<__m512i, __m512bh>(xv[t]));
                    }
                    let wu1 = unpack_mxfp4_32_vbmi(wp1.add(16), *su1.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        au1[t] = _mm512_dpbf16_ps(au1[t], wu1, std::mem::transmute::<__m512i, __m512bh>(xv[t]));
                    }
                }

                let col0 = node_col_off + r;
                for t in 0..M {
                    let gu = hsum4_ps(ag0[t], ag1[t], au0[t], au1[t]);
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    apply_gated_act2_store_bf16(act, gu, exec.mid_bf16.add(row_off));
                }
                r += 2;
            }
        } else {
            // Wide-M (5..=12): L1D-unpacked 4x6 AVX-512 vdpbf16ps GEMM (0 register spills, 1.0x MXFP4/s2b
            // unpack amortized across all M tokens, vectorized 4-way ClampedSwiGLU + BF16 store).
            const K_TILE: usize = 32; // 32 * 4 * 64B = 8 KiB <= 32 KiB L1D
            let mut wg_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
            let mut wu_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
            let wg_ptr = wg_tile.as_mut_ptr() as *mut __m512bh;
            let wu_ptr = wu_tile.as_mut_ptr() as *mut __m512bh;

            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let (sg0, su0, sg1, su1, sg2, su2, sg3, su3) = if SCALE_2B {
                    decode_ue8m0_s2b_vec_avx512(row0, n_blocks, shard, sg_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row0.add(s2b_vec_b), n_blocks, shard, su_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1, n_blocks, shard, sg_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row1.add(s2b_vec_b), n_blocks, shard, su_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row2, n_blocks, shard, sg_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row2.add(s2b_vec_b), n_blocks, shard, su_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row3, n_blocks, shard, sg_s[3].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(row3.add(s2b_vec_b), n_blocks, shard, su_s[3].as_mut_ptr());
                    (
                        sg_s[0].as_ptr(),
                        su_s[0].as_ptr(),
                        sg_s[1].as_ptr(),
                        su_s[1].as_ptr(),
                        sg_s[2].as_ptr(),
                        su_s[2].as_ptr(),
                        sg_s[3].as_ptr(),
                        su_s[3].as_ptr(),
                    )
                } else {
                    (
                        row0,
                        row0.add(n_blocks),
                        row1,
                        row1.add(n_blocks),
                        row2,
                        row2.add(n_blocks),
                        row3,
                        row3.add(n_blocks),
                    )
                };
                let w0 = row0.add(gu_hdr_b);
                let w1 = row1.add(gu_hdr_b);
                let w2 = row2.add(gu_hdr_b);
                let w3 = row3.add(gu_hdr_b);

                let mut g_sums = [[0.0f32; 4]; M];
                let mut u_sums = [[0.0f32; 4]; M];

                let mut b0 = 0usize;
                while b0 < n_blocks {
                    let k_len = (n_blocks - b0).min(K_TILE);
                    for k in 0..k_len {
                        let b = b0 + k;
                        let c = b * 32;
                        if USE_NTA && (b & 1) == 0 {
                            prefetch_nta_cl(w0.wrapping_add(c), 256);
                            prefetch_nta_cl(w1.wrapping_add(c), 256);
                            prefetch_nta_cl(w2.wrapping_add(c), 256);
                            prefetch_nta_cl(w3.wrapping_add(c), 256);
                        }
                        let wp0 = w0.add(c);
                        let wp1 = w1.add(c);
                        let wp2 = w2.add(c);
                        let wp3 = w3.add(c);
                        let gd = wg_ptr.add(k * 4);
                        let ud = wu_ptr.add(k * 4);
                        *gd = unpack_mxfp4_32_vbmi(wp0, *sg0.add(b), shift_tbl, sel_tbl, mask1e);
                        *ud = unpack_mxfp4_32_vbmi(wp0.add(16), *su0.add(b), shift_tbl, sel_tbl, mask1e);
                        *gd.add(1) = unpack_mxfp4_32_vbmi(wp1, *sg1.add(b), shift_tbl, sel_tbl, mask1e);
                        *ud.add(1) = unpack_mxfp4_32_vbmi(wp1.add(16), *su1.add(b), shift_tbl, sel_tbl, mask1e);
                        *gd.add(2) = unpack_mxfp4_32_vbmi(wp2, *sg2.add(b), shift_tbl, sel_tbl, mask1e);
                        *ud.add(2) = unpack_mxfp4_32_vbmi(wp2.add(16), *su2.add(b), shift_tbl, sel_tbl, mask1e);
                        *gd.add(3) = unpack_mxfp4_32_vbmi(wp3, *sg3.add(b), shift_tbl, sel_tbl, mask1e);
                        *ud.add(3) = unpack_mxfp4_32_vbmi(wp3.add(16), *su3.add(b), shift_tbl, sel_tbl, mask1e);
                    }
                    accum_4x_k_tile_all::<M>(wg_ptr, &xs, b0 * 32, k_len, &mut g_sums);
                    accum_4x_k_tile_all::<M>(wu_ptr, &xs, b0 * 32, k_len, &mut u_sums);
                    b0 += k_len;
                }

                let col0 = node_col_off + r;
                for t in 0..M {
                    let gv = _mm_loadu_ps(g_sums[t].as_ptr());
                    let uv = _mm_loadu_ps(u_sums[t].as_ptr());
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    apply_gated_act4_store_bf16(act, gv, uv, exec.mid_bf16.add(row_off));
                }
                r += 4;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let (sg_ptr, su_ptr) = if SCALE_2B {
                decode_ue8m0_s2b_vec_avx512(row_ptr, n_blocks, shard, sg_s[0].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row_ptr.add(s2b_vec_b), n_blocks, shard, su_s[0].as_mut_ptr());
                (sg_s[0].as_ptr(), su_s[0].as_ptr())
            } else {
                (row_ptr, row_ptr.add(n_blocks))
            };
            let w_ptr = row_ptr.add(gu_hdr_b);

            let mut ag = [_mm512_setzero_ps(); M];
            let mut au = [_mm512_setzero_ps(); M];

            for b in 0..n_blocks {
                let wp = w_ptr.add(b * 32);
                let c = b * 32;
                let wg = unpack_mxfp4_32_vbmi(wp, *sg_ptr.add(b), shift_tbl, sel_tbl, mask1e);
                for t in 0..M {
                    let xb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(xs[t].add(c) as *const __m512i),
                    );
                    ag[t] = _mm512_dpbf16_ps(ag[t], wg, xb);
                }
                let wu = unpack_mxfp4_32_vbmi(wp.add(16), *su_ptr.add(b), shift_tbl, sel_tbl, mask1e);
                for t in 0..M {
                    let xb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(xs[t].add(c) as *const __m512i),
                    );
                    au[t] = _mm512_dpbf16_ps(au[t], wu, xb);
                }
            }

            let col = node_col_off + r;
            for t in 0..M {
                let g = _mm512_reduce_add_ps(ag[t]);
                let u = _mm512_reduce_add_ps(au[t]);
                let dst = exec.mid_bf16.add((grp.row_base as usize + t) * i_total + col);
                *dst = f32_to_bf16(apply_gated_act(act, g, u));
            }
            r += 1;
        }
    }
}

/// L1D-unpacked `4 x TM` AVX-512 `vdpbf16ps` micro-kernel (`TM <= 6` -> `<= 24` ZMM accumulators,
/// 0 register spills, 2.4 FMAs per load). Accumulates 4 output rows x `TM` tokens across `k_len`
/// pre-unpacked 32-element BF16 weight blocks stored contiguously as `[k][4]` in L1D cache.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn accum_4x_k_tile<const TM: usize>(
    w_tile: *const __m512bh,
    xs_ptr: *const *const u16,
    c_base: usize,
    k_len: usize,
    sums_out: *mut [f32; 4],
) {
    unsafe {
        let mut a0 = [_mm512_setzero_ps(); TM];
        let mut a1 = [_mm512_setzero_ps(); TM];
        let mut a2 = [_mm512_setzero_ps(); TM];
        let mut a3 = [_mm512_setzero_ps(); TM];

        let mut x_ptrs = [ptr::null::<u16>(); TM];
        for t in 0..TM {
            x_ptrs[t] = (*xs_ptr.add(t)).add(c_base);
        }
        let mut k = 0usize;
        while k < k_len {
            let wp = w_tile.add(k * 4);
            let w0 = *wp;
            let w1 = *wp.add(1);
            let w2 = *wp.add(2);
            let w3 = *wp.add(3);
            let off = k * 32;
            for t in 0..TM {
                let xb = std::mem::transmute::<__m512i, __m512bh>(
                    _mm512_loadu_si512(x_ptrs[t].add(off) as *const __m512i),
                );
                a0[t] = _mm512_dpbf16_ps(a0[t], w0, xb);
                a1[t] = _mm512_dpbf16_ps(a1[t], w1, xb);
                a2[t] = _mm512_dpbf16_ps(a2[t], w2, xb);
                a3[t] = _mm512_dpbf16_ps(a3[t], w3, xb);
            }
            k += 1;
        }
        for t in 0..TM {
            let v = hsum4_ps(a0[t], a1[t], a2[t], a3[t]);
            let dst = (*sums_out.add(t)).as_mut_ptr();
            let prev = _mm_loadu_ps(dst);
            _mm_storeu_ps(dst, _mm_add_ps(prev, v));
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn accum_4x_k_tile_all<const M: usize>(
    w_tile: *const __m512bh,
    xs: &[*const u16; M],
    c_base: usize,
    k_len: usize,
    sums_out: &mut [[f32; 4]; M],
) {
    unsafe {
        let mut m0 = 0usize;
        while m0 + 6 <= M {
            accum_4x_k_tile::<6>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0));
            m0 += 6;
        }
        match M - m0 {
            0 => {}
            1 => accum_4x_k_tile::<1>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            2 => accum_4x_k_tile::<2>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            3 => accum_4x_k_tile::<3>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            4 => accum_4x_k_tile::<4>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            5 => accum_4x_k_tile::<5>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            _ => unreachable!(),
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn accum_4x_k_tile_slice(
    w_tile: *const __m512bh,
    xs: &[*const u16],
    c_base: usize,
    k_len: usize,
    sums_out: &mut [[f32; 4]],
) {
    unsafe {
        let m = xs.len();
        let mut m0 = 0usize;
        while m0 + 6 <= m {
            accum_4x_k_tile::<6>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0));
            m0 += 6;
        }
        match m - m0 {
            0 => {}
            1 => accum_4x_k_tile::<1>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            2 => accum_4x_k_tile::<2>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            3 => accum_4x_k_tile::<3>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            4 => accum_4x_k_tile::<4>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            5 => accum_4x_k_tile::<5>(w_tile, xs.as_ptr().add(m0), c_base, k_len, sums_out.as_mut_ptr().add(m0)),
            _ => unreachable!(),
        }
    }
}

/// Phase B kernel: Down projection using 4-instruction AVX-512 VBMI unpack + `_mm512_dpbf16_ps`
/// (`R=4` up to `M<=4`, L1D-unpacked `4x6` GEMM for `M>=5`, 0 register spills).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_down_tile<const M: usize, const SCALE_2B: bool, const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
) {
    unsafe {
        let i_total = exec.geom.inter;
        let n_blocks = i_total / 32;
        let dn_hdr_b = if SCALE_2B {
            ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(i_total)
        } else {
            n_blocks
        };
        let row_bytes = if SCALE_2B {
            ExpertFormat::Mxfp4Scale2b.down_row_bytes(i_total)
        } else {
            exec.geom.down_row_bytes()
        };
        let shard = &exec.shards[node];
        let base_ptr = shard.down_ptr(grp.expert_id as usize);
        let shift_tbl = _mm512_set1_epi64(0x0b0b_0707_0303_3f3f_i64);
        let sel_tbl = _mm512_set1_epi16(0x0100);
        let mask1e = _mm512_set1_epi8(0x1E);

        let mut mids: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            mids[t] = exec.mid_bf16.add((grp.row_base as usize + t) * i_total);
        }
        let mut sd_s = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 4];

        let mut r = r0;
        if M <= 4 {
            while r + 4 <= r1 {
                let r_p0 = base_ptr.add(r * row_bytes);
                let r_p1 = r_p0.add(row_bytes);
                let r_p2 = r_p1.add(row_bytes);
                let r_p3 = r_p2.add(row_bytes);
                let (row0, row1, row2, row3) = if SCALE_2B {
                    decode_ue8m0_s2b_vec_avx512(r_p0, n_blocks, shard, sd_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(r_p1, n_blocks, shard, sd_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(r_p2, n_blocks, shard, sd_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(r_p3, n_blocks, shard, sd_s[3].as_mut_ptr());
                    (sd_s[0].as_ptr(), sd_s[1].as_ptr(), sd_s[2].as_ptr(), sd_s[3].as_ptr())
                } else {
                    (r_p0, r_p1, r_p2, r_p3)
                };
                let w0 = r_p0.add(dn_hdr_b);
                let w1 = r_p1.add(dn_hdr_b);
                let w2 = r_p2.add(dn_hdr_b);
                let w3 = r_p3.add(dn_hdr_b);

                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];
                let mut a2 = [_mm512_setzero_ps(); M];
                let mut a3 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    if USE_NTA && (b & 3) == 0 {
                        let p_off = b * 16;
                        prefetch_nta_cl(w0.wrapping_add(p_off), 192);
                        prefetch_nta_cl(w1.wrapping_add(p_off), 192);
                        prefetch_nta_cl(w2.wrapping_add(p_off), 192);
                        prefetch_nta_cl(w3.wrapping_add(p_off), 192);
                    }
                    let mut mv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        mv[t] = _mm512_loadu_si512(mids[t].add(c) as *const __m512i);
                    }
                    let wd0 = unpack_mxfp4_32_vbmi(w0.add(b * 16), *row0.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a0[t] = _mm512_dpbf16_ps(a0[t], wd0, std::mem::transmute::<__m512i, __m512bh>(mv[t]));
                    }
                    let wd1 = unpack_mxfp4_32_vbmi(w1.add(b * 16), *row1.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a1[t] = _mm512_dpbf16_ps(a1[t], wd1, std::mem::transmute::<__m512i, __m512bh>(mv[t]));
                    }
                    let wd2 = unpack_mxfp4_32_vbmi(w2.add(b * 16), *row2.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a2[t] = _mm512_dpbf16_ps(a2[t], wd2, std::mem::transmute::<__m512i, __m512bh>(mv[t]));
                    }
                    let wd3 = unpack_mxfp4_32_vbmi(w3.add(b * 16), *row3.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a3[t] = _mm512_dpbf16_ps(a3[t], wd3, std::mem::transmute::<__m512i, __m512bh>(mv[t]));
                    }
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = _mm_set1_ps(grp.weights[t]);
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    let sums = hsum4_ps(a0[t], a1[t], a2[t], a3[t]);
                    let prev = _mm_loadu_ps(base_out);
                    _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
                }
                r += 4;
            }
        } else {
            // Wide-M (5..=12): L1D-unpacked 4x6 AVX-512 vdpbf16ps Down GEMM (0 register spills,
            // 1.0x MXFP4/s2b unpack across all M tokens, vectorized 4-wide `_mm_fmadd_ps` store).
            const K_TILE: usize = 36; // 36 * 4 * 64B = 9 KiB <= 32 KiB L1D (exact 2 tiles for inter=2304!)
            let mut wd_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
            let wd_ptr = wd_tile.as_mut_ptr() as *mut __m512bh;

            while r + 4 <= r1 {
                let r_p0 = base_ptr.add(r * row_bytes);
                let r_p1 = r_p0.add(row_bytes);
                let r_p2 = r_p1.add(row_bytes);
                let r_p3 = r_p2.add(row_bytes);
                let (row0, row1, row2, row3) = if SCALE_2B {
                    decode_ue8m0_s2b_vec_avx512(r_p0, n_blocks, shard, sd_s[0].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(r_p1, n_blocks, shard, sd_s[1].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(r_p2, n_blocks, shard, sd_s[2].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(r_p3, n_blocks, shard, sd_s[3].as_mut_ptr());
                    (sd_s[0].as_ptr(), sd_s[1].as_ptr(), sd_s[2].as_ptr(), sd_s[3].as_ptr())
                } else {
                    (r_p0, r_p1, r_p2, r_p3)
                };
                let w0 = r_p0.add(dn_hdr_b);
                let w1 = r_p1.add(dn_hdr_b);
                let w2 = r_p2.add(dn_hdr_b);
                let w3 = r_p3.add(dn_hdr_b);

                let mut d_sums = [[0.0f32; 4]; M];
                let mut b0 = 0usize;
                while b0 < n_blocks {
                    let k_len = (n_blocks - b0).min(K_TILE);
                    for k in 0..k_len {
                        let b = b0 + k;
                        let off = b * 16;
                        if USE_NTA && (b & 3) == 0 {
                            prefetch_nta_cl(w0.wrapping_add(off), 192);
                            prefetch_nta_cl(w1.wrapping_add(off), 192);
                            prefetch_nta_cl(w2.wrapping_add(off), 192);
                            prefetch_nta_cl(w3.wrapping_add(off), 192);
                        }
                        let dst = wd_ptr.add(k * 4);
                        *dst = unpack_mxfp4_32_vbmi(w0.add(off), *row0.add(b), shift_tbl, sel_tbl, mask1e);
                        *dst.add(1) = unpack_mxfp4_32_vbmi(w1.add(off), *row1.add(b), shift_tbl, sel_tbl, mask1e);
                        *dst.add(2) = unpack_mxfp4_32_vbmi(w2.add(off), *row2.add(b), shift_tbl, sel_tbl, mask1e);
                        *dst.add(3) = unpack_mxfp4_32_vbmi(w3.add(off), *row3.add(b), shift_tbl, sel_tbl, mask1e);
                    }
                    accum_4x_k_tile_all::<M>(wd_ptr, &mids, b0 * 32, k_len, &mut d_sums);
                    b0 += k_len;
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = _mm_set1_ps(grp.weights[t]);
                    let sums = _mm_loadu_ps(d_sums[t].as_ptr());
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    let prev = _mm_loadu_ps(base_out);
                    _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
                }
                r += 4;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let sd_ptr = if SCALE_2B {
                decode_ue8m0_s2b_vec_avx512(row_ptr, n_blocks, shard, sd_s[0].as_mut_ptr());
                sd_s[0].as_ptr()
            } else {
                row_ptr
            };
            let w_ptr = row_ptr.add(dn_hdr_b);

            let mut acc = [_mm512_setzero_ps(); M];
            for b in 0..n_blocks {
                let wd = unpack_mxfp4_32_vbmi(w_ptr.add(b * 16), *sd_ptr.add(b), shift_tbl, sel_tbl, mask1e);
                let c = b * 32;
                for t in 0..M {
                    let mb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(mids[t].add(c) as *const __m512i),
                    );
                    acc[t] = _mm512_dpbf16_ps(acc[t], wd, mb);
                }
            }

            let out_col = out_col_base + (r - r0);
            for t in 0..M {
                let val = _mm512_reduce_add_ps(acc[t]) * grp.weights[t];
                let cell = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                *cell += val;
            }
            r += 1;
        }
    }
}

/// Phase A kernel for `ExpertFormat::Nvfp4Block16` / `Nvfp4B12xBlock16`:
/// Pure 256-bit YMM Block-16 VBMI unpack (`vpbroadcastq ymm` + in-lane `vpermb ymm` + `vdpbf16ps ymm`)
/// eliminating all 512-bit cross-lane shuffle stalls (`vpermq`/`vinserti64x4`/`vpermb zmm`) on AMD Zen 4!
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_gate_up_tile_nvfp4<const M: usize, const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let n_blocks32 = h / 32;
        let s_stride = h / 16;
        let row_bytes = ExpertFormat::Nvfp4Block16.gate_up_row_bytes(h);
        let shard = &exec.shards[node];
        let node_col_off = shard.inter_col_offset;
        let eid = grp.expert_id as usize;
        let meta = shard.nvfp4_meta(eid);
        let scale_g = meta.scale_gu;
        let scale_u = meta.effective_scale_up();
        let base_ptr = shard.gate_up_ptr(eid);
        let shift_tbl = _mm256_load_si256(VBMI_SHIFT.0.as_ptr() as *const __m256i);
        let sel_tbl = _mm256_load_si256(VBMI_SELECT.0.as_ptr() as *const __m256i);
        let mask1e = _mm256_set1_epi8(0x1E);
        let act = exec.geom.act;

        let x_ext = exec.x_bf16_ext.load(Ordering::Relaxed) as *const u16;
        let x_base = if x_ext.is_null() { exec.x_bf16 as *const u16 } else { x_ext };
        let mut xs: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            xs[t] = x_base.add((grp.tokens[t] as usize) * h);
        }

        let mut r = r0;
        if M == 1 {
            // R=2 lo-then-hi YMM Gate/Up: cuts concurrent hardware streams per SMT physical core from 24 -> 12
            let x0 = xs[0];
            let s_vec = _mm_setr_ps(scale_g, scale_g, scale_u, scale_u);
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(2 * s_stride);
                let w1 = row1.add(2 * s_stride);

                let mut ag0 = _mm256_setzero_ps();
                let mut au0 = _mm256_setzero_ps();
                let mut ag1 = _mm256_setzero_ps();
                let mut au1 = _mm256_setzero_ps();

                for b in 0..n_blocks32 {
                    let c = b * 32;
                    let sb = b * 2;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                    }
                    let xb_lo = std::mem::transmute::<__m256i, __m256bh>(
                        _mm256_loadu_si256(x0.add(c) as *const __m256i),
                    );
                    let xb_hi = std::mem::transmute::<__m256i, __m256bh>(
                        _mm256_loadu_si256(x0.add(c + 16) as *const __m256i),
                    );

                    ag0 = _mm256_dpbf16_ps(ag0, unpack_nvfp4_16_vbmi_ymm(w0.add(c), *row0.add(sb), shift_tbl, sel_tbl, mask1e), xb_lo);
                    au0 = _mm256_dpbf16_ps(au0, unpack_nvfp4_16_vbmi_ymm(w0.add(c + 16), *row0.add(s_stride + sb), shift_tbl, sel_tbl, mask1e), xb_lo);
                    ag1 = _mm256_dpbf16_ps(ag1, unpack_nvfp4_16_vbmi_ymm(w1.add(c), *row1.add(sb), shift_tbl, sel_tbl, mask1e), xb_lo);
                    au1 = _mm256_dpbf16_ps(au1, unpack_nvfp4_16_vbmi_ymm(w1.add(c + 16), *row1.add(s_stride + sb), shift_tbl, sel_tbl, mask1e), xb_lo);

                    ag0 = _mm256_dpbf16_ps(ag0, unpack_nvfp4_16_vbmi_ymm(w0.add(c + 8), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e), xb_hi);
                    au0 = _mm256_dpbf16_ps(au0, unpack_nvfp4_16_vbmi_ymm(w0.add(c + 24), *row0.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e), xb_hi);
                    ag1 = _mm256_dpbf16_ps(ag1, unpack_nvfp4_16_vbmi_ymm(w1.add(c + 8), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e), xb_hi);
                    au1 = _mm256_dpbf16_ps(au1, unpack_nvfp4_16_vbmi_ymm(w1.add(c + 24), *row1.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e), xb_hi);
                }

                let col0 = node_col_off + r;
                let gu = _mm_mul_ps(hsum4_ps_ymm(ag0, ag1, au0, au1), s_vec);
                let row_off = (grp.row_base as usize) * i_total + col0;
                apply_gated_act2_store_bf16(act, gu, exec.mid_bf16.add(row_off));
                r += 2;
            }
        } else if M == 2 {
            // R=4 unrolled YMM Gate/Up for M=2: 16 YMM acc + 2 xb + 3 const + 3 tmp = 24 YMM (0 spills! +6% vs R=2)
            let x0 = xs[0];
            let x1 = xs[1];
            let sg_vec = _mm_set1_ps(scale_g);
            let su_vec = _mm_set1_ps(scale_u);
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(2 * s_stride);
                let w1 = row1.add(2 * s_stride);
                let w2 = row2.add(2 * s_stride);
                let w3 = row3.add(2 * s_stride);

                let mut ag0_0 = _mm256_setzero_ps();
                let mut au0_0 = _mm256_setzero_ps();
                let mut ag0_1 = _mm256_setzero_ps();
                let mut au0_1 = _mm256_setzero_ps();
                let mut ag1_0 = _mm256_setzero_ps();
                let mut au1_0 = _mm256_setzero_ps();
                let mut ag1_1 = _mm256_setzero_ps();
                let mut au1_1 = _mm256_setzero_ps();
                let mut ag2_0 = _mm256_setzero_ps();
                let mut au2_0 = _mm256_setzero_ps();
                let mut ag2_1 = _mm256_setzero_ps();
                let mut au2_1 = _mm256_setzero_ps();
                let mut ag3_0 = _mm256_setzero_ps();
                let mut au3_0 = _mm256_setzero_ps();
                let mut ag3_1 = _mm256_setzero_ps();
                let mut au3_1 = _mm256_setzero_ps();

                for b in 0..n_blocks32 {
                    let c = b * 32;
                    let sb = b * 2;
                    let xb0_lo = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x0.add(c) as *const __m256i));
                    let xb1_lo = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x1.add(c) as *const __m256i));

                    let wg0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c), *row0.add(sb), shift_tbl, sel_tbl, mask1e);
                    ag0_0 = _mm256_dpbf16_ps(ag0_0, wg0, xb0_lo);
                    ag0_1 = _mm256_dpbf16_ps(ag0_1, wg0, xb1_lo);
                    let wu0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c + 16), *row0.add(s_stride + sb), shift_tbl, sel_tbl, mask1e);
                    au0_0 = _mm256_dpbf16_ps(au0_0, wu0, xb0_lo);
                    au0_1 = _mm256_dpbf16_ps(au0_1, wu0, xb1_lo);

                    let wg1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c), *row1.add(sb), shift_tbl, sel_tbl, mask1e);
                    ag1_0 = _mm256_dpbf16_ps(ag1_0, wg1, xb0_lo);
                    ag1_1 = _mm256_dpbf16_ps(ag1_1, wg1, xb1_lo);
                    let wu1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c + 16), *row1.add(s_stride + sb), shift_tbl, sel_tbl, mask1e);
                    au1_0 = _mm256_dpbf16_ps(au1_0, wu1, xb0_lo);
                    au1_1 = _mm256_dpbf16_ps(au1_1, wu1, xb1_lo);

                    let wg2 = unpack_nvfp4_16_vbmi_ymm(w2.add(c), *row2.add(sb), shift_tbl, sel_tbl, mask1e);
                    ag2_0 = _mm256_dpbf16_ps(ag2_0, wg2, xb0_lo);
                    ag2_1 = _mm256_dpbf16_ps(ag2_1, wg2, xb1_lo);
                    let wu2 = unpack_nvfp4_16_vbmi_ymm(w2.add(c + 16), *row2.add(s_stride + sb), shift_tbl, sel_tbl, mask1e);
                    au2_0 = _mm256_dpbf16_ps(au2_0, wu2, xb0_lo);
                    au2_1 = _mm256_dpbf16_ps(au2_1, wu2, xb1_lo);

                    let wg3 = unpack_nvfp4_16_vbmi_ymm(w3.add(c), *row3.add(sb), shift_tbl, sel_tbl, mask1e);
                    ag3_0 = _mm256_dpbf16_ps(ag3_0, wg3, xb0_lo);
                    ag3_1 = _mm256_dpbf16_ps(ag3_1, wg3, xb1_lo);
                    let wu3 = unpack_nvfp4_16_vbmi_ymm(w3.add(c + 16), *row3.add(s_stride + sb), shift_tbl, sel_tbl, mask1e);
                    au3_0 = _mm256_dpbf16_ps(au3_0, wu3, xb0_lo);
                    au3_1 = _mm256_dpbf16_ps(au3_1, wu3, xb1_lo);

                    let xb0_hi = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x0.add(c + 16) as *const __m256i));
                    let xb1_hi = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(x1.add(c + 16) as *const __m256i));

                    let wg0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c + 8), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    ag0_0 = _mm256_dpbf16_ps(ag0_0, wg0, xb0_hi);
                    ag0_1 = _mm256_dpbf16_ps(ag0_1, wg0, xb1_hi);
                    let wu0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c + 24), *row0.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    au0_0 = _mm256_dpbf16_ps(au0_0, wu0, xb0_hi);
                    au0_1 = _mm256_dpbf16_ps(au0_1, wu0, xb1_hi);

                    let wg1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c + 8), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    ag1_0 = _mm256_dpbf16_ps(ag1_0, wg1, xb0_hi);
                    ag1_1 = _mm256_dpbf16_ps(ag1_1, wg1, xb1_hi);
                    let wu1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c + 24), *row1.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    au1_0 = _mm256_dpbf16_ps(au1_0, wu1, xb0_hi);
                    au1_1 = _mm256_dpbf16_ps(au1_1, wu1, xb1_hi);

                    let wg2 = unpack_nvfp4_16_vbmi_ymm(w2.add(c + 8), *row2.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    ag2_0 = _mm256_dpbf16_ps(ag2_0, wg2, xb0_hi);
                    ag2_1 = _mm256_dpbf16_ps(ag2_1, wg2, xb1_hi);
                    let wu2 = unpack_nvfp4_16_vbmi_ymm(w2.add(c + 24), *row2.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    au2_0 = _mm256_dpbf16_ps(au2_0, wu2, xb0_hi);
                    au2_1 = _mm256_dpbf16_ps(au2_1, wu2, xb1_hi);

                    let wg3 = unpack_nvfp4_16_vbmi_ymm(w3.add(c + 8), *row3.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    ag3_0 = _mm256_dpbf16_ps(ag3_0, wg3, xb0_hi);
                    ag3_1 = _mm256_dpbf16_ps(ag3_1, wg3, xb1_hi);
                    let wu3 = unpack_nvfp4_16_vbmi_ymm(w3.add(c + 24), *row3.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    au3_0 = _mm256_dpbf16_ps(au3_0, wu3, xb0_hi);
                    au3_1 = _mm256_dpbf16_ps(au3_1, wu3, xb1_hi);
                }

                let col0 = node_col_off + r;
                let gv0 = _mm_mul_ps(hsum4_ps_ymm(ag0_0, ag1_0, ag2_0, ag3_0), sg_vec);
                let uv0 = _mm_mul_ps(hsum4_ps_ymm(au0_0, au1_0, au2_0, au3_0), su_vec);
                let gv1 = _mm_mul_ps(hsum4_ps_ymm(ag0_1, ag1_1, ag2_1, ag3_1), sg_vec);
                let uv1 = _mm_mul_ps(hsum4_ps_ymm(au0_1, au1_1, au2_1, au3_1), su_vec);
                let off0 = (grp.row_base as usize) * i_total + col0;
                let off1 = (grp.row_base as usize + 1) * i_total + col0;
                apply_gated_act4_store_bf16(act, gv0, uv0, exec.mid_bf16.add(off0));
                apply_gated_act4_store_bf16(act, gv1, uv1, exec.mid_bf16.add(off1));
                r += 4;
            }
        } else if M <= 4 {
            // R=2 unrolled YMM Gate/Up for M=3..4: <=16 YMM acc + <=4 xv + 3 const + 3 tmp <= 26 YMM (0 spills!)
            let s_vec = _mm_setr_ps(scale_g, scale_g, scale_u, scale_u);
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(2 * s_stride);
                let w1 = row1.add(2 * s_stride);

                let mut ag0 = [_mm256_setzero_ps(); M];
                let mut au0 = [_mm256_setzero_ps(); M];
                let mut ag1 = [_mm256_setzero_ps(); M];
                let mut au1 = [_mm256_setzero_ps(); M];

                for b in 0..n_blocks32 {
                    let c = b * 32;
                    let sb = b * 2;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                    }
                    let mut xv = [_mm256_setzero_si256(); M];
                    for t in 0..M {
                        xv[t] = _mm256_loadu_si256(xs[t].add(c) as *const __m256i);
                    }
                    let wg0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c), *row0.add(sb), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        ag0[t] = _mm256_dpbf16_ps(ag0[t], wg0, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                    let wu0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c + 16), *row0.add(s_stride + sb), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        au0[t] = _mm256_dpbf16_ps(au0[t], wu0, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                    let wg1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c), *row1.add(sb), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        ag1[t] = _mm256_dpbf16_ps(ag1[t], wg1, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                    let wu1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c + 16), *row1.add(s_stride + sb), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        au1[t] = _mm256_dpbf16_ps(au1[t], wu1, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }

                    for t in 0..M {
                        xv[t] = _mm256_loadu_si256(xs[t].add(c + 16) as *const __m256i);
                    }
                    let wg0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c + 8), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        ag0[t] = _mm256_dpbf16_ps(ag0[t], wg0, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                    let wu0 = unpack_nvfp4_16_vbmi_ymm(w0.add(c + 24), *row0.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        au0[t] = _mm256_dpbf16_ps(au0[t], wu0, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                    let wg1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c + 8), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        ag1[t] = _mm256_dpbf16_ps(ag1[t], wg1, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                    let wu1 = unpack_nvfp4_16_vbmi_ymm(w1.add(c + 24), *row1.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        au1[t] = _mm256_dpbf16_ps(au1[t], wu1, std::mem::transmute::<__m256i, __m256bh>(xv[t]));
                    }
                }

                let col0 = node_col_off + r;
                for t in 0..M {
                    let gu = _mm_mul_ps(hsum4_ps_ymm(ag0[t], ag1[t], au0[t], au1[t]), s_vec);
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    apply_gated_act2_store_bf16(act, gu, exec.mid_bf16.add(row_off));
                }
                r += 2;
            }
        } else {
            // Wide-M (5..=12): L1D-unpacked 4x6 AVX-512 ZMM vdpbf16ps GEMM (0 register spills, 1.0x NVFP4 unpack!)
            const K_TILE: usize = 32; // 32 * 4 * 64B = 8 KiB <= 32 KiB L1D
            let mut wg_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
            let mut wu_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
            let wg_ptr = wg_tile.as_mut_ptr() as *mut __m512bh;
            let wu_ptr = wu_tile.as_mut_ptr() as *mut __m512bh;
            let sg_vec = _mm_set1_ps(scale_g);
            let su_vec = _mm_set1_ps(scale_u);

            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(2 * s_stride);
                let w1 = row1.add(2 * s_stride);
                let w2 = row2.add(2 * s_stride);
                let w3 = row3.add(2 * s_stride);

                let mut g_sums = [[0.0f32; 4]; M];
                let mut u_sums = [[0.0f32; 4]; M];
                let mut b0 = 0usize;
                while b0 < n_blocks32 {
                    let k_len = (n_blocks32 - b0).min(K_TILE);
                    for k in 0..k_len {
                        let b = b0 + k;
                        let c = b * 32;
                        let sb = b * 2;
                        if USE_NTA && (b & 1) == 0 {
                            prefetch_nta_cl(w0.wrapping_add(c), 256);
                            prefetch_nta_cl(w1.wrapping_add(c), 256);
                            prefetch_nta_cl(w2.wrapping_add(c), 256);
                            prefetch_nta_cl(w3.wrapping_add(c), 256);
                        }
                        let gd = wg_ptr.add(k * 4);
                        let ud = wu_ptr.add(k * 4);
                        *gd = unpack_nvfp4_32_vbmi_zmm(w0.add(c), *row0.add(sb), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *ud = unpack_nvfp4_32_vbmi_zmm(w0.add(c + 16), *row0.add(s_stride + sb), *row0.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                        *gd.add(1) = unpack_nvfp4_32_vbmi_zmm(w1.add(c), *row1.add(sb), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *ud.add(1) = unpack_nvfp4_32_vbmi_zmm(w1.add(c + 16), *row1.add(s_stride + sb), *row1.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                        *gd.add(2) = unpack_nvfp4_32_vbmi_zmm(w2.add(c), *row2.add(sb), *row2.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *ud.add(2) = unpack_nvfp4_32_vbmi_zmm(w2.add(c + 16), *row2.add(s_stride + sb), *row2.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                        *gd.add(3) = unpack_nvfp4_32_vbmi_zmm(w3.add(c), *row3.add(sb), *row3.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *ud.add(3) = unpack_nvfp4_32_vbmi_zmm(w3.add(c + 16), *row3.add(s_stride + sb), *row3.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    }
                    accum_4x_k_tile_all::<M>(wg_ptr, &xs, b0 * 32, k_len, &mut g_sums);
                    accum_4x_k_tile_all::<M>(wu_ptr, &xs, b0 * 32, k_len, &mut u_sums);
                    b0 += k_len;
                }

                let col0 = node_col_off + r;
                for t in 0..M {
                    let gv = _mm_mul_ps(_mm_loadu_ps(g_sums[t].as_ptr()), sg_vec);
                    let uv = _mm_mul_ps(_mm_loadu_ps(u_sums[t].as_ptr()), su_vec);
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    apply_gated_act4_store_bf16(act, gv, uv, exec.mid_bf16.add(row_off));
                }
                r += 4;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let sg_ptr = row_ptr;
            let su_ptr = row_ptr.add(s_stride);
            let w_ptr = row_ptr.add(2 * s_stride);
            let mut ag = [_mm256_setzero_ps(); M];
            let mut au = [_mm256_setzero_ps(); M];

            for b in 0..n_blocks32 {
                let c = b * 32;
                let sb = b * 2;
                let wg0 = unpack_nvfp4_16_vbmi_ymm(w_ptr.add(c), *sg_ptr.add(sb), shift_tbl, sel_tbl, mask1e);
                let wu0 = unpack_nvfp4_16_vbmi_ymm(w_ptr.add(c + 16), *su_ptr.add(sb), shift_tbl, sel_tbl, mask1e);
                for t in 0..M {
                    let xb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(xs[t].add(c) as *const __m256i));
                    ag[t] = _mm256_dpbf16_ps(ag[t], wg0, xb);
                    au[t] = _mm256_dpbf16_ps(au[t], wu0, xb);
                }
                let wg1 = unpack_nvfp4_16_vbmi_ymm(w_ptr.add(c + 8), *sg_ptr.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                let wu1 = unpack_nvfp4_16_vbmi_ymm(w_ptr.add(c + 24), *su_ptr.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                for t in 0..M {
                    let xb = std::mem::transmute::<__m256i, __m256bh>(_mm256_loadu_si256(xs[t].add(c + 16) as *const __m256i));
                    ag[t] = _mm256_dpbf16_ps(ag[t], wg1, xb);
                    au[t] = _mm256_dpbf16_ps(au[t], wu1, xb);
                }
            }

            let col = node_col_off + r;
            for t in 0..M {
                let g = hsum1_ps_ymm(ag[t]) * scale_g;
                let u = hsum1_ps_ymm(au[t]) * scale_u;
                *exec.mid_bf16.add((grp.row_base as usize + t) * i_total + col) =
                    f32_to_bf16(apply_gated_act(act, g, u));
            }
            r += 1;
        }
    }
}

/// Phase B kernel for `ExpertFormat::Nvfp4Block16` / `Nvfp4B12xBlock16`:
/// Pure 256-bit YMM Block-16 VBMI unpack (`vpbroadcastq ymm` + in-lane `vpermb ymm` + `vdpbf16ps ymm`).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_down_tile_nvfp4<const M: usize, const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
) {
    unsafe {
        let i_total = exec.geom.inter;
        let n_blocks16 = i_total / 16;
        let s_stride = n_blocks16;
        let row_bytes = ExpertFormat::Nvfp4Block16.down_row_bytes(i_total);
        let shard = &exec.shards[node];
        let eid = grp.expert_id as usize;
        let scale_dn = shard.nvfp4_meta(eid).scale_dn;
        let base_ptr = shard.down_ptr(eid);
        let shift_tbl = _mm256_load_si256(VBMI_SHIFT.0.as_ptr() as *const __m256i);
        let sel_tbl = _mm256_load_si256(VBMI_SELECT.0.as_ptr() as *const __m256i);
        let mask1e = _mm256_set1_epi8(0x1E);

        let mut mids: [*const u16; M] = [ptr::null(); M];
        let mut eff_weights = [0.0f32; M];
        for t in 0..M {
            mids[t] = exec.mid_bf16.add((grp.row_base as usize + t) * i_total);
            eff_weights[t] = grp.weights[t] * scale_dn;
        }

        let mut r = r0;
        if M <= 4 {
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(s_stride);
                let w1 = row1.add(s_stride);
                let w2 = row2.add(s_stride);
                let w3 = row3.add(s_stride);

                let mut a0 = [_mm256_setzero_ps(); M];
                let mut a1 = [_mm256_setzero_ps(); M];
                let mut a2 = [_mm256_setzero_ps(); M];
                let mut a3 = [_mm256_setzero_ps(); M];

                for b in 0..n_blocks16 {
                    let c = b * 16;
                    let wo = b * 8;
                    if USE_NTA && (b & 7) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(wo), 192);
                        prefetch_nta_cl(w1.wrapping_add(wo), 192);
                        prefetch_nta_cl(w2.wrapping_add(wo), 192);
                        prefetch_nta_cl(w3.wrapping_add(wo), 192);
                    }
                    let mut mv = [_mm256_setzero_si256(); M];
                    for t in 0..M {
                        mv[t] = _mm256_loadu_si256(mids[t].add(c) as *const __m256i);
                    }
                    let wd0 = unpack_nvfp4_16_vbmi_ymm(w0.add(wo), *row0.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a0[t] = _mm256_dpbf16_ps(a0[t], wd0, std::mem::transmute::<__m256i, __m256bh>(mv[t]));
                    }
                    let wd1 = unpack_nvfp4_16_vbmi_ymm(w1.add(wo), *row1.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a1[t] = _mm256_dpbf16_ps(a1[t], wd1, std::mem::transmute::<__m256i, __m256bh>(mv[t]));
                    }
                    let wd2 = unpack_nvfp4_16_vbmi_ymm(w2.add(wo), *row2.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a2[t] = _mm256_dpbf16_ps(a2[t], wd2, std::mem::transmute::<__m256i, __m256bh>(mv[t]));
                    }
                    let wd3 = unpack_nvfp4_16_vbmi_ymm(w3.add(wo), *row3.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a3[t] = _mm256_dpbf16_ps(a3[t], wd3, std::mem::transmute::<__m256i, __m256bh>(mv[t]));
                    }
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = _mm_set1_ps(eff_weights[t]);
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    let sums = hsum4_ps_ymm(a0[t], a1[t], a2[t], a3[t]);
                    let prev = _mm_loadu_ps(base_out);
                    _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
                }
                r += 4;
            }
        } else if (i_total % 32) == 0 {
            // Wide-M (5..=12): L1D-unpacked 4x6 AVX-512 ZMM vdpbf16ps GEMM (0 register spills, 1.0x NVFP4 unpack!)
            const K_TILE: usize = 32; // 32 * 4 * 64B = 8 KiB <= 32 KiB L1D (exact 2 tiles for inter=2048!)
            let n_blocks32 = i_total / 32;
            let mut wd_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
            let wd_ptr = wd_tile.as_mut_ptr() as *mut __m512bh;

            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(s_stride);
                let w1 = row1.add(s_stride);
                let w2 = row2.add(s_stride);
                let w3 = row3.add(s_stride);

                let mut d_sums = [[0.0f32; 4]; M];
                let mut b0 = 0usize;
                while b0 < n_blocks32 {
                    let k_len = (n_blocks32 - b0).min(K_TILE);
                    for k in 0..k_len {
                        let b = b0 + k;
                        let wo = b * 16;
                        let sb = b * 2;
                        if USE_NTA && (b & 3) == 0 {
                            prefetch_nta_cl(w0.wrapping_add(wo), 192);
                            prefetch_nta_cl(w1.wrapping_add(wo), 192);
                            prefetch_nta_cl(w2.wrapping_add(wo), 192);
                            prefetch_nta_cl(w3.wrapping_add(wo), 192);
                        }
                        let dst = wd_ptr.add(k * 4);
                        *dst = unpack_nvfp4_32_vbmi_zmm(w0.add(wo), *row0.add(sb), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *dst.add(1) = unpack_nvfp4_32_vbmi_zmm(w1.add(wo), *row1.add(sb), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *dst.add(2) = unpack_nvfp4_32_vbmi_zmm(w2.add(wo), *row2.add(sb), *row2.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                        *dst.add(3) = unpack_nvfp4_32_vbmi_zmm(w3.add(wo), *row3.add(sb), *row3.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    }
                    accum_4x_k_tile_all::<M>(wd_ptr, &mids, b0 * 32, k_len, &mut d_sums);
                    b0 += k_len;
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = _mm_set1_ps(eff_weights[t]);
                    let sums = _mm_loadu_ps(d_sums[t].as_ptr());
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    let prev = _mm_loadu_ps(base_out);
                    _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
                }
                r += 4;
            }
        } else if M <= 6 {
            // R=2 unrolled YMM Down for M=5..6 (fallback when inter % 32 != 0)
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(s_stride);
                let w1 = row1.add(s_stride);

                let mut a0 = [_mm256_setzero_ps(); M];
                let mut a1 = [_mm256_setzero_ps(); M];

                for b in 0..n_blocks16 {
                    let c = b * 16;
                    let wo = b * 8;
                    let mut mv = [_mm256_setzero_si256(); M];
                    for t in 0..M {
                        mv[t] = _mm256_loadu_si256(mids[t].add(c) as *const __m256i);
                    }
                    let wd0 = unpack_nvfp4_16_vbmi_ymm(w0.add(wo), *row0.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a0[t] = _mm256_dpbf16_ps(a0[t], wd0, std::mem::transmute::<__m256i, __m256bh>(mv[t]));
                    }
                    let wd1 = unpack_nvfp4_16_vbmi_ymm(w1.add(wo), *row1.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        a1[t] = _mm256_dpbf16_ps(a1[t], wd1, std::mem::transmute::<__m256i, __m256bh>(mv[t]));
                    }
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = eff_weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    *base_out += hsum1_ps_ymm(a0[t]) * wt;
                    *base_out.add(1) += hsum1_ps_ymm(a1[t]) * wt;
                }
                r += 2;
            }
        } else if M <= 8 {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(s_stride);
                let w1 = row1.add(s_stride);

                let mut a0 = [_mm256_setzero_ps(); M];
                let mut a1 = [_mm256_setzero_ps(); M];

                for b in 0..n_blocks16 {
                    let c = b * 16;
                    let wo = b * 8;
                    let wd0 = unpack_nvfp4_16_vbmi_ymm(w0.add(wo), *row0.add(b), shift_tbl, sel_tbl, mask1e);
                    let wd1 = unpack_nvfp4_16_vbmi_ymm(w1.add(wo), *row1.add(b), shift_tbl, sel_tbl, mask1e);
                    for t in 0..M {
                        let mb = std::mem::transmute::<__m256i, __m256bh>(
                            _mm256_loadu_si256(mids[t].add(c) as *const __m256i),
                        );
                        a0[t] = _mm256_dpbf16_ps(a0[t], wd0, mb);
                        a1[t] = _mm256_dpbf16_ps(a1[t], wd1, mb);
                    }
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = eff_weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    *base_out += hsum1_ps_ymm(a0[t]) * wt;
                    *base_out.add(1) += hsum1_ps_ymm(a1[t]) * wt;
                }
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let w_ptr = row_ptr.add(s_stride);
            let mut acc = [_mm256_setzero_ps(); M];
            for b in 0..n_blocks16 {
                let c = b * 16;
                let wo = b * 8;
                let wd = unpack_nvfp4_16_vbmi_ymm(w_ptr.add(wo), *row_ptr.add(b), shift_tbl, sel_tbl, mask1e);
                for t in 0..M {
                    let mb = std::mem::transmute::<__m256i, __m256bh>(
                        _mm256_loadu_si256(mids[t].add(c) as *const __m256i),
                    );
                    acc[t] = _mm256_dpbf16_ps(acc[t], wd, mb);
                }
            }
            let out_col = out_col_base + (r - r0);
            for t in 0..M {
                let val = hsum1_ps_ymm(acc[t]) * eff_weights[t];
                *out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col) += val;
            }
            r += 1;
        }
    }
}

/// Phase A kernel for `ExpertFormat::Mxfp8Block32` (9-instruction VBMI E4M3FN+UE8M0 unpack + `vdpbf16ps`).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_gate_up_tile_mxfp8<const M: usize>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let n_blocks = h / 32;
        let row_bytes = ExpertFormat::Mxfp8Block32.gate_up_row_bytes(h);
        let shard = &exec.shards[node];
        let node_col_off = shard.inter_col_offset;
        let base_ptr = shard.gate_up_ptr(grp.expert_id as usize);
        let act = exec.geom.act;

        let x_ext = exec.x_bf16_ext.load(Ordering::Relaxed) as *const u16;
        let x_base = if x_ext.is_null() { exec.x_bf16 as *const u16 } else { x_ext };
        let mut xs: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            xs[t] = x_base.add((grp.tokens[t] as usize) * h);
        }

        let t_lo = _mm512_load_si512(MXFP8_VBMI_ADJ.0.as_ptr() as *const __m512i);
        let t_hi = _mm512_load_si512(MXFP8_VBMI_ADJ.0.as_ptr().add(64) as *const __m512i);
        let one512 = _mm512_set1_epi16(1);
        let zero512 = _mm512_setzero_si512();
        let sign_8000 = _mm512_set1_epi16(-32768i16);

        let mut r = r0;
        if M <= 3 {
            while r + 4 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let row2 = row1.add(row_bytes);
                let row3 = row2.add(row_bytes);
                let w0 = row0.add(2 * n_blocks);
                let w1 = row1.add(2 * n_blocks);
                let w2 = row2.add(2 * n_blocks);
                let w3 = row3.add(2 * n_blocks);

                let mut ag0 = [_mm512_setzero_ps(); M];
                let mut au0 = [_mm512_setzero_ps(); M];
                let mut ag1 = [_mm512_setzero_ps(); M];
                let mut au1 = [_mm512_setzero_ps(); M];
                let mut ag2 = [_mm512_setzero_ps(); M];
                let mut au2 = [_mm512_setzero_ps(); M];
                let mut ag3 = [_mm512_setzero_ps(); M];
                let mut au3 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    let wb = b * 64;
                    let mut xv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        xv[t] = _mm512_loadu_si512(xs[t].add(c) as *const __m512i);
                    }
                    let wg0 = unpack_mxfp8_32_fast(w0.add(wb), *row0.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wu0 = unpack_mxfp8_32_fast(w0.add(wb + 32), *row0.add(n_blocks + b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wg1 = unpack_mxfp8_32_fast(w1.add(wb), *row1.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wu1 = unpack_mxfp8_32_fast(w1.add(wb + 32), *row1.add(n_blocks + b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wg2 = unpack_mxfp8_32_fast(w2.add(wb), *row2.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wu2 = unpack_mxfp8_32_fast(w2.add(wb + 32), *row2.add(n_blocks + b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wg3 = unpack_mxfp8_32_fast(w3.add(wb), *row3.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wu3 = unpack_mxfp8_32_fast(w3.add(wb + 32), *row3.add(n_blocks + b), t_lo, t_hi, one512, zero512, sign_8000);
                    for t in 0..M {
                        let xb = std::mem::transmute::<__m512i, __m512bh>(xv[t]);
                        ag0[t] = _mm512_dpbf16_ps(ag0[t], wg0, xb);
                        au0[t] = _mm512_dpbf16_ps(au0[t], wu0, xb);
                        ag1[t] = _mm512_dpbf16_ps(ag1[t], wg1, xb);
                        au1[t] = _mm512_dpbf16_ps(au1[t], wu1, xb);
                        ag2[t] = _mm512_dpbf16_ps(ag2[t], wg2, xb);
                        au2[t] = _mm512_dpbf16_ps(au2[t], wu2, xb);
                        ag3[t] = _mm512_dpbf16_ps(ag3[t], wg3, xb);
                        au3[t] = _mm512_dpbf16_ps(au3[t], wu3, xb);
                    }
                }

                let col0 = node_col_off + r;
                for t in 0..M {
                    let gv = hsum4_ps(ag0[t], ag1[t], ag2[t], ag3[t]);
                    let uv = hsum4_ps(au0[t], au1[t], au2[t], au3[t]);
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    apply_gated_act4_store_bf16(act, gv, uv, exec.mid_bf16.add(row_off));
                }
                r += 4;
            }
        } else if M <= 4 {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(2 * n_blocks);
                let w1 = row1.add(2 * n_blocks);

                let mut ag0 = [_mm512_setzero_ps(); M];
                let mut au0 = [_mm512_setzero_ps(); M];
                let mut ag1 = [_mm512_setzero_ps(); M];
                let mut au1 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    let wb = b * 64;
                    let mut xv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        xv[t] = _mm512_loadu_si512(xs[t].add(c) as *const __m512i);
                    }
                    let wg0 = unpack_mxfp8_32_fast(w0.add(wb), *row0.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wu0 = unpack_mxfp8_32_fast(w0.add(wb + 32), *row0.add(n_blocks + b), t_lo, t_hi, one512, zero512, sign_8000);
                    for t in 0..M {
                        let xb = std::mem::transmute::<__m512i, __m512bh>(xv[t]);
                        ag0[t] = _mm512_dpbf16_ps(ag0[t], wg0, xb);
                        au0[t] = _mm512_dpbf16_ps(au0[t], wu0, xb);
                    }
                    let wg1 = unpack_mxfp8_32_fast(w1.add(wb), *row1.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wu1 = unpack_mxfp8_32_fast(w1.add(wb + 32), *row1.add(n_blocks + b), t_lo, t_hi, one512, zero512, sign_8000);
                    for t in 0..M {
                        let xb = std::mem::transmute::<__m512i, __m512bh>(xv[t]);
                        ag1[t] = _mm512_dpbf16_ps(ag1[t], wg1, xb);
                        au1[t] = _mm512_dpbf16_ps(au1[t], wu1, xb);
                    }
                }

                let col0 = node_col_off + r;
                for t in 0..M {
                    let gu = hsum4_ps(ag0[t], ag1[t], au0[t], au1[t]);
                    let row_off = (grp.row_base as usize + t) * i_total + col0;
                    apply_gated_act2_store_bf16(act, gu, exec.mid_bf16.add(row_off));
                }
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let su_ptr = row_ptr.add(n_blocks);
            let w_ptr = row_ptr.add(2 * n_blocks);
            let mut ag = [_mm512_setzero_ps(); M];
            let mut au = [_mm512_setzero_ps(); M];
            for b in 0..n_blocks {
                let c = b * 32;
                let wb = b * 64;
                let wg = unpack_mxfp8_32_fast(w_ptr.add(wb), *row_ptr.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                for t in 0..M {
                    let xb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(xs[t].add(c) as *const __m512i),
                    );
                    ag[t] = _mm512_dpbf16_ps(ag[t], wg, xb);
                }
                let wu = unpack_mxfp8_32_fast(w_ptr.add(wb + 32), *su_ptr.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                for t in 0..M {
                    let xb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(xs[t].add(c) as *const __m512i),
                    );
                    au[t] = _mm512_dpbf16_ps(au[t], wu, xb);
                }
            }
            let col = node_col_off + r;
            for t in 0..M {
                let g = _mm512_reduce_add_ps(ag[t]);
                let u = _mm512_reduce_add_ps(au[t]);
                *exec.mid_bf16.add((grp.row_base as usize + t) * i_total + col) =
                    f32_to_bf16(apply_gated_act(act, g, u));
            }
            r += 1;
        }
    }
}

/// Phase B kernel for `ExpertFormat::Mxfp8Block32`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_down_tile_mxfp8<const M: usize>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
) {
    unsafe {
        let i_total = exec.geom.inter;
        let n_blocks = i_total / 32;
        let row_bytes = ExpertFormat::Mxfp8Block32.down_row_bytes(i_total);
        let shard = &exec.shards[node];
        let base_ptr = shard.down_ptr(grp.expert_id as usize);

        let mut mids: [*const u16; M] = [ptr::null(); M];
        for t in 0..M {
            mids[t] = exec.mid_bf16.add((grp.row_base as usize + t) * i_total);
        }

        let t_lo = _mm512_load_si512(MXFP8_VBMI_ADJ.0.as_ptr() as *const __m512i);
        let t_hi = _mm512_load_si512(MXFP8_VBMI_ADJ.0.as_ptr().add(64) as *const __m512i);
        let one512 = _mm512_set1_epi16(1);
        let zero512 = _mm512_setzero_si512();
        let sign_8000 = _mm512_set1_epi16(-32768i16);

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
                    let wd0 = unpack_mxfp8_32_fast(w0.add(c), *row0.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wd1 = unpack_mxfp8_32_fast(w1.add(c), *row1.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wd2 = unpack_mxfp8_32_fast(w2.add(c), *row2.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wd3 = unpack_mxfp8_32_fast(w3.add(c), *row3.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    for t in 0..M {
                        let mb = std::mem::transmute::<__m512i, __m512bh>(mv[t]);
                        a0[t] = _mm512_dpbf16_ps(a0[t], wd0, mb);
                        a1[t] = _mm512_dpbf16_ps(a1[t], wd1, mb);
                        a2[t] = _mm512_dpbf16_ps(a2[t], wd2, mb);
                        a3[t] = _mm512_dpbf16_ps(a3[t], wd3, mb);
                    }
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = _mm_set1_ps(grp.weights[t]);
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    let sums = hsum4_ps(a0[t], a1[t], a2[t], a3[t]);
                    let prev = _mm_loadu_ps(base_out);
                    _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
                }
                r += 4;
            }
        } else if M <= 8 {
            while r + 2 <= r1 {
                let row0 = base_ptr.add(r * row_bytes);
                let row1 = row0.add(row_bytes);
                let w0 = row0.add(n_blocks);
                let w1 = row1.add(n_blocks);

                let mut a0 = [_mm512_setzero_ps(); M];
                let mut a1 = [_mm512_setzero_ps(); M];

                for b in 0..n_blocks {
                    let c = b * 32;
                    let wd0 = unpack_mxfp8_32_fast(w0.add(c), *row0.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    let wd1 = unpack_mxfp8_32_fast(w1.add(c), *row1.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                    for t in 0..M {
                        let mb = std::mem::transmute::<__m512i, __m512bh>(
                            _mm512_loadu_si512(mids[t].add(c) as *const __m512i),
                        );
                        a0[t] = _mm512_dpbf16_ps(a0[t], wd0, mb);
                        a1[t] = _mm512_dpbf16_ps(a1[t], wd1, mb);
                    }
                }

                let out_col = out_col_base + (r - r0);
                for t in 0..M {
                    let wt = grp.weights[t];
                    let base_out = out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col);
                    *base_out += _mm512_reduce_add_ps(a0[t]) * wt;
                    *base_out.add(1) += _mm512_reduce_add_ps(a1[t]) * wt;
                }
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = base_ptr.add(r * row_bytes);
            let w_ptr = row_ptr.add(n_blocks);
            let mut acc = [_mm512_setzero_ps(); M];
            for b in 0..n_blocks {
                let c = b * 32;
                let wd = unpack_mxfp8_32_fast(w_ptr.add(c), *row_ptr.add(b), t_lo, t_hi, one512, zero512, sign_8000);
                for t in 0..M {
                    let mb = std::mem::transmute::<__m512i, __m512bh>(
                        _mm512_loadu_si512(mids[t].add(c) as *const __m512i),
                    );
                    acc[t] = _mm512_dpbf16_ps(acc[t], wd, mb);
                }
            }
            let out_col = out_col_base + (r - r0);
            for t in 0..M {
                let val = _mm512_reduce_add_ps(acc[t]) * grp.weights[t];
                *out_ptr.add((grp.tokens[t] as usize) * out_stride + out_col) += val;
            }
            r += 1;
        }
    }
}

/// Single-pass wide-M (`13..=BATCH_SPAN_MAX_M`) Phase A kernel for NVFP4 (`Nvfp4Block16`/`Nvfp4B12xBlock16`).
/// Unpacks each 4x32 weight tile into L1D (`16 KiB`) EXACTLY ONCE and sweeps zero-spill `4x6` ZMM GEMM across all M tokens!
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_gate_up_wide_nvfp4<const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let m = (span.len as usize).min(BATCH_SPAN_MAX_M);
        if m == 0 {
            return;
        }
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let n_blocks32 = h / 32;
        let s_stride = h / 16;
        let row_bytes = ExpertFormat::Nvfp4Block16.gate_up_row_bytes(h);
        let shard = &exec.shards[node];
        let node_col_off = shard.inter_col_offset;
        let eid = span.expert_id as usize;
        let meta = shard.nvfp4_meta(eid);
        let sg_vec = _mm_set1_ps(meta.scale_gu);
        let su_vec = _mm_set1_ps(meta.effective_scale_up());
        let base_ptr = shard.gate_up_ptr(eid);
        let shift_tbl = _mm256_load_si256(VBMI_SHIFT.0.as_ptr() as *const __m256i);
        let sel_tbl = _mm256_load_si256(VBMI_SELECT.0.as_ptr() as *const __m256i);
        let mask1e = _mm256_set1_epi8(0x1E);
        let act = exec.geom.act;

        let x_ext = exec.x_bf16_ext.load(Ordering::Relaxed) as *const u16;
        let x_base = if x_ext.is_null() { exec.x_bf16 as *const u16 } else { x_ext };
        let toks_base = (exec.batch_toks_ptr.load(Ordering::Relaxed) as *const u16).add(span.start as usize);
        let mut xs_arr = [ptr::null::<u16>(); BATCH_SPAN_MAX_M];
        for t in 0..m {
            xs_arr[t] = x_base.add((*toks_base.add(t) as usize) * h);
        }
        let xs = &xs_arr[..m];

        // Fused 2-row Gate+Up [g0, g1, u0, u1] in ONE 8 KiB L1D tile -> 2x fewer xs loads & 100% L1D hit!
        const K_TILE: usize = 32; // 32 * 4 * 64B = 8 KiB + 8 KiB NVFP4_LUT = 16 KiB <= 32 KiB L1D!
        let mut wgu_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
        let wgu_ptr = wgu_tile.as_mut_ptr() as *mut __m512bh;
        let mut gu_sums = [[0.0f32; 4]; BATCH_SPAN_MAX_M];
        let s_vec = _mm_setr_ps(meta.scale_gu, meta.scale_gu, meta.effective_scale_up(), meta.effective_scale_up());
        let _ = (sg_vec, su_vec);

        let mut r = r0;
        while r + 2 <= r1 {
            let row0 = base_ptr.add(r * row_bytes);
            let row1 = row0.add(row_bytes);
            let w0 = row0.add(2 * s_stride);
            let w1 = row1.add(2 * s_stride);

            for t in 0..m {
                gu_sums[t] = [0.0; 4];
            }
            let mut b0 = 0usize;
            while b0 < n_blocks32 {
                let k_len = (n_blocks32 - b0).min(K_TILE);
                for k in 0..k_len {
                    let b = b0 + k;
                    let c = b * 32;
                    let sb = b * 2;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                    }
                    let dst = wgu_ptr.add(k * 4);
                    *dst = unpack_nvfp4_32_vbmi_zmm(w0.add(c), *row0.add(sb), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    *dst.add(1) = unpack_nvfp4_32_vbmi_zmm(w1.add(c), *row1.add(sb), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    *dst.add(2) = unpack_nvfp4_32_vbmi_zmm(w0.add(c + 16), *row0.add(s_stride + sb), *row0.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                    *dst.add(3) = unpack_nvfp4_32_vbmi_zmm(w1.add(c + 16), *row1.add(s_stride + sb), *row1.add(s_stride + sb + 1), shift_tbl, sel_tbl, mask1e);
                }
                accum_4x_k_tile_slice(wgu_ptr, xs, b0 * 32, k_len, &mut gu_sums[..m]);
                b0 += k_len;
            }

            let col0 = node_col_off + r;
            for t in 0..m {
                let gu = _mm_mul_ps(_mm_loadu_ps(gu_sums[t].as_ptr()), s_vec);
                let row_off = (span.row_base as usize + t) * i_total + col0;
                apply_gated_act2_store_bf16(act, gu, exec.mid_bf16.add(row_off));
            }
            r += 2;
        }
        if r < r1 {
            // Tail rows (<4): fall back via chunked ExpertGroup slices
            dispatch_gate_up_span_fallback(exec, node, span, r, r1, USE_NTA);
        }
    }
}

/// Single-pass wide-M (`13..=BATCH_SPAN_MAX_M`) Phase B kernel for NVFP4 (`Nvfp4Block16`/`Nvfp4B12xBlock16`).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_down_wide_nvfp4<const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
) {
    unsafe {
        let m = (span.len as usize).min(BATCH_SPAN_MAX_M);
        if m == 0 {
            return;
        }
        let i_total = exec.geom.inter;
        let n_blocks32 = i_total / 32;
        let s_stride = i_total / 16;
        let row_bytes = ExpertFormat::Nvfp4Block16.down_row_bytes(i_total);
        let shard = &exec.shards[node];
        let eid = span.expert_id as usize;
        let scale_dn = shard.nvfp4_meta(eid).scale_dn;
        let base_ptr = shard.down_ptr(eid);
        let shift_tbl = _mm256_load_si256(VBMI_SHIFT.0.as_ptr() as *const __m256i);
        let sel_tbl = _mm256_load_si256(VBMI_SELECT.0.as_ptr() as *const __m256i);
        let mask1e = _mm256_set1_epi8(0x1E);

        let toks_base = (exec.batch_toks_ptr.load(Ordering::Relaxed) as *const u16).add(span.start as usize);
        let wts_base = (exec.batch_wts_ptr.load(Ordering::Relaxed) as *const f32).add(span.start as usize);
        let mut mids_arr = [ptr::null::<u16>(); BATCH_SPAN_MAX_M];
        let mut tok_arr = [0usize; BATCH_SPAN_MAX_M];
        let mut eff_wts = [0.0f32; BATCH_SPAN_MAX_M];
        for t in 0..m {
            mids_arr[t] = exec.mid_bf16.add((span.row_base as usize + t) * i_total);
            tok_arr[t] = *toks_base.add(t) as usize;
            eff_wts[t] = (*wts_base.add(t)) * scale_dn;
        }
        let mids = &mids_arr[..m];

        const K_TILE: usize = 64; // 64 * 4 * 64B = 16 KiB <= 32 KiB L1D (1 single K-tile for inter=2048!)
        let mut wd_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
        let wd_ptr = wd_tile.as_mut_ptr() as *mut __m512bh;
        let mut d_sums = [[0.0f32; 4]; BATCH_SPAN_MAX_M];

        let mut r = r0;
        while r + 4 <= r1 {
            let row0 = base_ptr.add(r * row_bytes);
            let row1 = row0.add(row_bytes);
            let row2 = row1.add(row_bytes);
            let row3 = row2.add(row_bytes);
            let w0 = row0.add(s_stride);
            let w1 = row1.add(s_stride);
            let w2 = row2.add(s_stride);
            let w3 = row3.add(s_stride);

            for t in 0..m {
                d_sums[t] = [0.0; 4];
            }
            let mut b0 = 0usize;
            while b0 < n_blocks32 {
                let k_len = (n_blocks32 - b0).min(K_TILE);
                for k in 0..k_len {
                    let b = b0 + k;
                    let wo = b * 16;
                    let sb = b * 2;
                    if USE_NTA && (b & 3) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(wo), 192);
                        prefetch_nta_cl(w1.wrapping_add(wo), 192);
                        prefetch_nta_cl(w2.wrapping_add(wo), 192);
                        prefetch_nta_cl(w3.wrapping_add(wo), 192);
                    }
                    let dst = wd_ptr.add(k * 4);
                    *dst = unpack_nvfp4_32_vbmi_zmm(w0.add(wo), *row0.add(sb), *row0.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    *dst.add(1) = unpack_nvfp4_32_vbmi_zmm(w1.add(wo), *row1.add(sb), *row1.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    *dst.add(2) = unpack_nvfp4_32_vbmi_zmm(w2.add(wo), *row2.add(sb), *row2.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                    *dst.add(3) = unpack_nvfp4_32_vbmi_zmm(w3.add(wo), *row3.add(sb), *row3.add(sb + 1), shift_tbl, sel_tbl, mask1e);
                }
                accum_4x_k_tile_slice(wd_ptr, mids, b0 * 32, k_len, &mut d_sums[..m]);
                b0 += k_len;
            }

            let out_col = out_col_base + (r - r0);
            for t in 0..m {
                let wt = _mm_set1_ps(eff_wts[t]);
                let sums = _mm_loadu_ps(d_sums[t].as_ptr());
                let base_out = out_ptr.add(tok_arr[t] * out_stride + out_col);
                let prev = _mm_loadu_ps(base_out);
                _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
            }
            r += 4;
        }
        if r < r1 {
            dispatch_down_span_fallback(exec, node, span, r, r1, out_ptr, out_stride, out_col_base + (r - r0), USE_NTA);
        }
    }
}

/// Single-pass wide-M (`13..=BATCH_SPAN_MAX_M`) Phase A kernel for MXFP4 (`Mxfp4Block32`/`Mxfp4Scale2b`).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_gate_up_wide_mxfp4<const SCALE_2B: bool, const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
) {
    unsafe {
        let m = (span.len as usize).min(BATCH_SPAN_MAX_M);
        if m == 0 {
            return;
        }
        let h = exec.geom.hidden;
        let i_total = exec.geom.inter;
        let n_blocks = h / 32;
        let s2b_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(n_blocks);
        let gu_hdr_b = if SCALE_2B {
            ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h)
        } else {
            2 * n_blocks
        };
        let row_bytes = if SCALE_2B {
            ExpertFormat::Mxfp4Scale2b.gate_up_row_bytes(h)
        } else {
            exec.geom.gate_up_row_bytes()
        };
        let shard = &exec.shards[node];
        let node_col_off = shard.inter_col_offset;
        let base_ptr = shard.gate_up_ptr(span.expert_id as usize);
        let shift_tbl = _mm512_set1_epi64(0x0b0b_0707_0303_3f3f_i64);
        let sel_tbl = _mm512_set1_epi16(0x0100);
        let mask1e = _mm512_set1_epi8(0x1E);
        let act = exec.geom.act;

        let x_ext = exec.x_bf16_ext.load(Ordering::Relaxed) as *const u16;
        let x_base = if x_ext.is_null() { exec.x_bf16 as *const u16 } else { x_ext };
        let toks_base = (exec.batch_toks_ptr.load(Ordering::Relaxed) as *const u16).add(span.start as usize);
        let mut xs_arr = [ptr::null::<u16>(); BATCH_SPAN_MAX_M];
        for t in 0..m {
            xs_arr[t] = x_base.add((*toks_base.add(t) as usize) * h);
        }
        let xs = &xs_arr[..m];
        let mut sg_s = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 4];
        let mut su_s = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 4];

        const K_TILE: usize = 32;
        let mut wg_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
        let mut wu_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
        let wg_ptr = wg_tile.as_mut_ptr() as *mut __m512bh;
        let wu_ptr = wu_tile.as_mut_ptr() as *mut __m512bh;
        let mut g_sums = [[0.0f32; 4]; BATCH_SPAN_MAX_M];
        let mut u_sums = [[0.0f32; 4]; BATCH_SPAN_MAX_M];

        let mut r = r0;
        while r + 4 <= r1 {
            let row0 = base_ptr.add(r * row_bytes);
            let row1 = row0.add(row_bytes);
            let row2 = row1.add(row_bytes);
            let row3 = row2.add(row_bytes);
            let (sg0, su0, sg1, su1, sg2, su2, sg3, su3) = if SCALE_2B {
                decode_ue8m0_s2b_vec_avx512(row0, n_blocks, shard, sg_s[0].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row0.add(s2b_vec_b), n_blocks, shard, su_s[0].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row1, n_blocks, shard, sg_s[1].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row1.add(s2b_vec_b), n_blocks, shard, su_s[1].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row2, n_blocks, shard, sg_s[2].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row2.add(s2b_vec_b), n_blocks, shard, su_s[2].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row3, n_blocks, shard, sg_s[3].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(row3.add(s2b_vec_b), n_blocks, shard, su_s[3].as_mut_ptr());
                (sg_s[0].as_ptr(), su_s[0].as_ptr(), sg_s[1].as_ptr(), su_s[1].as_ptr(), sg_s[2].as_ptr(), su_s[2].as_ptr(), sg_s[3].as_ptr(), su_s[3].as_ptr())
            } else {
                (row0, row0.add(n_blocks), row1, row1.add(n_blocks), row2, row2.add(n_blocks), row3, row3.add(n_blocks))
            };
            let w0 = row0.add(gu_hdr_b);
            let w1 = row1.add(gu_hdr_b);
            let w2 = row2.add(gu_hdr_b);
            let w3 = row3.add(gu_hdr_b);
            for t in 0..m {
                g_sums[t] = [0.0; 4];
                u_sums[t] = [0.0; 4];
            }
            let mut b0 = 0usize;
            while b0 < n_blocks {
                let k_len = (n_blocks - b0).min(K_TILE);
                for k in 0..k_len {
                    let b = b0 + k;
                    let c = b * 32;
                    if USE_NTA && (b & 1) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(c), 256);
                        prefetch_nta_cl(w1.wrapping_add(c), 256);
                        prefetch_nta_cl(w2.wrapping_add(c), 256);
                        prefetch_nta_cl(w3.wrapping_add(c), 256);
                    }
                    let gd = wg_ptr.add(k * 4);
                    let ud = wu_ptr.add(k * 4);
                    *gd = unpack_mxfp4_32_vbmi(w0.add(c), *sg0.add(b), shift_tbl, sel_tbl, mask1e);
                    *ud = unpack_mxfp4_32_vbmi(w0.add(c + 16), *su0.add(b), shift_tbl, sel_tbl, mask1e);
                    *gd.add(1) = unpack_mxfp4_32_vbmi(w1.add(c), *sg1.add(b), shift_tbl, sel_tbl, mask1e);
                    *ud.add(1) = unpack_mxfp4_32_vbmi(w1.add(c + 16), *su1.add(b), shift_tbl, sel_tbl, mask1e);
                    *gd.add(2) = unpack_mxfp4_32_vbmi(w2.add(c), *sg2.add(b), shift_tbl, sel_tbl, mask1e);
                    *ud.add(2) = unpack_mxfp4_32_vbmi(w2.add(c + 16), *su2.add(b), shift_tbl, sel_tbl, mask1e);
                    *gd.add(3) = unpack_mxfp4_32_vbmi(w3.add(c), *sg3.add(b), shift_tbl, sel_tbl, mask1e);
                    *ud.add(3) = unpack_mxfp4_32_vbmi(w3.add(c + 16), *su3.add(b), shift_tbl, sel_tbl, mask1e);
                }
                accum_4x_k_tile_slice(wg_ptr, xs, b0 * 32, k_len, &mut g_sums[..m]);
                accum_4x_k_tile_slice(wu_ptr, xs, b0 * 32, k_len, &mut u_sums[..m]);
                b0 += k_len;
            }
            let col0 = node_col_off + r;
            for t in 0..m {
                let gv = _mm_loadu_ps(g_sums[t].as_ptr());
                let uv = _mm_loadu_ps(u_sums[t].as_ptr());
                let row_off = (span.row_base as usize + t) * i_total + col0;
                apply_gated_act4_store_bf16(act, gv, uv, exec.mid_bf16.add(row_off));
            }
            r += 4;
        }
        if r < r1 {
            dispatch_gate_up_span_fallback(exec, node, span, r, r1, USE_NTA);
        }
    }
}

/// Single-pass wide-M (`13..=BATCH_SPAN_MAX_M`) Phase B kernel for MXFP4 (`Mxfp4Block32`/`Mxfp4Scale2b`).
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_down_wide_mxfp4<const SCALE_2B: bool, const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
) {
    unsafe {
        let m = (span.len as usize).min(BATCH_SPAN_MAX_M);
        if m == 0 {
            return;
        }
        let i_total = exec.geom.inter;
        let n_blocks = i_total / 32;
        let dn_hdr_b = if SCALE_2B {
            ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(i_total)
        } else {
            n_blocks
        };
        let row_bytes = if SCALE_2B {
            ExpertFormat::Mxfp4Scale2b.down_row_bytes(i_total)
        } else {
            exec.geom.down_row_bytes()
        };
        let shard = &exec.shards[node];
        let base_ptr = shard.down_ptr(span.expert_id as usize);
        let shift_tbl = _mm512_set1_epi64(0x0b0b_0707_0303_3f3f_i64);
        let sel_tbl = _mm512_set1_epi16(0x0100);
        let mask1e = _mm512_set1_epi8(0x1E);

        let toks_base = (exec.batch_toks_ptr.load(Ordering::Relaxed) as *const u16).add(span.start as usize);
        let wts_base = (exec.batch_wts_ptr.load(Ordering::Relaxed) as *const f32).add(span.start as usize);
        let mut mids_arr = [ptr::null::<u16>(); BATCH_SPAN_MAX_M];
        let mut tok_arr = [0usize; BATCH_SPAN_MAX_M];
        let mut w_arr = [0.0f32; BATCH_SPAN_MAX_M];
        for t in 0..m {
            mids_arr[t] = exec.mid_bf16.add((span.row_base as usize + t) * i_total);
            tok_arr[t] = *toks_base.add(t) as usize;
            w_arr[t] = *wts_base.add(t);
        }
        let mids = &mids_arr[..m];
        let mut sd_s = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 4];

        const K_TILE: usize = 36;
        let mut wd_tile = std::mem::MaybeUninit::<[__m512bh; 4 * K_TILE]>::uninit();
        let wd_ptr = wd_tile.as_mut_ptr() as *mut __m512bh;
        let mut d_sums = [[0.0f32; 4]; BATCH_SPAN_MAX_M];

        let mut r = r0;
        while r + 4 <= r1 {
            let r_p0 = base_ptr.add(r * row_bytes);
            let r_p1 = r_p0.add(row_bytes);
            let r_p2 = r_p1.add(row_bytes);
            let r_p3 = r_p2.add(row_bytes);
            let (row0, row1, row2, row3) = if SCALE_2B {
                decode_ue8m0_s2b_vec_avx512(r_p0, n_blocks, shard, sd_s[0].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(r_p1, n_blocks, shard, sd_s[1].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(r_p2, n_blocks, shard, sd_s[2].as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(r_p3, n_blocks, shard, sd_s[3].as_mut_ptr());
                (sd_s[0].as_ptr(), sd_s[1].as_ptr(), sd_s[2].as_ptr(), sd_s[3].as_ptr())
            } else {
                (r_p0, r_p1, r_p2, r_p3)
            };
            let w0 = r_p0.add(dn_hdr_b);
            let w1 = r_p1.add(dn_hdr_b);
            let w2 = r_p2.add(dn_hdr_b);
            let w3 = r_p3.add(dn_hdr_b);
            for t in 0..m {
                d_sums[t] = [0.0; 4];
            }
            let mut b0 = 0usize;
            while b0 < n_blocks {
                let k_len = (n_blocks - b0).min(K_TILE);
                for k in 0..k_len {
                    let b = b0 + k;
                    let off = b * 16;
                    if USE_NTA && (b & 3) == 0 {
                        prefetch_nta_cl(w0.wrapping_add(off), 192);
                        prefetch_nta_cl(w1.wrapping_add(off), 192);
                        prefetch_nta_cl(w2.wrapping_add(off), 192);
                        prefetch_nta_cl(w3.wrapping_add(off), 192);
                    }
                    let dst = wd_ptr.add(k * 4);
                    *dst = unpack_mxfp4_32_vbmi(w0.add(off), *row0.add(b), shift_tbl, sel_tbl, mask1e);
                    *dst.add(1) = unpack_mxfp4_32_vbmi(w1.add(off), *row1.add(b), shift_tbl, sel_tbl, mask1e);
                    *dst.add(2) = unpack_mxfp4_32_vbmi(w2.add(off), *row2.add(b), shift_tbl, sel_tbl, mask1e);
                    *dst.add(3) = unpack_mxfp4_32_vbmi(w3.add(off), *row3.add(b), shift_tbl, sel_tbl, mask1e);
                }
                accum_4x_k_tile_slice(wd_ptr, mids, b0 * 32, k_len, &mut d_sums[..m]);
                b0 += k_len;
            }
            let out_col = out_col_base + (r - r0);
            for t in 0..m {
                let wt = _mm_set1_ps(w_arr[t]);
                let sums = _mm_loadu_ps(d_sums[t].as_ptr());
                let base_out = out_ptr.add(tok_arr[t] * out_stride + out_col);
                let prev = _mm_loadu_ps(base_out);
                _mm_storeu_ps(base_out, _mm_fmadd_ps(sums, wt, prev));
            }
            r += 4;
        }
        if r < r1 {
            dispatch_down_span_fallback(exec, node, span, r, r1, out_ptr, out_stride, out_col_base + (r - r0), USE_NTA);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_gate_up_span_fallback(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
    use_nta: bool,
) {
    unsafe {
        let toks_base = (exec.batch_toks_ptr.load(Ordering::Relaxed) as *const u16).add(span.start as usize);
        let wts_base = (exec.batch_wts_ptr.load(Ordering::Relaxed) as *const f32).add(span.start as usize);
        let mut off = 0usize;
        let len = span.len as usize;
        while off < len {
            let m = (len - off).min(MAX_GROUP_M);
            let mut toks = [0u16; MAX_GROUP_M];
            let mut wts = [0.0f32; MAX_GROUP_M];
            for j in 0..m {
                toks[j] = *toks_base.add(off + j);
                wts[j] = *wts_base.add(off + j);
            }
            let grp = ExpertGroup {
                expert_id: span.expert_id,
                m: m as u8,
                is_l3_hot: span.is_l3_hot,
                row_base: (span.row_base as usize + off) as u16,
                tokens: toks,
                weights: wts,
            };
            dispatch_gate_up(exec, node, &grp, r0, r1, use_nta);
            off += m;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_down_span_fallback(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
    use_nta: bool,
) {
    unsafe {
        let toks_base = (exec.batch_toks_ptr.load(Ordering::Relaxed) as *const u16).add(span.start as usize);
        let wts_base = (exec.batch_wts_ptr.load(Ordering::Relaxed) as *const f32).add(span.start as usize);
        let mut off = 0usize;
        let len = span.len as usize;
        while off < len {
            let m = (len - off).min(MAX_GROUP_M);
            let mut toks = [0u16; MAX_GROUP_M];
            let mut wts = [0.0f32; MAX_GROUP_M];
            for j in 0..m {
                toks[j] = *toks_base.add(off + j);
                wts[j] = *wts_base.add(off + j);
            }
            let grp = ExpertGroup {
                expert_id: span.expert_id,
                m: m as u8,
                is_l3_hot: span.is_l3_hot,
                row_base: (span.row_base as usize + off) as u16,
                tokens: toks,
                weights: wts,
            };
            dispatch_down(exec, node, &grp, r0, r1, out_ptr, out_stride, out_col_base, use_nta);
            off += m;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_gate_up_span(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
    use_nta: bool,
) {
    unsafe {
        let len = span.len as usize;
        if len > MAX_GROUP_M && (exec.geom.hidden % 32) == 0 {
            match exec.shards[node].expert_format(span.expert_id as usize) {
                ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                    if use_nta { run_gate_up_wide_nvfp4::<true>(exec, node, span, r0, r1); }
                    else { run_gate_up_wide_nvfp4::<false>(exec, node, span, r0, r1); }
                    return;
                }
                ExpertFormat::Mxfp4Block32 => {
                    if use_nta { run_gate_up_wide_mxfp4::<false, true>(exec, node, span, r0, r1); }
                    else { run_gate_up_wide_mxfp4::<false, false>(exec, node, span, r0, r1); }
                    return;
                }
                ExpertFormat::Mxfp4Scale2b => {
                    if use_nta { run_gate_up_wide_mxfp4::<true, true>(exec, node, span, r0, r1); }
                    else { run_gate_up_wide_mxfp4::<true, false>(exec, node, span, r0, r1); }
                    return;
                }
                ExpertFormat::Mxfp8Block32 => {}
            }
        }
        dispatch_gate_up_span_fallback(exec, node, span, r0, r1, use_nta);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_down_span(
    exec: &SharedExec,
    node: usize,
    span: &BatchExpertSpan,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
    use_nta: bool,
) {
    unsafe {
        let len = span.len as usize;
        if len > MAX_GROUP_M && (exec.geom.inter % 32) == 0 {
            match exec.shards[node].expert_format(span.expert_id as usize) {
                ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                    if use_nta { run_down_wide_nvfp4::<true>(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base); }
                    else { run_down_wide_nvfp4::<false>(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base); }
                    return;
                }
                ExpertFormat::Mxfp4Block32 => {
                    if use_nta { run_down_wide_mxfp4::<false, true>(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base); }
                    else { run_down_wide_mxfp4::<false, false>(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base); }
                    return;
                }
                ExpertFormat::Mxfp4Scale2b => {
                    if use_nta { run_down_wide_mxfp4::<true, true>(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base); }
                    else { run_down_wide_mxfp4::<true, false>(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base); }
                    return;
                }
                ExpertFormat::Mxfp8Block32 => {}
            }
        }
        dispatch_down_span_fallback(exec, node, span, r0, r1, out_ptr, out_stride, out_col_base, use_nta);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_gate_up(exec: &SharedExec, node: usize, grp: &ExpertGroup, r0: usize, r1: usize, use_nta: bool) {
    unsafe {
        if use_nta {
            dispatch_gate_up_impl::<true>(exec, node, grp, r0, r1);
        } else {
            dispatch_gate_up_impl::<false>(exec, node, grp, r0, r1);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_gate_up_impl<const USE_NTA: bool>(exec: &SharedExec, node: usize, grp: &ExpertGroup, r0: usize, r1: usize) {
    unsafe {
        match exec.shards[node].expert_format(grp.expert_id as usize) {
            ExpertFormat::Mxfp4Block32 => match grp.m {
                1 => run_gate_up_tile::<1, false, USE_NTA>(exec, node, grp, r0, r1),
                2 => run_gate_up_tile::<2, false, USE_NTA>(exec, node, grp, r0, r1),
                3 => run_gate_up_tile::<3, false, USE_NTA>(exec, node, grp, r0, r1),
                4 => run_gate_up_tile::<4, false, USE_NTA>(exec, node, grp, r0, r1),
                5 => run_gate_up_tile::<5, false, USE_NTA>(exec, node, grp, r0, r1),
                6 => run_gate_up_tile::<6, false, USE_NTA>(exec, node, grp, r0, r1),
                7 => run_gate_up_tile::<7, false, USE_NTA>(exec, node, grp, r0, r1),
                8 => run_gate_up_tile::<8, false, USE_NTA>(exec, node, grp, r0, r1),
                9 => run_gate_up_tile::<9, false, USE_NTA>(exec, node, grp, r0, r1),
                10 => run_gate_up_tile::<10, false, USE_NTA>(exec, node, grp, r0, r1),
                11 => run_gate_up_tile::<11, false, USE_NTA>(exec, node, grp, r0, r1),
                12 => run_gate_up_tile::<12, false, USE_NTA>(exec, node, grp, r0, r1),
                _ => unreachable!(),
            },
            ExpertFormat::Mxfp4Scale2b => match grp.m {
                1 => run_gate_up_tile::<1, true, USE_NTA>(exec, node, grp, r0, r1),
                2 => run_gate_up_tile::<2, true, USE_NTA>(exec, node, grp, r0, r1),
                3 => run_gate_up_tile::<3, true, USE_NTA>(exec, node, grp, r0, r1),
                4 => run_gate_up_tile::<4, true, USE_NTA>(exec, node, grp, r0, r1),
                5 => run_gate_up_tile::<5, true, USE_NTA>(exec, node, grp, r0, r1),
                6 => run_gate_up_tile::<6, true, USE_NTA>(exec, node, grp, r0, r1),
                7 => run_gate_up_tile::<7, true, USE_NTA>(exec, node, grp, r0, r1),
                8 => run_gate_up_tile::<8, true, USE_NTA>(exec, node, grp, r0, r1),
                9 => run_gate_up_tile::<9, true, USE_NTA>(exec, node, grp, r0, r1),
                10 => run_gate_up_tile::<10, true, USE_NTA>(exec, node, grp, r0, r1),
                11 => run_gate_up_tile::<11, true, USE_NTA>(exec, node, grp, r0, r1),
                12 => run_gate_up_tile::<12, true, USE_NTA>(exec, node, grp, r0, r1),
                _ => unreachable!(),
            },
            ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => match grp.m {
                1 => run_gate_up_tile_nvfp4::<1, USE_NTA>(exec, node, grp, r0, r1),
                2 => run_gate_up_tile_nvfp4::<2, USE_NTA>(exec, node, grp, r0, r1),
                3 => run_gate_up_tile_nvfp4::<3, USE_NTA>(exec, node, grp, r0, r1),
                4 => run_gate_up_tile_nvfp4::<4, USE_NTA>(exec, node, grp, r0, r1),
                5 => run_gate_up_tile_nvfp4::<5, USE_NTA>(exec, node, grp, r0, r1),
                6 => run_gate_up_tile_nvfp4::<6, USE_NTA>(exec, node, grp, r0, r1),
                7 => run_gate_up_tile_nvfp4::<7, USE_NTA>(exec, node, grp, r0, r1),
                8 => run_gate_up_tile_nvfp4::<8, USE_NTA>(exec, node, grp, r0, r1),
                9 => run_gate_up_tile_nvfp4::<9, USE_NTA>(exec, node, grp, r0, r1),
                10 => run_gate_up_tile_nvfp4::<10, USE_NTA>(exec, node, grp, r0, r1),
                11 => run_gate_up_tile_nvfp4::<11, USE_NTA>(exec, node, grp, r0, r1),
                12 => run_gate_up_tile_nvfp4::<12, USE_NTA>(exec, node, grp, r0, r1),
                _ => unreachable!(),
            },
            ExpertFormat::Mxfp8Block32 => match grp.m {
                1 => run_gate_up_tile_mxfp8::<1>(exec, node, grp, r0, r1),
                2 => run_gate_up_tile_mxfp8::<2>(exec, node, grp, r0, r1),
                3 => run_gate_up_tile_mxfp8::<3>(exec, node, grp, r0, r1),
                4 => run_gate_up_tile_mxfp8::<4>(exec, node, grp, r0, r1),
                5 => run_gate_up_tile_mxfp8::<5>(exec, node, grp, r0, r1),
                6 => run_gate_up_tile_mxfp8::<6>(exec, node, grp, r0, r1),
                7 => run_gate_up_tile_mxfp8::<7>(exec, node, grp, r0, r1),
                8 => run_gate_up_tile_mxfp8::<8>(exec, node, grp, r0, r1),
                9 => run_gate_up_tile_mxfp8::<9>(exec, node, grp, r0, r1),
                10 => run_gate_up_tile_mxfp8::<10>(exec, node, grp, r0, r1),
                11 => run_gate_up_tile_mxfp8::<11>(exec, node, grp, r0, r1),
                12 => run_gate_up_tile_mxfp8::<12>(exec, node, grp, r0, r1),
                _ => unreachable!(),
            },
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
    out_stride: usize,
    out_col_base: usize,
    use_nta: bool,
) {
    unsafe {
        if use_nta {
            dispatch_down_impl::<true>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base);
        } else {
            dispatch_down_impl::<false>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn dispatch_down_impl<const USE_NTA: bool>(
    exec: &SharedExec,
    node: usize,
    grp: &ExpertGroup,
    r0: usize,
    r1: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_base: usize,
) {
    unsafe {
        match exec.shards[node].expert_format(grp.expert_id as usize) {
            ExpertFormat::Mxfp4Block32 => match grp.m {
                1 => run_down_tile::<1, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                2 => run_down_tile::<2, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                3 => run_down_tile::<3, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                4 => run_down_tile::<4, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                5 => run_down_tile::<5, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                6 => run_down_tile::<6, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                7 => run_down_tile::<7, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                8 => run_down_tile::<8, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                9 => run_down_tile::<9, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                10 => run_down_tile::<10, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                11 => run_down_tile::<11, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                12 => run_down_tile::<12, false, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                _ => unreachable!(),
            },
            ExpertFormat::Mxfp4Scale2b => match grp.m {
                1 => run_down_tile::<1, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                2 => run_down_tile::<2, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                3 => run_down_tile::<3, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                4 => run_down_tile::<4, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                5 => run_down_tile::<5, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                6 => run_down_tile::<6, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                7 => run_down_tile::<7, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                8 => run_down_tile::<8, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                9 => run_down_tile::<9, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                10 => run_down_tile::<10, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                11 => run_down_tile::<11, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                12 => run_down_tile::<12, true, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                _ => unreachable!(),
            },
            ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => match grp.m {
                1 => run_down_tile_nvfp4::<1, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                2 => run_down_tile_nvfp4::<2, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                3 => run_down_tile_nvfp4::<3, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                4 => run_down_tile_nvfp4::<4, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                5 => run_down_tile_nvfp4::<5, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                6 => run_down_tile_nvfp4::<6, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                7 => run_down_tile_nvfp4::<7, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                8 => run_down_tile_nvfp4::<8, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                9 => run_down_tile_nvfp4::<9, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                10 => run_down_tile_nvfp4::<10, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                11 => run_down_tile_nvfp4::<11, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                12 => run_down_tile_nvfp4::<12, USE_NTA>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                _ => unreachable!(),
            },
            ExpertFormat::Mxfp8Block32 => match grp.m {
                1 => run_down_tile_mxfp8::<1>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                2 => run_down_tile_mxfp8::<2>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                3 => run_down_tile_mxfp8::<3>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                4 => run_down_tile_mxfp8::<4>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                5 => run_down_tile_mxfp8::<5>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                6 => run_down_tile_mxfp8::<6>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                7 => run_down_tile_mxfp8::<7>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                8 => run_down_tile_mxfp8::<8>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                9 => run_down_tile_mxfp8::<9>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                10 => run_down_tile_mxfp8::<10>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                11 => run_down_tile_mxfp8::<11>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                12 => run_down_tile_mxfp8::<12>(exec, node, grp, r0, r1, out_ptr, out_stride, out_col_base),
                _ => unreachable!(),
            },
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
fn run_worker_job(
    exec: &SharedExec,
    node: usize,
    lane: usize,
    seq: u64,
    job_lanes: usize,
    kind: u32,
    cold_io_pass1: bool,
    blackhole: &mut u64,
) {
    let lanes = exec.lanes_per_node as u32;
    let shard_node = &exec.shards[node];
    let i_n = shard_node.inter_per_node;
    let h_n = shard_node.hidden_per_node;
    let h_col_off = shard_node.hidden_col_offset;

    if kind == TaskKind::EmptyPing as u32 {
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::StageB12xTile as u32 {
        let start = exec.stage_start.load(Ordering::Relaxed) as usize;
        let cnt = exec.stage_count.load(Ordering::Relaxed) as usize;
        let slab_base = exec.stage_slab_ptr.load(Ordering::Relaxed) as *mut u8;
        if !slab_base.is_null() && start < cnt {
            let shard = &exec.shards[node];
            let g1_cols = exec.stage_g1_cols.load(Ordering::Relaxed) as usize;
            let mut slot = start + lane;
            while slot < cnt {
                let global_eid = exec.stage_experts[slot] as usize;
                if global_eid != u16::MAX as usize {
                    let lay = stage::StageSlabLayout::for_format_ex(exec.geom, shard.expert_format(global_eid).gpu_wire_format(), stage::STAGE_TILE_EXPERTS, g1_cols);
                    unsafe {
                        stage::repack_expert_node_to_b12x(shard, exec.geom, &lay, node, global_eid, slot, slab_base);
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
            let fmt = shard.expert_format(global_eid);
            let row_gran = if fmt != ExpertFormat::Mxfp4Block32
                && (shard.inter_per_node % 16) == 0
                && (shard.hidden_per_node % 16) == 0
            {
                16usize
            } else {
                32usize
            };
            let gu_blks = shard.inter_per_node / row_gran;
            let gu_b0 = (lane * gu_blks) / exec.lanes_per_node;
            let gu_b1 = ((lane + 1) * gu_blks) / exec.lanes_per_node;
            let dn_blks = shard.hidden_per_node / row_gran;
            let dn_b0 = (lane * dn_blks) / exec.lanes_per_node;
            let dn_b1 = ((lane + 1) * dn_blks) / exec.lanes_per_node;
            let g1_cols = exec.stage_g1_cols.load(Ordering::Relaxed) as usize;
            let single_lay = stage::StageSlabLayout::for_format_ex(exec.geom, fmt.gpu_wire_format(), 1, g1_cols);
            unsafe {
                stage::repack_expert_node_range_to_b12x(
                    shard,
                    exec.geom,
                    &single_lay,
                    node,
                    global_eid,
                    0,
                    slab_base,
                    gu_b0 * row_gran,
                    gu_b1 * row_gran,
                    dn_b0 * row_gran,
                    dn_b1 * row_gran,
                );
            }
        }
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::RepackTpSingleExpert as u32 {
        let slab_base = exec.stage_slab_ptr.load(Ordering::Relaxed) as *mut u8;
        if !slab_base.is_null() {
            let shard = &exec.shards[node];
            let global_eid = exec.stage_experts[0] as usize;
            let tp_rank = exec.stage_tp_rank.load(Ordering::Relaxed) as usize;
            let tp_world = exec.stage_tp_world.load(Ordering::Relaxed).max(1) as usize;
            let g1_cols = if exec.stage_g1_cols.load(Ordering::Relaxed) == 1 { 1 } else { 2 };
            let inter_shard = exec.geom.inter / tp_world;
            let slice_geom = MoeGeometry { inter: inter_shard, ..exec.geom };
            let fmt = shard.expert_format(global_eid);
            let tp_layout = stage::StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, 1, g1_cols);
            let row_gran = 32usize;
            let gu_blks = shard.inter_per_node / row_gran;
            let gu_b0 = (lane * gu_blks) / exec.lanes_per_node;
            let gu_b1 = ((lane + 1) * gu_blks) / exec.lanes_per_node;
            let dn_blks = shard.hidden_per_node / row_gran;
            let dn_b0 = (lane * dn_blks) / exec.lanes_per_node;
            let dn_b1 = ((lane + 1) * dn_blks) / exec.lanes_per_node;
            unsafe {
                stage::repack_expert_tp_slice_shard_range_b12x_ex(
                    shard, exec.geom, &tp_layout, global_eid, 0, slab_base,
                    tp_rank, tp_world, gu_b0 * row_gran, gu_b1 * row_gran, dn_b0 * row_gran, dn_b1 * row_gran,
                );
            }
        }
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::UnpackSingleExpert as u32 {
        let slab_base = exec.stage_slab_ptr.load(Ordering::Relaxed) as *const u8;
        if !slab_base.is_null() {
            let shard = &exec.shards[node];
            let global_eid = exec.stage_experts[0] as usize;
            let layer_id = exec.unpack_layer_id.load(Ordering::Relaxed) as usize;
            let ram_slot = exec.unpack_ram_slot.load(Ordering::Relaxed) as u16;
            let dst_off = shard.slot_offset_for(layer_id, ram_slot);
            let fmt = shard.expert_format(global_eid);
            let row_gran = if fmt != ExpertFormat::Mxfp4Block32
                && (shard.inter_per_node % 16) == 0
                && (shard.hidden_per_node % 16) == 0
            {
                16usize
            } else {
                32usize
            };
            let gu_blks = shard.inter_per_node / row_gran;
            let gu_b0 = (lane * gu_blks) / exec.lanes_per_node;
            let gu_b1 = ((lane + 1) * gu_blks) / exec.lanes_per_node;
            let dn_blks = shard.hidden_per_node / row_gran;
            let dn_b0 = (lane * dn_blks) / exec.lanes_per_node;
            let dn_b1 = ((lane + 1) * dn_blks) / exec.lanes_per_node;
            let g1_cols = exec.stage_g1_cols.load(Ordering::Relaxed) as usize;
            unsafe {
                stage::unpack_expert_node_range_from_slab_ex(
                    shard,
                    exec.geom,
                    fmt,
                    1,
                    g1_cols,
                    0,
                    slab_base,
                    dst_off,
                    gu_b0 * row_gran,
                    gu_b1 * row_gran,
                    dn_b0 * row_gran,
                    dn_b1 * row_gran,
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
        let pl = job_lanes;
        if lane >= pl {
            return;
        }
        let total_active_lanes = (exec.num_nodes * pl) as u32;
        let cnt = exec.prestash_count.load(Ordering::Relaxed) as usize;
        let shard = &exec.shards[node];
        const STRIPE: usize = 8192; // check abort every 8 KiB (~1.5-2 us) for crisp zero-stall abort without breaking HW prefetcher
        'outer: for k in 0..cnt {
            if exec.abort_prestash.load(Ordering::Relaxed) {
                break;
            }
            let eid = exec.prestash_experts[k] as usize;
            if !shard.is_ram_resident(eid) {
                exec.record_prestash_expert_lane_done(k, total_active_lanes);
                continue;
            }
            let bytes = shard.total_expert_bytes(eid);
            let chunk = ((bytes / pl) + 255) & !255;
            let start = lane * chunk;
            let end = (start + chunk).min(bytes);
            if start < end {
                let mut cur = start;
                while cur < end {
                    if exec.abort_prestash.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    let step = (end - cur).min(STRIPE);
                    unsafe {
                        let p = shard.raw_slot_ptr(eid).add(cur);
                        *blackhole ^= prestash_range_into_l3(p, step);
                    }
                    cur += step;
                }
            }
            exec.record_prestash_expert_lane_done(k, total_active_lanes);
        }
        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == (pl as u32) {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
        return;
    }

    if kind == TaskKind::MoeForward as u32 {
        let n_groups = exec.num_groups.load(Ordering::Relaxed) as usize;
        let use_nta_cfg = exec.use_nta_for_cold.load(Ordering::Relaxed);
        let batch_nta = exec.batch_stream_nta.load(Ordering::Relaxed);
        let lanes_usize = job_lanes;
        let lanes = job_lanes as u32;
        if lane >= lanes_usize {
            if cold_io_pass1 && lane == lanes_usize {
                let mut err = 0i32;
                let ops = unsafe { &*exec.cold_io_ops[node].get() };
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
                            let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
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
                exec.cold_io_err[node].store(err, Ordering::Relaxed);
                exec.node_cold_io_done_seq[node].0.store(seq, Ordering::Release);
            }
            return;
        }
        let static_part = exec.use_static_partition.load(Ordering::Relaxed);
        let span_mode = exec.batch_span_mode.load(Ordering::Relaxed);

        // --- Phase A: Gate/Up + GatedAct ---
        let total_gu_rows = n_groups * i_n;
        if static_part {
            let mut q = exec.phase_a_lane_q[node][lane].load(Ordering::Relaxed) as usize;
            let q_end = exec.phase_a_lane_q[node][lane + 1].load(Ordering::Relaxed) as usize;
            while q < q_end {
                let g = q / i_n;
                let r0 = q % i_n;
                let r1 = (r0 + (q_end - q)).min(i_n);
                let grp = &exec.groups[g];
                let use_nta = batch_nta || (use_nta_cfg && (grp.is_l3_hot == 0));
                unsafe {
                    dispatch_gate_up(exec, node, grp, r0, r1, use_nta);
                }
                q += r1 - r0;
            }
        } else if span_mode {
            while let Some((mut q, q_end)) =
                claim_guided_capped(&exec.node_phase_a_next[node].0, total_gu_rows, 16, 32, 4, lanes_usize)
            {
                while q < q_end {
                    let g = q / i_n;
                    let r0 = q % i_n;
                    let r1 = (r0 + (q_end - q)).min(i_n);
                    let span = &exec.batch_spans[g];
                    let use_nta = batch_nta || (use_nta_cfg && (span.is_l3_hot == 0));
                    unsafe {
                        dispatch_gate_up_span(exec, node, span, r0, r1, use_nta);
                    }
                    q += r1 - r0;
                }
            }
        } else {
            while let Some((mut q, q_end)) =
                claim_guided(&exec.node_phase_a_next[node].0, total_gu_rows, 16, 4, lanes_usize)
            {
                while q < q_end {
                    let g = q / i_n;
                    let r0 = q % i_n;
                    let r1 = (r0 + (q_end - q)).min(i_n);
                    let grp = &exec.groups[g];
                    let use_nta = batch_nta || (use_nta_cfg && (grp.is_l3_hot == 0));
                    unsafe {
                        dispatch_gate_up(exec, node, grp, r0, r1, use_nta);
                    }
                    q += r1 - r0;
                }
            }
        }

        // 2-level hierarchical Phase A barrier: ONLY the node leader (last local lane) polls the
        // 7 remote NUMA nodes across XGMI, then releases sibling lanes via CCD-local L3! (8x less XGMI traffic!)
        if exec.node_phase_a_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_a_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_phase_a_seq[node].0.store(seq, Ordering::Release);
            for other in 0..exec.num_nodes {
                if other != node {
                    while exec.node_phase_a_seq[other].0.load(Ordering::Acquire) < seq {
                        std::hint::spin_loop();
                    }
                }
            }
            exec.node_phase_a_all_seq[node].0.store(seq, Ordering::Release);
        } else {
            while exec.node_phase_a_all_seq[node].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }

        // --- Phase B: Down projection (race-free, zero-RFO, active-token-aware BF16 pack!) ---
        let h = exec.geom.hidden;
        let out_ptr = exec.out_f32.load(Ordering::Relaxed) as *mut f32;
        let out_bf16_ptr = exec.out_bf16.load(Ordering::Relaxed) as *mut u16;
        let n_tok = exec.num_tokens_active.load(Ordering::Relaxed) as usize;
        let mask0 = exec.active_tok_mask[0].load(Ordering::Relaxed);
        let mask1 = exec.active_tok_mask[1].load(Ordering::Relaxed);
        let mask2 = exec.active_tok_mask[2].load(Ordering::Relaxed);
        let mask3 = exec.active_tok_mask[3].load(Ordering::Relaxed);
        let tok_active = |t: usize| -> bool {
            let m = match t >> 6 {
                0 => mask0,
                1 => mask1,
                2 => mask2,
                3 => mask3,
                _ => 0,
            };
            (m & (1u64 << (t & 63))) != 0
        };

        let skip_inactive_zero = exec.skip_inactive_zero.load(Ordering::Relaxed);
        let all_active = exec.all_tokens_active.load(Ordering::Relaxed);
        let zero_f32 = exec.phase_b_zero_f32.load(Ordering::Relaxed);
        let is_active = |t: usize| -> bool { all_active || tok_active(t) };
        let run_phase_b_slice = |r0: usize, r1: usize| {
            let out_col = h_col_off + r0;
            let width = r1 - r0;
            if n_tok == 0 || width == 0 {
                return;
            }
            // P1-1: Multi-wave safe 24 KiB core-private L1D stack accumulator (`<= 6144` f32s)
            // + width-agnostic 768 KiB core-private L2 accumulator (`<= 196_608` f32s).
            // Eliminates cross-NUMA xGMI RMW on `c=1..24` decode & medium batch prefill AND
            // skips dead `40~48 MiB` `out_ptr` FP32 writeback whenever `!out_bf16_ptr.is_null()`!
            const L1_MAX_ELEMS: usize = 6144;
            const L2_MAX_ELEMS: usize = 196_608;
            let need = n_tok.saturating_mul(width);
            let fits_l1d = n_tok <= 256 && need <= L1_MAX_ELEMS;
            let fits_l2 = !fits_l1d && need <= L2_MAX_ELEMS;

            if fits_l1d {
                let mut local_buf = std::mem::MaybeUninit::<[f32; L1_MAX_ELEMS]>::uninit();
                let lp = local_buf.as_mut_ptr() as *mut f32;
                unsafe {
                    for t in 0..n_tok {
                        if is_active(t) {
                            if zero_f32 || out_ptr.is_null() {
                                ptr::write_bytes(lp.add(t * width), 0, width);
                            } else {
                                ptr::copy_nonoverlapping(out_ptr.add(t * h + out_col), lp.add(t * width), width);
                            }
                        } else if !out_bf16_ptr.is_null() && !skip_inactive_zero {
                            ptr::write_bytes(out_bf16_ptr.add(t * h + out_col), 0, width);
                        }
                    }
                    if span_mode {
                        for g in 0..n_groups {
                            let span = &exec.batch_spans[g];
                            let use_nta = batch_nta || (use_nta_cfg && (span.is_l3_hot == 0));
                            dispatch_down_span(exec, node, span, r0, r1, lp, width, 0, use_nta);
                        }
                    } else {
                        for g in 0..n_groups {
                            let grp = &exec.groups[g];
                            let use_nta = batch_nta || (use_nta_cfg && (grp.is_l3_hot == 0));
                            dispatch_down(exec, node, grp, r0, r1, lp, width, 0, use_nta);
                        }
                    }
                    if !out_bf16_ptr.is_null() {
                        for t in 0..n_tok {
                            if is_active(t) {
                                pack_f32_to_bf16_avx512(
                                    lp.add(t * width),
                                    out_bf16_ptr.add(t * h + out_col),
                                    width,
                                );
                            }
                        }
                    } else if !out_ptr.is_null() {
                        for t in 0..n_tok {
                            if is_active(t) {
                                ptr::copy_nonoverlapping(lp.add(t * width), out_ptr.add(t * h + out_col), width);
                            }
                        }
                    }
                }
                return;
            }

            if fits_l2 {
                thread_local! {
                    static BATCH_PHASE_B_BUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                BATCH_PHASE_B_BUF.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    if buf.len() < need {
                        buf.resize(need, 0.0);
                    }
                    let lp = buf.as_mut_ptr();
                    unsafe {
                        if all_active {
                            ptr::write_bytes(lp, 0, need);
                        } else {
                            for t in 0..n_tok {
                                if is_active(t) {
                                    ptr::write_bytes(lp.add(t * width), 0, width);
                                } else if !out_bf16_ptr.is_null() && !skip_inactive_zero {
                                    ptr::write_bytes(out_bf16_ptr.add(t * h + out_col), 0, width);
                                }
                            }
                        }
                        if span_mode {
                            for g in 0..n_groups {
                                let span = &exec.batch_spans[g];
                                let use_nta = batch_nta || (use_nta_cfg && (span.is_l3_hot == 0));
                                dispatch_down_span(exec, node, span, r0, r1, lp, width, 0, use_nta);
                            }
                        } else {
                            for g in 0..n_groups {
                                let grp = &exec.groups[g];
                                let use_nta = batch_nta || (use_nta_cfg && (grp.is_l3_hot == 0));
                                dispatch_down(exec, node, grp, r0, r1, lp, width, 0, use_nta);
                            }
                        }
                        if zero_f32 {
                            if !out_bf16_ptr.is_null() {
                                for t in 0..n_tok {
                                    if is_active(t) {
                                        pack_f32_to_bf16_avx512(
                                            lp.add(t * width),
                                            out_bf16_ptr.add(t * h + out_col),
                                            width,
                                        );
                                    }
                                }
                            } else if !out_ptr.is_null() {
                                for t in 0..n_tok {
                                    if is_active(t) {
                                        ptr::copy_nonoverlapping(lp.add(t * width), out_ptr.add(t * h + out_col), width);
                                    }
                                }
                            }
                        } else if !out_bf16_ptr.is_null() {
                            for t in 0..n_tok {
                                if is_active(t) {
                                    let src = lp.add(t * width);
                                    if !out_ptr.is_null() {
                                        let prev = out_ptr.add(t * h + out_col);
                                        for c in 0..width {
                                            *src.add(c) += *prev.add(c);
                                        }
                                    }
                                    pack_f32_to_bf16_avx512(src, out_bf16_ptr.add(t * h + out_col), width);
                                }
                            }
                        } else if !out_ptr.is_null() {
                            for t in 0..n_tok {
                                if is_active(t) {
                                    let dst = out_ptr.add(t * h + out_col);
                                    let src = lp.add(t * width);
                                    for c in 0..width {
                                        *dst.add(c) += *src.add(c);
                                    }
                                }
                            }
                        }
                    }
                });
                return;
            }

            if zero_f32 {
                unsafe {
                    for t in 0..n_tok {
                        if is_active(t) {
                            ptr::write_bytes(out_ptr.add(t * h + out_col), 0, width);
                        } else if !out_bf16_ptr.is_null() && !skip_inactive_zero {
                            // Zero inactive token directly in BF16 output for legacy Cores without `flags & 2`.
                            ptr::write_bytes(out_bf16_ptr.add(t * h + out_col), 0, width);
                        }
                    }
                }
            } else if !out_bf16_ptr.is_null() && !skip_inactive_zero {
                unsafe {
                    for t in 0..n_tok {
                        if !is_active(t) {
                            ptr::write_bytes(out_bf16_ptr.add(t * h + out_col), 0, width);
                        }
                    }
                }
            }
            if span_mode {
                for g in 0..n_groups {
                    let span = &exec.batch_spans[g];
                    let use_nta = batch_nta || (use_nta_cfg && (span.is_l3_hot == 0));
                    unsafe {
                        dispatch_down_span(exec, node, span, r0, r1, out_ptr, h, out_col, use_nta);
                    }
                }
            } else {
                for g in 0..n_groups {
                    let grp = &exec.groups[g];
                    let use_nta = batch_nta || (use_nta_cfg && (grp.is_l3_hot == 0));
                    unsafe {
                        dispatch_down(exec, node, grp, r0, r1, out_ptr, h, out_col, use_nta);
                    }
                }
            }
            if !out_bf16_ptr.is_null() {
                unsafe {
                    for t in 0..n_tok {
                        if is_active(t) {
                            pack_f32_to_bf16_avx512(
                                out_ptr.add(t * h + out_col),
                                out_bf16_ptr.add(t * h + out_col),
                                width,
                            );
                        }
                    }
                }
            }
        };

        if static_part {
            let r0 = exec.phase_b_lane_r[node][lane].load(Ordering::Relaxed) as usize;
            let r1 = exec.phase_b_lane_r[node][lane + 1].load(Ordering::Relaxed) as usize;
            let mut r = r0;
            while r < r1 {
                let rend = (r + 96).min(r1);
                run_phase_b_slice(r, rend);
                r = rend;
            }
        } else if all_active && n_tok > 64 && (h_n % 4) == 0 {
            // Static balanced 4-row-aligned contiguous column bands tiled into L1D/L2 slices:
            // `T <= 256` uses 16-col slices (`<= 16 KiB` L1D!), `T <= 2048` uses 32-col slices (L2).
            let quads = h_n / 4;
            let q0 = (lane * quads) / lanes_usize;
            let q1 = ((lane + 1) * quads) / lanes_usize;
            let mut r = q0 * 4;
            let band_end = if lane + 1 == lanes_usize { h_n } else { q1 * 4 };
            let slice_w = if n_tok <= 256 { 16 } else if n_tok <= 2048 { 32 } else { 16 };
            while r < band_end {
                let rend = (r + slice_w).min(band_end);
                run_phase_b_slice(r, rend);
                r = rend;
            }
        } else {
            let min_chunk = if n_tok > 64 && (h_n % 16) == 0 { 16 } else { 4 };
            while let Some((r0, r1)) =
                claim_guided(&exec.node_phase_b_next[node].0, h_n, 32, min_chunk, lanes_usize)
            {
                let mut r = r0;
                while r < r1 {
                    let rend = (r + 96).min(r1);
                    run_phase_b_slice(r, rend);
                    r = rend;
                }
            }
        }

        if exec.node_phase_b_done_lanes[node].0.fetch_add(1, Ordering::AcqRel) + 1 == lanes {
            exec.node_phase_b_done_lanes[node].0.store(0, Ordering::Relaxed);
            exec.node_done_seq[node].0.store(seq, Ordering::Release);
        }
    }
}

#[inline]
fn futex_wake_all(ftx: &AlignedAtomicU32) {
    #[cfg(target_os = "linux")]
    unsafe {
        const FUTEX_WAKE_PRIVATE: libc::c_int = libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG;
        libc::syscall(
            libc::SYS_futex,
            &ftx.0 as *const AtomicU32,
            FUTEX_WAKE_PRIVATE,
            i32::MAX,
            0usize,
            0usize,
            0usize,
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ftx;
    }
}

#[inline]
fn futex_wait_val(ftx: &AlignedAtomicU32, expected: u32) {
    #[cfg(target_os = "linux")]
    unsafe {
        const FUTEX_WAIT_PRIVATE: libc::c_int = libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG;
        libc::syscall(
            libc::SYS_futex,
            &ftx.0 as *const AtomicU32,
            FUTEX_WAIT_PRIVATE,
            expected,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ftx, expected);
        std::thread::yield_now();
    }
}

fn worker_main(exec: Arc<SharedExec>, node: usize, lane: usize, cpu: usize) {
    pin_current_thread(cpu);
    let mut last_packed = 0u64;
    let mut blackhole = 0u64;
    let park_after = idle_park_window();

    loop {
        let mut packed = exec.job_seq.0.load(Ordering::Acquire);
        if packed == last_packed {
            let mut idle_since: Option<Instant> = None;
            let mut spins = 0u32;
            while packed == last_packed {
                if exec.shutdown.load(Ordering::Acquire) {
                    std::hint::black_box(blackhole);
                    return;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 4095) == 0 {
                    if let Some(win) = park_after {
                        let t0 = *idle_since.get_or_insert_with(Instant::now);
                        if t0.elapsed() >= win {
                            let fval = exec.worker_futex.0.load(Ordering::Acquire);
                            exec.sleeping_workers.0.fetch_add(1, Ordering::SeqCst);
                            packed = exec.job_seq.0.load(Ordering::SeqCst);
                            if packed != last_packed || exec.shutdown.load(Ordering::SeqCst) {
                                exec.sleeping_workers.0.fetch_sub(1, Ordering::AcqRel);
                                break;
                            }
                            futex_wait_val(&exec.worker_futex, fval);
                            exec.sleeping_workers.0.fetch_sub(1, Ordering::AcqRel);
                            idle_since = None;
                            spins = 0;
                        }
                    }
                }
                packed = exec.job_seq.0.load(Ordering::Acquire);
            }
        }
        if packed == last_packed && exec.shutdown.load(Ordering::Acquire) {
            std::hint::black_box(blackhole);
            return;
        }
        last_packed = packed;
        let (seq, job_lanes, kind, cold_io_pass1) = unpack_job(packed);
        run_worker_job(&exec, node, lane, seq, job_lanes, kind, cold_io_pass1, &mut blackhole);
    }
}

/// Elastic SMT sibling worker (`lane >= base_lanes`): stays hot-spinning across consecutive
/// compute-heavy `c=2/c=4` steps (covering the ~4.3 ms DSpark inter-step gap with ZERO futex storms!),
/// then parks in `FUTEX_WAIT_PRIVATE` after `park_after_ms` (default 15 ms) of `c=1`/idle so physical cores
/// keep 100% uncontested DDR5 memory bandwidth and turbo headroom (0 lost wakeups via SeqCst Dekker check).
fn smt_worker_main(exec: Arc<SharedExec>, node: usize, lane: usize, cpu: usize) {
    pin_current_thread(cpu);
    let mut last_packed = 0u64;
    let mut blackhole = 0u64;
    let park_after = std::time::Duration::from_millis(
        std::env::var("XFLARE_SMT_PARK_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(15)
            .clamp(1, 200),
    );

    loop {
        let mut packed = exec.smt_job_seq.0.load(Ordering::Acquire);
        if packed == last_packed {
            let mut idle_since: Option<std::time::Instant> = None;
            let mut spins = 0u32;
            while packed == last_packed {
                if exec.shutdown.load(Ordering::Acquire) {
                    std::hint::black_box(blackhole);
                    return;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 4095) == 0 {
                    let t0 = *idle_since.get_or_insert_with(std::time::Instant::now);
                    if t0.elapsed() >= park_after {
                        let fval = exec.smt_futex.0.load(Ordering::Acquire);
                        exec.smt_parked.0.fetch_add(1, Ordering::SeqCst);
                        packed = exec.smt_job_seq.0.load(Ordering::SeqCst);
                        if packed != last_packed || exec.shutdown.load(Ordering::SeqCst) {
                            exec.smt_parked.0.fetch_sub(1, Ordering::AcqRel);
                            break;
                        }
                        futex_wait_val(&exec.smt_futex, fval);
                        exec.smt_parked.0.fetch_sub(1, Ordering::AcqRel);
                        idle_since = None;
                        spins = 0;
                    }
                }
                packed = exec.smt_job_seq.0.load(Ordering::Acquire);
            }
        }
        if packed == last_packed && exec.shutdown.load(Ordering::Acquire) {
            std::hint::black_box(blackhole);
            return;
        }
        last_packed = packed;
        let (seq, job_lanes, kind, cold_io_pass1) = unpack_job(packed);
        run_worker_job(&exec, node, lane, seq, job_lanes, kind, cold_io_pass1, &mut blackhole);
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
    /// Helios native `CUcontext` handle (`manifest.context`) so all XFlare DMA streams share Helios's
    /// single GPU context (0 = fallback to `cuPointerGetAttribute` / primary context).
    pub cuda_context: usize,
    /// Optional flag signaled once eager CUDA stream/slab initialization completes before serving.
    pub cuda_ready: Option<Arc<AtomicBool>>,
    /// Tensor-parallel world size (`1` = TP1 default, `2` = TP2, `4` = TP4).
    pub tp_world: usize,
    /// Peer TP rank descriptors (`rank 1..tp_world-1`) for lockstep swapping & parallel Stage-DMA.
    pub tp_peers: Vec<swap::TpPeerRankDesc>,
    /// Optional preferred local NUMA node for Rank 0 Stage-DMA host slabs (`None` = default).
    pub rank0_numa_node: Option<usize>,
    /// Optional per-layer initial hot expert IDs from `xflare_hot_init.json` to pre-seed Host-RAM cold tile mirror.
    pub initial_hot_eids: Option<Vec<Vec<u16>>>,
    /// Optional per-layer Zipf cold expert rank ordering from `xflare_hot_init.json` matching `register_layer_map`.
    pub cold_rank_order: Option<Vec<Vec<u16>>>,
    /// Stage-DMA tile width from `xflare_hot_init.json` (default: 32).
    pub stage_tile_experts: usize,
    /// Whether the Core was exported with `cpushare_prefill` (9-tile GPU snake + 2-tile CPU tail).
    pub cpushare_prefill: bool,
    /// Optional binary little-endian `i32` workspace repository token file for static `0-VmLck` REST retrieval.
    pub rest_repo_path: Option<std::path::PathBuf>,
}

pub type MoECpuConfig = MailboxServeConfig;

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
            cuda_context: 0,
            cuda_ready: None,
            tp_world: 1,
            tp_peers: Vec::new(),
            rank0_numa_node: None,
            initial_hot_eids: None,
            cold_rank_order: None,
            stage_tile_experts: stage::STAGE_TILE_EXPERTS,
            cpushare_prefill: false,
            rest_repo_path: None,
        }
    }
}

/// RAII guard for ABI v10.1 Decode Miss-GPU pinned 8-NUMA UVA weight slices (boot-time registration only!).
struct MissGpuPinner {
    _lib: *mut c_void,
    cu_mem_host_unregister: unsafe extern "C" fn(*mut c_void) -> i32,
    pinned_ptrs: Vec<*mut c_void>,
    mb_desc: *const mailbox::MissGpuDesc,
}

impl MissGpuPinner {
    fn try_init(
        shards: &[NodeWeightShard],
        geom: MoeGeometry,
        num_layers: usize,
        cuda_ctx: usize,
        mb: &mailbox::XFlareMailbox,
    ) -> Option<(Self, Vec<(usize, usize, u32)>)> {
        let max_steal: u32 = std::env::var("XFLARE_DECODE_MISS_GPU")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        if max_steal == 0 {
            return None;
        }
        if cuda_ctx == 0 {
            eprintln!("[xflare-miss-gpu] WARNING: cuda_ctx=0; disabled");
            return None;
        }
        let max_steal = max_steal.min(mailbox::MAX_MISS_GPU_SLOTS as u32);
        if shards.len() != 8
            || num_layers > mailbox::MAX_HOT_LAYERS
            || geom.num_experts > mailbox::MAX_MISS_GPU_EXPERTS
        {
            eprintln!(
                "[xflare-miss-gpu] WARNING: unsupported topology (shards={}, L={}, E={}); disabled",
                shards.len(), num_layers, geom.num_experts
            );
            return None;
        }
        let mut node_inter_start = [0u32; 8];
        let mut node_inter_count = [0u32; 8];
        let mut node_hidden_start = [0u32; 8];
        let mut node_hidden_count = [0u32; 8];
        let mut cur_i = 0usize;
        let mut cur_h = 0usize;
        for (n, sh) in shards.iter().enumerate() {
            node_inter_start[n] = cur_i as u32;
            node_inter_count[n] = sh.inter_per_node as u32;
            node_hidden_start[n] = cur_h as u32;
            node_hidden_count[n] = sh.hidden_per_node as u32;
            cur_i += sh.inter_per_node;
            cur_h += sh.hidden_per_node;
        }
        if cur_i != geom.inter || cur_h != geom.hidden {
            eprintln!(
                "[xflare-miss-gpu] WARNING: shard sum mismatch (sum_i={} vs {}, sum_h={} vs {}); disabled",
                cur_i, geom.inter, cur_h, geom.hidden
            );
            return None;
        }
        let pin_slots_cfg: usize = std::env::var("XFLARE_MISS_GPU_PIN_SLOTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(64);
        let min_u1: u32 = std::env::var("XFLARE_MISS_GPU_MIN_UNIQ1")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(9);
        let min_u2: u32 = std::env::var("XFLARE_MISS_GPU_MIN_UNIQ2")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(19);

        let mut node_gu_bytes = [0u32; 8];
        let mut node_stride = [0u32; 8];
        let mut target_layers: Vec<(usize, usize)> = Vec::new(); // (l, k_pin)
        let mut layer_meta: Vec<(usize, usize, u32)> = vec![(0, 0, 0); num_layers];
        for l in 0..num_layers {
            let gid0 = l * geom.num_experts;
            if gid0 >= shards[0].expert_fmt.len() {
                continue;
            }
            if shards[0].expert_fmt[gid0] != ExpertFormat::Nvfp4B12xBlock16 {
                continue;
            }
            let ram_slots = shards[0].layer_ram_slots.get(l).copied().unwrap_or(0) as usize;
            if ram_slots == 0 {
                continue;
            }
            let mut valid = true;
            for n in 0..8usize {
                let st = shards[n].layer_stride.get(l).copied().unwrap_or(0) as usize;
                let b = shards[n].layer_ram_base.get(l).copied().unwrap_or(0);
                let rs = shards[n].layer_ram_slots.get(l).copied().unwrap_or(0) as usize;
                if st == 0 || rs != ram_slots || (st & 4095) != 0 || (b & 4095) != 0 {
                    valid = false;
                    break;
                }
                if node_stride[n] == 0 {
                    node_stride[n] = st as u32;
                    node_gu_bytes[n] = shards[n].gu_bytes_lut[gid0];
                } else if node_stride[n] != st as u32 || node_gu_bytes[n] != shards[n].gu_bytes_lut[gid0] {
                    valid = false;
                    break;
                }
            }
            if !valid {
                eprintln!("[xflare-miss-gpu] WARNING: non-uniform layer {l} stride/slots; skipping");
                continue;
            }
            let k_pin = pin_slots_cfg.min(ram_slots);
            let base0 = shards[0].layer_ram_base[l];
            let stride0 = shards[0].layer_stride[l] as usize;
            layer_meta[l] = (base0, stride0, k_pin as u32);
            target_layers.push((l, k_pin));
        }
        if target_layers.is_empty() {
            eprintln!("[xflare-miss-gpu] WARNING: no eligible Nvfp4B12xBlock16 layers; disabled");
            return None;
        }

        type CuCtxSetCurrent = unsafe extern "C" fn(*mut c_void) -> i32;
        type CuMemHostRegister = unsafe extern "C" fn(*mut c_void, usize, u32) -> i32;
        type CuMemHostUnregister = unsafe extern "C" fn(*mut c_void) -> i32;
        type CuMemHostGetDevPtr = unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> i32;

        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
            if lib.is_null() {
                return None;
            }
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let p = libc::dlsym(lib, concat!($name, "\0").as_ptr() as *const i8);
                    if p.is_null() {
                        eprintln!("[xflare-miss-gpu] WARNING: dlsym({}) failed; disabled", $name);
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            let cu_ctx_set_current = sym!("cuCtxSetCurrent", CuCtxSetCurrent);
            let cu_mem_host_register = sym!("cuMemHostRegister_v2", CuMemHostRegister);
            let cu_mem_host_unregister = sym!("cuMemHostUnregister", CuMemHostUnregister);
            let cu_mem_host_get_dev_ptr = sym!("cuMemHostGetDevicePointer_v2", CuMemHostGetDevPtr);
            if cu_ctx_set_current(cuda_ctx as *mut c_void) != 0 {
                eprintln!("[xflare-miss-gpu] WARNING: cuCtxSetCurrent failed; disabled");
                return None;
            }

            let t0 = Instant::now();
            let desc_mut = &mb.miss_gpu as *const mailbox::MissGpuDesc as *mut mailbox::MissGpuDesc;
            let mut pinned_ptrs: Vec<*mut c_void> = Vec::with_capacity(8 * target_layers.len());
            let mut total_bytes: u64 = 0;
            for n in 0..8usize {
                for &(l, k_pin) in &target_layers {
                    let base_n = shards[n].layer_ram_base[l];
                    let pin_bytes = k_pin * (node_stride[n] as usize);
                    let host_ptr = shards[n].buf.ptr.add(base_n) as *mut c_void;
                    // CU_MEMHOSTREGISTER_PORTABLE (1) | CU_MEMHOSTREGISTER_DEVICEMAP (2) = 3
                    let rc = cu_mem_host_register(host_ptr, pin_bytes, 3u32);
                    if rc != 0 {
                        eprintln!(
                            "[xflare-miss-gpu] WARNING: cuMemHostRegister(node={n}, L={l}, bytes={pin_bytes}) failed rc={rc}; rolling back"
                        );
                        for p in pinned_ptrs {
                            let _ = cu_mem_host_unregister(p);
                        }
                        return None;
                    }
                    let mut dev_ptr: u64 = 0;
                    let rc2 = cu_mem_host_get_dev_ptr(&mut dev_ptr, host_ptr, 0u32);
                    if rc2 != 0 {
                        eprintln!(
                            "[xflare-miss-gpu] WARNING: cuMemHostGetDevicePointer failed rc={rc2}; rolling back"
                        );
                        let _ = cu_mem_host_unregister(host_ptr);
                        for p in pinned_ptrs {
                            let _ = cu_mem_host_unregister(p);
                        }
                        return None;
                    }
                    (*desc_mut).layer_node_base_uva[l * 8 + n] = dev_ptr;
                    pinned_ptrs.push(host_ptr);
                    total_bytes += pin_bytes as u64;
                }
            }

            for n in 0..8usize {
                (*desc_mut).shard_uva_base[n] = shards[n].buf.ptr as u64;
            }
            (*desc_mut).max_steal = max_steal;
            (*desc_mut).min_unique_for_1 = min_u1;
            (*desc_mut).min_unique_for_2 = min_u2;
            (*desc_mut).hidden = geom.hidden as u32;
            (*desc_mut).inter = geom.inter as u32;
            (*desc_mut).num_nodes = 8;
            (*desc_mut).inter_per_node = node_inter_count[0];
            (*desc_mut).hidden_per_node = node_hidden_count[0];
            (*desc_mut).gu_bytes_per_node = node_gu_bytes[0];
            (*desc_mut).dn_bytes_per_node = 0;
            (*desc_mut).node_inter_start = node_inter_start;
            (*desc_mut).node_inter_count = node_inter_count;
            (*desc_mut).node_hidden_start = node_hidden_start;
            (*desc_mut).node_hidden_count = node_hidden_count;
            (*desc_mut).node_gu_bytes = node_gu_bytes;
            (*desc_mut).node_stride = node_stride;
            (*desc_mut).active_layer = 0;
            (*desc_mut).load_done_seq.store(0, Ordering::Relaxed);
            (*desc_mut).load_block_counter.store(0, Ordering::Relaxed);
            (*desc_mut).steal_calls = 0;
            (*desc_mut).stolen_experts_total = 0;
            (*desc_mut).stolen_routes_total = 0;

            let mut pinned_experts = 0usize;
            for &(l, k_pin) in &target_layers {
                let (base0, stride0, _) = layer_meta[l];
                for e in 0..geom.num_experts {
                    let gid = l * geom.num_experts + e;
                    let off = shards[0].slot_byte_off[gid].load(Ordering::Relaxed);
                    let slot_val = if off >= base0 && off != usize::MAX {
                        let idx = (off - base0) / stride0;
                        if idx < k_pin {
                            pinned_experts += 1;
                            idx as u32
                        } else {
                            mailbox::MISS_GPU_UNPINNED
                        }
                    } else {
                        mailbox::MISS_GPU_UNPINNED
                    };
                    mb.miss_gpu.slot_page_off[l * mailbox::MAX_MISS_GPU_EXPERTS + e]
                        .store(slot_val, Ordering::Relaxed);
                }
            }
            mb.miss_gpu.enabled.store(1, Ordering::Release);
            eprintln!(
                "[xflare-miss-gpu] Activated ABI v10.1 Scheme-B Decode Miss-GPU (max_steal={}, min_u1={}, min_u2={}, pin_slots={}/L, {} experts / {:.2} GiB UVA pinned in {:.2}s)",
                max_steal,
                min_u1,
                min_u2,
                pin_slots_cfg,
                pinned_experts,
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64(),
            );
            Some((
                Self {
                    _lib: lib,
                    cu_mem_host_unregister,
                    pinned_ptrs,
                    mb_desc: &mb.miss_gpu as *const mailbox::MissGpuDesc,
                },
                layer_meta,
            ))
        }
    }
}

impl Drop for MissGpuPinner {
    fn drop(&mut self) {
        unsafe {
            if !self.mb_desc.is_null() {
                (*self.mb_desc).enabled.store(0, Ordering::Release);
            }
            for &p in &self.pinned_ptrs {
                let _ = (self.cu_mem_host_unregister)(p);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct TpRepackJob {
    shards_ptr: *const NodeWeightShard,
    shards_len: usize,
    geom: MoeGeometry,
    layout: stage::StageSlabLayout,
    tp_rank: usize,
    tp_world: usize,
    slab_addr: usize,
    jobs_ptr: *const (usize, usize),
    jobs_len: usize,
    active_workers: usize,
    numa_local_mode: bool,
    g1_cols: usize,
}

struct TpRepackPoolShared {
    epoch: AtomicU64,
    done: AtomicUsize,
    futex: AlignedAtomicU32,
    parked: AlignedAtomicU32,
    job: std::cell::UnsafeCell<TpRepackJob>,
}

unsafe impl Sync for TpRepackPoolShared {}
unsafe impl Send for TpRepackPoolShared {}

/// Persistent pre-pinned thread pool for lock-free Stage-DMA repacking.
/// Supports both TP-slice repacking (`new`) and 8-NUMA × 8-lane zero-cross-NUMA full-expert
/// repacking (`new_numa_local`, parking in `FUTEX_WAIT_PRIVATE` with 0.000% CPU during Decode!).
pub struct TpRepackPool {
    shared: Arc<TpRepackPoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
    epoch: u64,
    numa_nodes: usize,
    lanes_per_node: usize,
}

impl TpRepackPool {
    pub fn new(worker_cpus: &[usize]) -> Self {
        let n_workers = worker_cpus.len().clamp(1, 24);
        let dummy = TpRepackJob {
            shards_ptr: std::ptr::null(),
            shards_len: 0,
            geom: MoeGeometry { hidden: 64, inter: 64, num_experts: 1, act: GatedAct::SwiGlu },
            layout: stage::StageSlabLayout::for_mxfp4_b12x_slice(256, 256, stage::STAGE_TILE_EXPERTS),
            tp_rank: 0,
            tp_world: 1,
            slab_addr: 0,
            jobs_ptr: std::ptr::null(),
            jobs_len: 0,
            active_workers: 0,
            numa_local_mode: false,
            g1_cols: 2,
        };
        let shared = Arc::new(TpRepackPoolShared {
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            futex: AlignedAtomicU32(AtomicU32::new(0)),
            parked: AlignedAtomicU32(AtomicU32::new(0)),
            job: std::cell::UnsafeCell::new(dummy),
        });
        let mut handles = Vec::with_capacity(n_workers);
        for tid in 0..n_workers {
            let cpu_opt = worker_cpus.get(tid).copied();
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("xflare-tprepack-{tid}"))
                .spawn(move || {
                    if let Some(c) = cpu_opt {
                        pin_current_thread(c);
                    }
                    let mut seen_gen = 0u64;
                    let mut idle_spins = 0u32;
                    loop {
                        let g = sh.epoch.load(Ordering::Acquire);
                        if g == u64::MAX {
                            break;
                        }
                        if g == seen_gen {
                            idle_spins = idle_spins.saturating_add(1);
                            if idle_spins > 400_000 {
                                thread::sleep(Duration::from_micros(200));
                            } else {
                                std::hint::spin_loop();
                            }
                            continue;
                        }
                        idle_spins = 0;
                        seen_gen = g;
                        let job = unsafe { *sh.job.get() };
                        if tid < job.active_workers {
                            let shards = unsafe { std::slice::from_raw_parts(job.shards_ptr, job.shards_len) };
                            let jobs = unsafe { std::slice::from_raw_parts(job.jobs_ptr, job.jobs_len) };
                            let a = (tid * jobs.len()) / job.active_workers;
                            let b = ((tid + 1) * jobs.len()) / job.active_workers;
                            for &(slot, gid) in &jobs[a..b] {
                                unsafe {
                                    stage::repack_expert_tp_slice_b12x_ex(
                                        shards, job.geom, &job.layout, gid, slot,
                                        job.slab_addr as *mut u8, job.tp_rank, job.tp_world,
                                    );
                                }
                            }
                            sh.done.fetch_add(1, Ordering::Release);
                        }
                    }
                })
                .expect("spawn xflare-tprepack worker");
            handles.push(h);
        }
        Self {
            shared,
            handles,
            epoch: 0,
            numa_nodes: 0,
            lanes_per_node: 0,
        }
    }

    /// Spawn NUMA-local repack workers pinned in REVERSE physical-core order (`[phys-1, phys-2, ..., 0]`).
    /// When `BatchPrefillDma` yields the top `3` physical cores/node (`[0..5]` active, `[5,6,7]` free),
    /// `repack_tile_range_capped(..., 3)` wakes ONLY lanes `0..3` pinned to `[7,6,5]` (ZERO core overlap,
    /// ZERO Linux CFS preemption convoy!), while idle `Stage-DMA` uses all `8` physical cores `[7..0]`!
    pub fn new_numa_local_reversed(
        tp_topo: &NumaTopology,
        num_shards: usize,
        phys_lanes_per_node: usize,
    ) -> Self {
        Self::new_numa_local_ex(tp_topo, num_shards, phys_lanes_per_node, true, usize::MAX)
    }

    pub fn new_numa_local(
        tp_topo: &NumaTopology,
        num_shards: usize,
        phys_lanes_per_node: usize,
        pin_physical: bool,
    ) -> Self {
        Self::new_numa_local_ex(tp_topo, num_shards, phys_lanes_per_node, pin_physical, 0)
    }

    fn new_numa_local_ex(
        tp_topo: &NumaTopology,
        num_shards: usize,
        phys_lanes_per_node: usize,
        pin_physical: bool,
        lane_cpu_offset: usize,
    ) -> Self {
        let numa_nodes = num_shards.min(tp_topo.node_cpus.len()).max(1);
        let lanes_per_node = phys_lanes_per_node.clamp(1, 16);
        let n_workers = numa_nodes * lanes_per_node;
        let dummy = TpRepackJob {
            shards_ptr: std::ptr::null(),
            shards_len: 0,
            geom: MoeGeometry { hidden: 64, inter: 64, num_experts: 1, act: GatedAct::SwiGlu },
            layout: stage::StageSlabLayout::for_mxfp4_b12x_slice(256, 256, stage::STAGE_TILE_EXPERTS),
            tp_rank: 0,
            tp_world: 1,
            slab_addr: 0,
            jobs_ptr: std::ptr::null(),
            jobs_len: 0,
            active_workers: 0,
            numa_local_mode: true,
            g1_cols: 2,
        };
        let shared = Arc::new(TpRepackPoolShared {
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            futex: AlignedAtomicU32(AtomicU32::new(0)),
            parked: AlignedAtomicU32(AtomicU32::new(0)),
            job: std::cell::UnsafeCell::new(dummy),
        });
        let mut handles = Vec::with_capacity(n_workers);
        let park_win = Duration::from_millis(5);
        for node in 0..numa_nodes {
            let n_cpus = tp_topo.node_cpus.get(node).cloned().unwrap_or_default();
            for lane in 0..lanes_per_node {
                let cpu_opt = if pin_physical {
                    if lane_cpu_offset == usize::MAX {
                        let top = lanes_per_node.min(n_cpus.len());
                        n_cpus.get(top.saturating_sub(1 + lane)).copied()
                    } else {
                        n_cpus.get(lane_cpu_offset + lane).copied()
                    }
                } else {
                    None
                };
                let aff_cpus = n_cpus.clone();
                let sh = Arc::clone(&shared);
                let h = thread::Builder::new()
                    .name(format!("xflare-r0rep-n{node}l{lane}"))
                    .spawn(move || {
                        if let Some(c) = cpu_opt {
                            pin_current_thread(c);
                        } else if !aff_cpus.is_empty() {
                            set_thread_affinity_cpus(&aff_cpus);
                        }
                        let mut seen_gen = 0u64;
                        let mut spins = 0u32;
                        let mut idle_since: Option<Instant> = None;
                        loop {
                            let mut g = sh.epoch.load(Ordering::Acquire);
                            if g == seen_gen {
                                while g == seen_gen {
                                    std::hint::spin_loop();
                                    spins = spins.wrapping_add(1);
                                    if (spins & 4095) == 0 {
                                        let t0 = *idle_since.get_or_insert_with(Instant::now);
                                        if t0.elapsed() >= park_win {
                                            let fval = sh.futex.0.load(Ordering::Acquire);
                                            sh.parked.0.fetch_add(1, Ordering::SeqCst);
                                            g = sh.epoch.load(Ordering::SeqCst);
                                            if g != seen_gen {
                                                sh.parked.0.fetch_sub(1, Ordering::AcqRel);
                                                break;
                                            }
                                            futex_wait_val(&sh.futex, fval);
                                            sh.parked.0.fetch_sub(1, Ordering::AcqRel);
                                            idle_since = None;
                                            spins = 0;
                                        }
                                    }
                                    g = sh.epoch.load(Ordering::Acquire);
                                }
                            }
                            if g == u64::MAX {
                                break;
                            }
                            idle_since = None;
                            spins = 0;
                            seen_gen = g;
                            let job = unsafe { *sh.job.get() };
                            if job.numa_local_mode && lane < job.active_workers {
                                let shards = unsafe { std::slice::from_raw_parts(job.shards_ptr, job.shards_len) };
                                let jobs = unsafe { std::slice::from_raw_parts(job.jobs_ptr, job.jobs_len) };
                                let mut s_node = node;
                                while s_node < shards.len() {
                                    let shard = &shards[s_node];
                                    let mut idx = lane;
                                    while idx < jobs.len() {
                                        let (slot, gid) = jobs[idx];
                                        let fmt_layout = stage::StageSlabLayout::for_format_ex(
                                            job.geom,
                                            shard.expert_format(gid),
                                            stage::STAGE_TILE_EXPERTS,
                                            job.g1_cols,
                                        );
                                        unsafe {
                                            stage::repack_expert_node_to_b12x(
                                                shard,
                                                job.geom,
                                                &fmt_layout,
                                                s_node,
                                                gid,
                                                slot,
                                                job.slab_addr as *mut u8,
                                            );
                                        }
                                        idx += job.active_workers;
                                    }
                                    s_node += numa_nodes;
                                }
                                sh.done.fetch_add(1, Ordering::Release);
                            }
                        }
                    })
                    .expect("spawn xflare-r0rep worker");
                handles.push(h);
            }
        }
        Self {
            shared,
            handles,
            epoch: 0,
            numa_nodes,
            lanes_per_node,
        }
    }

    #[inline]
    pub fn repack_tile_range(
        &mut self,
        shards: &[NodeWeightShard],
        geom: MoeGeometry,
        tp_rank: usize,
        tp_world: usize,
        ids: &[u16; stage::STAGE_TILE_EXPERTS],
        s0: usize,
        s1: usize,
        slab_base: *mut u8,
    ) {
        self.repack_tile_range_ex(shards, geom, tp_rank, tp_world, ids, s0, s1, slab_base, 2);
    }

    #[inline]
    pub fn repack_tile_range_ex(
        &mut self,
        shards: &[NodeWeightShard],
        geom: MoeGeometry,
        tp_rank: usize,
        tp_world: usize,
        ids: &[u16; stage::STAGE_TILE_EXPERTS],
        s0: usize,
        s1: usize,
        slab_base: *mut u8,
        g1_cols: usize,
    ) {
        self.repack_tile_range_capped(shards, geom, tp_rank, tp_world, ids, s0, s1, slab_base, g1_cols, self.lanes_per_node);
    }

    pub fn repack_tile_range_capped(
        &mut self,
        shards: &[NodeWeightShard],
        geom: MoeGeometry,
        tp_rank: usize,
        tp_world: usize,
        ids: &[u16; stage::STAGE_TILE_EXPERTS],
        s0: usize,
        s1: usize,
        slab_base: *mut u8,
        g1_cols: usize,
        max_lanes: usize,
    ) {
        let mut jobs_buf = [(0usize, 0usize); stage::STAGE_TILE_EXPERTS];
        let mut n_jobs = 0usize;
        for slot in s0..s1.min(stage::STAGE_TILE_EXPERTS) {
            let gid = ids[slot];
            if gid != u16::MAX {
                jobs_buf[n_jobs] = (slot, gid as usize);
                n_jobs += 1;
            }
        }
        if n_jobs == 0 {
            return;
        }
        if self.numa_nodes > 0 && tp_world == 1 {
            let cap = max_lanes.clamp(1, self.lanes_per_node);
            let active_lanes = n_jobs.min(cap).max(1);
            let expected_done = self.numa_nodes * active_lanes;
            let layout = stage::StageSlabLayout::for_geometry(geom, stage::STAGE_TILE_EXPERTS);
            unsafe {
                *self.shared.job.get() = TpRepackJob {
                    shards_ptr: shards.as_ptr(),
                    shards_len: shards.len(),
                    geom,
                    layout,
                    tp_rank: 0,
                    tp_world: 1,
                    slab_addr: slab_base as usize,
                    jobs_ptr: jobs_buf.as_ptr(),
                    jobs_len: n_jobs,
                    active_workers: active_lanes,
                    numa_local_mode: true,
                    g1_cols,
                };
            }
            self.shared.done.store(0, Ordering::Relaxed);
            self.epoch += 1;
            self.shared.epoch.store(self.epoch, Ordering::SeqCst);
            if self.shared.parked.0.load(Ordering::SeqCst) > 0 {
                self.shared.futex.0.fetch_add(1, Ordering::Release);
                futex_wake_all(&self.shared.futex);
            }
            while self.shared.done.load(Ordering::Acquire) < expected_done {
                std::hint::spin_loop();
            }
            return;
        }
        let inter_shard = geom.inter / tp_world;
        let slice_geom = MoeGeometry { inter: inter_shard, ..geom };
        let fmt = shards[0].expert_format(jobs_buf[0].1);
        let layout = stage::StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, stage::STAGE_TILE_EXPERTS, g1_cols);
        let active = n_jobs.min(self.handles.len());
        if active <= 1 || self.numa_nodes > 0 {
            for &(slot, gid) in &jobs_buf[..n_jobs] {
                unsafe {
                    stage::repack_expert_tp_slice_b12x_ex(
                        shards, geom, &layout, gid, slot, slab_base, tp_rank, tp_world,
                    );
                }
            }
            return;
        }
        unsafe {
            *self.shared.job.get() = TpRepackJob {
                shards_ptr: shards.as_ptr(),
                shards_len: shards.len(),
                geom,
                layout,
                tp_rank,
                tp_world,
                slab_addr: slab_base as usize,
                jobs_ptr: jobs_buf.as_ptr(),
                jobs_len: n_jobs,
                active_workers: active,
                numa_local_mode: false,
                g1_cols,
            };
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.epoch += 1;
        self.shared.epoch.store(self.epoch, Ordering::Release);
        while self.shared.done.load(Ordering::Acquire) < active {
            std::hint::spin_loop();
        }
    }
}

impl Drop for TpRepackPool {
    fn drop(&mut self) {
        self.shared.epoch.store(u64::MAX, Ordering::SeqCst);
        self.shared.futex.0.fetch_add(1, Ordering::Release);
        futex_wake_all(&self.shared.futex);
        for h in self.handles.drain(..) {
            let _ = h.join();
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
    slot_lut: [u16; 512],
    pub tier_plan: Option<xfw::TieredPoolPlan>,
    pub cold_tier: Option<cold_tier::ColdTierEngine>,
    miss_gpu_desc: *const mailbox::MissGpuDesc,
    r0_inflight_pair: Option<(Arc<AtomicU64>, u64)>,
    miss_gpu_layer_meta: Vec<(usize, usize, u32)>,
}

impl HostExpertEngine {
    pub fn new_synthetic(
        geom: MoeGeometry,
        num_experts_per_layer: usize,
        lanes_per_node: usize,
        use_hugetlb: bool,
        use_nta_for_cold: bool,
    ) -> std::io::Result<Self> {
        Self::new_synthetic_with_formats(
            geom,
            &[ExpertFormat::Mxfp4Block32],
            num_experts_per_layer,
            lanes_per_node,
            use_hugetlb,
            use_nta_for_cold,
        )
    }

    pub fn new_synthetic_with_formats(
        geom: MoeGeometry,
        layer_formats: &[ExpertFormat],
        num_experts_per_layer: usize,
        lanes_per_node: usize,
        use_hugetlb: bool,
        use_nta_for_cold: bool,
    ) -> std::io::Result<Self> {
        let topo = NumaTopology::detect();
        let num_nodes = topo.num_nodes;
        assert_eq!(geom.inter % num_nodes, 0);
        assert_eq!(geom.hidden % num_nodes, 0);

        let fmts_vec = layer_formats.to_vec();
        let mut shard_handles = Vec::with_capacity(num_nodes);
        let inter_per_node = geom.inter / num_nodes;
        let hidden_per_node = geom.hidden / num_nodes;
        for n in 0..num_nodes {
            let cpu0 = topo.node_cpus[n][0];
            let bind_phys_node = topo.phys_node_ids[n];
            let fmts_n = fmts_vec.clone();
            shard_handles.push(thread::spawn(move || {
                pin_current_thread(cpu0);
                NodeWeightShard::alloc_synthetic_nonuniform(
                    geom,
                    bind_phys_node,
                    n * inter_per_node,
                    inter_per_node,
                    n * hidden_per_node,
                    hidden_per_node,
                    &fmts_n,
                    num_experts_per_layer,
                    use_hugetlb,
                )
            }));
        }
        let mut shards = Vec::with_capacity(num_nodes);
        for h in shard_handles {
            shards.push(h.join().unwrap()?);
        }

        Self::from_shards(geom, shards, lanes_per_node, use_nta_for_cold)
    }

    /// Construct a synthetic engine with explicit non-uniform 32-row block NUMA splits (`Scheme B`).
    pub fn new_synthetic_nonuniform(
        geom: MoeGeometry,
        layer_formats: &[ExpertFormat],
        num_experts_per_layer: usize,
        inter_blocks: &[usize],
        hidden_blocks: &[usize],
        lanes_per_node: usize,
        use_hugetlb: bool,
        use_nta_for_cold: bool,
    ) -> std::io::Result<Self> {
        let topo = NumaTopology::detect();
        let num_nodes = topo.num_nodes;
        assert_eq!(inter_blocks.len(), num_nodes);
        assert_eq!(hidden_blocks.len(), num_nodes);

        let mut i_off = 0usize;
        let mut h_off = 0usize;
        let fmts_vec = layer_formats.to_vec();
        let mut shard_handles = Vec::with_capacity(num_nodes);
        for n in 0..num_nodes {
            let cpu0 = topo.node_cpus[n][0];
            let bind_phys_node = topo.phys_node_ids[n];
            let fmts_n = fmts_vec.clone();
            let i_n = inter_blocks[n] * 32;
            let h_n = hidden_blocks[n] * 32;
            let ic = i_off;
            let hc = h_off;
            i_off += i_n;
            h_off += h_n;
            shard_handles.push(thread::spawn(move || {
                pin_current_thread(cpu0);
                NodeWeightShard::alloc_synthetic_nonuniform(
                    geom,
                    bind_phys_node,
                    ic,
                    i_n,
                    hc,
                    h_n,
                    &fmts_n,
                    num_experts_per_layer,
                    use_hugetlb,
                )
            }));
        }
        let mut shards = Vec::with_capacity(num_nodes);
        for h in shard_handles {
            shards.push(h.join().unwrap()?);
        }
        Self::from_shards(geom, shards, lanes_per_node, use_nta_for_cold)
    }

    /// Load a full multi-layer `XFW` (v1 or v2) striped NUMA weight pool in parallel and launch worker pool.
    pub fn from_xfw_pool(
        manifest_path: &std::path::Path,
        lanes_per_node: usize,
        use_nta_for_cold: bool,
    ) -> std::io::Result<(xfw::XfwPoolManifest, Self)> {
        Self::from_xfw_pool_tiered(
            manifest_path,
            lanes_per_node,
            use_nta_for_cold,
            &xfw::PoolTierConfig::default(),
        )
    }

    /// Load a tiered `XFW` pool supporting Scheme A (`vram_exclusive`) and Stage 1.5 (`cold_tail_experts`).
    pub fn from_xfw_pool_tiered(
        manifest_path: &std::path::Path,
        lanes_per_node: usize,
        use_nta_for_cold: bool,
        tier_cfg: &xfw::PoolTierConfig,
    ) -> std::io::Result<(xfw::XfwPoolManifest, Self)> {
        let (manifest, geom, plan, shards) = xfw::load_pool_tiered(manifest_path, tier_cfg)?;
        let cold_eng = if tier_cfg.cold_tail_experts > 0 {
            Some(cold_tier::ColdTierEngine::open(&manifest, &plan)?)
        } else {
            None
        };
        let mut engine = Self::from_shards(geom, shards, lanes_per_node, use_nta_for_cold)?;
        engine.tier_plan = Some(plan);
        engine.cold_tier = cold_eng;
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
        let num_nodes = shards.len();
        assert!(num_nodes >= 1 && num_nodes <= topo.num_nodes, "shards ({}) exceeds detected NUMA nodes ({})", num_nodes, topo.num_nodes);
        let mut sum_i = 0usize;
        let mut sum_h = 0usize;
        for s in &shards {
            assert_eq!(s.inter_col_offset, sum_i);
            assert_eq!(s.hidden_col_offset, sum_h);
            sum_i += s.inter_per_node;
            sum_h += s.hidden_per_node;
        }
        assert_eq!(sum_i, geom.inter);
        assert_eq!(sum_h, geom.hidden);

        let active_phys_nodes: Vec<usize> = shards.iter().map(|s| s.buf.node).collect();
        let (x_raw, x_bf16_map_len) =
            unsafe { alloc_interleaved_4k_zeroed(MAX_TOKENS * geom.hidden * 2, &active_phys_nodes) };
        let (m_raw, mid_bf16_map_len) =
            unsafe { alloc_interleaved_4k_zeroed(MAX_ROUTES * geom.inter * 2, &active_phys_nodes) };
        let x_bf16 = x_raw as *mut u16;
        let mid_bf16 = m_raw as *mut u16;

        let lanes_per_node = clamp_lanes_per_node(lanes_per_node);
        let phys_cores_per_node = detect_phys_cores_on_node(&topo.node_cpus[0]);
        let min_node_cpus = topo.node_cpus.iter().map(|c| c.len()).min().unwrap_or(lanes_per_node);
        let elastic_req: usize = std::env::var("XFLARE_ELASTIC_SMT_LANES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let max_lanes_per_node = compute_max_lanes_per_node(lanes_per_node, elastic_req, min_node_cpus);
        let smt_route_thresh: usize = std::env::var("XFLARE_SMT_ROUTE_THRESH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(28);
        let m1_phys_only = std::env::var("XFLARE_M1_PHYS_ONLY")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let prestash_phys_only = std::env::var("XFLARE_PRESTASH_PHYS_ONLY")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let force_guided = std::env::var("XFLARE_GUIDED_PART")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if force_guided {
            eprintln!("[xflare-cpu] Guided work-stealing forced via XFLARE_GUIDED_PART=1");
        }
        if max_lanes_per_node > lanes_per_node {
            eprintln!(
                "[xflare-cpu] Elastic SMT enabled: base={} -> max={} lanes/node ({} -> {} threads across {} nodes, route_thresh={})",
                lanes_per_node,
                max_lanes_per_node,
                lanes_per_node * num_nodes,
                max_lanes_per_node * num_nodes,
                num_nodes,
                smt_route_thresh
            );
        }
        let mut lane_phys_core_id = [[0u32; MAX_LANES_PER_NODE]; MAX_NODES];
        for n in 0..num_nodes {
            let cpus = &topo.node_cpus[n];
            for l in 0..max_lanes_per_node.min(MAX_LANES_PER_NODE) {
                let cpu = cpus[l % cpus.len()];
                lane_phys_core_id[n][l] = read_cpu_phys_core_id(cpu);
            }
        }
        let exec = Arc::new(SharedExec {
            geom,
            topo: topo.clone(),
            num_nodes,
            lanes_per_node,
            max_lanes_per_node,
            active_lanes_per_node: AtomicUsize::new(lanes_per_node),
            phys_cores_per_node,
            smt_route_thresh,
            m1_phys_only,
            prestash_phys_only,
            force_guided,
            use_nta_for_cold: AtomicBool::new(use_nta_for_cold),
            batch_stream_nta: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            abort_prestash: AtomicBool::new(false),
            job_seq: AlignedAtomicU64(AtomicU64::new(0)),
            worker_futex: AlignedAtomicU32(AtomicU32::new(0)),
            sleeping_workers: AlignedAtomicU32(AtomicU32::new(0)),
            smt_job_seq: AlignedAtomicU64(AtomicU64::new(0)),
            smt_futex: AlignedAtomicU32(AtomicU32::new(0)),
            smt_parked: AlignedAtomicU32(AtomicU32::new(0)),
            smt_wake_calls: AtomicU64::new(0),
            num_tokens_active: AtomicU32::new(0),
            num_groups: AtomicU32::new(0),
            groups: vec![ExpertGroup::default(); MAX_ROUTES].into_boxed_slice(),
            batch_span_mode: AtomicBool::new(false),
            batch_toks_ptr: AtomicU64::new(0),
            batch_wts_ptr: AtomicU64::new(0),
            batch_spans: vec![BatchExpertSpan::default(); MAX_ROUTES].into_boxed_slice(),
            prestash_count: AtomicU32::new(0),
            prestash_completed: AtomicU32::new(0),
            prestash_expert_done_lanes: std::array::from_fn(|_| AtomicU32::new(0)),
            prestash_experts: [0u16; 32],
            stage_start: AtomicU32::new(0),
            stage_count: AtomicU32::new(0),
            stage_experts: [0u16; 32],
            stage_slab_ptr: AtomicU64::new(0),
            stage_tp_rank: AtomicU32::new(0),
            stage_tp_world: AtomicU32::new(1),
            stage_g1_cols: AtomicU32::new(2),
            unpack_layer_id: AtomicU32::new(0),
            unpack_ram_slot: AtomicU32::new(0),
            stage_layout: stage::StageSlabLayout::for_geometry(geom, stage::STAGE_TILE_EXPERTS),
            single_layout: stage::StageSlabLayout::for_geometry(geom, 1),
            x_bf16,
            x_bf16_map_len,
            x_bf16_ext: AtomicU64::new(0),
            active_tok_mask: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            skip_inactive_zero: AtomicBool::new(false),
            all_tokens_active: AtomicBool::new(false),
            phase_b_zero_f32: AtomicBool::new(false),
            use_static_partition: AtomicBool::new(false),
            lane_phys_core_id,
            phase_a_lane_q: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            phase_b_lane_r: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            mid_bf16,
            mid_bf16_map_len,
            out_f32: AtomicU64::new(0),
            out_bf16: AtomicU64::new(0),
            node_phase_a_next: std::array::from_fn(|_| AlignedAtomicI32(AtomicI32::new(0))),
            node_phase_a_done_lanes: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            node_phase_a_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            node_phase_a_all_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            node_phase_b_next: std::array::from_fn(|_| AlignedAtomicI32(AtomicI32::new(0))),
            node_phase_b_done_lanes: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            node_done_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            cold_io_ops: std::array::from_fn(|_| std::cell::UnsafeCell::new(Vec::with_capacity(16))),
            cold_io_err: std::array::from_fn(|_| AtomicI32::new(0)),
            node_cold_io_done_seq: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(0))),
            shards,
        });

        // Pick per-node CPUs: `topo.node_cpus[n]` lists all physical cores first (`0..half`), followed
        // by their SMT siblings (`half..2*half`). Indexing `cpus[l % cpus.len()]` uses ALL physical cores
        // first (`l = 0..8`) and then adds SMT siblings (`l = 8..lanes`), leaving `2*half - lanes` SMT
        // threads per node uncontested for Helios/CUDA/OS while guided work-stealing balances solo vs SMT cores.
        let pick_cpu = |cpus: &[usize], l: usize| -> usize {
            cpus[l % cpus.len()]
        };

        let mut handles = Vec::with_capacity(num_nodes * max_lanes_per_node - 1);
        for n in 0..num_nodes {
            let cpus = &topo.node_cpus[n];
            let spawn_base = if n == 0 { lanes_per_node - 1 } else { lanes_per_node };
            for l in 0..spawn_base {
                let cpu = pick_cpu(cpus, l);
                let e = Arc::clone(&exec);
                handles.push(thread::spawn(move || worker_main(e, n, l, cpu)));
            }
            for l in lanes_per_node..max_lanes_per_node {
                let cpu = pick_cpu(cpus, l);
                let e = Arc::clone(&exec);
                handles.push(thread::spawn(move || smt_worker_main(e, n, l, cpu)));
            }
        }

        // Pin dispatcher as (node=0, lane=lanes_per_node-1)
        let disp_cpu = pick_cpu(&topo.node_cpus[0], lanes_per_node - 1);
        pin_current_thread(disp_cpu);

        Ok(Self {
            exec,
            handles,
            seq: 0,
            blackhole: 0,
            slot_lut: [u16::MAX; 512],
            tier_plan: None,
            cold_tier: None,
            miss_gpu_desc: ptr::null(),
            r0_inflight_pair: None,
            miss_gpu_layer_meta: Vec::new(),
        })
    }

    #[inline]
    fn sync_miss_gpu_slot(&self, layer_id: usize, local_eid: usize, ram_off: usize) {
        if self.miss_gpu_desc.is_null()
            || layer_id >= mailbox::MAX_HOT_LAYERS
            || local_eid >= mailbox::MAX_MISS_GPU_EXPERTS
        {
            return;
        }
        let (base0, stride0, k_pin) = self
            .miss_gpu_layer_meta
            .get(layer_id)
            .copied()
            .unwrap_or((0, 0, 0));
        let slot_val = if k_pin > 0 && stride0 > 0 && ram_off >= base0 && ram_off != usize::MAX {
            let idx = (ram_off - base0) / stride0;
            if (idx as u32) < k_pin {
                idx as u32
            } else {
                mailbox::MISS_GPU_UNPINNED
            }
        } else {
            mailbox::MISS_GPU_UNPINNED
        };
        unsafe {
            (*self.miss_gpu_desc).slot_page_off[layer_id * mailbox::MAX_MISS_GPU_EXPERTS + local_eid]
                .store(slot_val, Ordering::Release);
        }
    }

    #[inline]
    pub fn is_expert_ram_resident(&self, layer_id: usize, local_eid: usize) -> bool {
        let global_eid = layer_id * self.exec.geom.num_experts + local_eid;
        self.exec.shards[0].is_ram_resident(global_eid)
    }

    pub fn alloc_swap_ram_slot(&mut self, layer_id: usize) -> Option<u16> {
        self.tier_plan
            .as_mut()
            .and_then(|p| p.free_swap_slots.get_mut(layer_id))
            .and_then(|v| v.pop())
    }

    pub fn free_swap_ram_slot(&mut self, layer_id: usize, slot: u16) {
        if let Some(ref mut p) = self.tier_plan {
            if let Some(v) = p.free_swap_slots.get_mut(layer_id) {
                v.push(slot);
            }
        }
    }

    /// Scatter 1 expert across all 64 physical cores from `slab_base` (`slot = 0`) into `(layer_id, ram_slot)`
    /// across all 8 NUMA shards, and atomically bind `global_eid -> ram_slot`!
    pub fn unpack_and_bind_expert(
        &mut self,
        layer_id: usize,
        local_eid: usize,
        ram_slot: u16,
        slab_base: *const u8,
    ) {
        self.unpack_and_bind_expert_ex(layer_id, local_eid, ram_slot, slab_base, 2);
    }

    pub fn unpack_and_bind_expert_ex(
        &mut self,
        layer_id: usize,
        local_eid: usize,
        ram_slot: u16,
        slab_base: *const u8,
        g1_cols: usize,
    ) {
        let global_eid = layer_id * self.exec.geom.num_experts + local_eid;
        self.exec.stage_g1_cols.store(if g1_cols == 1 { 1 } else { 2 }, Ordering::Relaxed);
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let dst = self.exec.stage_experts.as_ptr() as *mut u16;
            *dst = global_eid as u16;
        }
        self.exec.stage_slab_ptr.store(slab_base as u64, Ordering::Relaxed);
        self.exec.unpack_layer_id.store(layer_id as u32, Ordering::Relaxed);
        self.exec.unpack_ram_slot.store(ram_slot as u32, Ordering::Relaxed);
        let jl = self.exec.lanes_per_node;
        self.exec.publish_job(seq, jl, TaskKind::UnpackSingleExpert);

        let disp_lane = self.exec.lanes_per_node - 1;
        run_worker_job(&self.exec, 0, disp_lane, seq, jl, TaskKind::UnpackSingleExpert as u32, false, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }

        let mut off0 = usize::MAX;
        for n in 0..self.exec.num_nodes {
            let sh = &self.exec.shards[n];
            let off = sh.slot_offset_for(layer_id, ram_slot);
            if n == 0 {
                off0 = off;
            }
            sh.slot_byte_off[global_eid].store(off, Ordering::Release);
        }
        self.sync_miss_gpu_slot(layer_id, local_eid, off0);
        if let Some(ref mut p) = self.tier_plan {
            p.ram_slot_of_eid[layer_id][local_eid] = ram_slot;
            p.eid_of_ram_slot[layer_id][ram_slot as usize] = local_eid as u16;
        }
    }

    /// Unbind `local_eid` after its promotion to GPU VRAM has landed, returning its vacated physical
    /// RAM slot to `free_swap_slots[layer_id]`!
    pub fn unbind_and_reclaim_swap_expert(&mut self, layer_id: usize, local_eid: usize) {
        let global_eid = layer_id * self.exec.geom.num_experts + local_eid;
        self.sync_miss_gpu_slot(layer_id, local_eid, usize::MAX);
        for n in 0..self.exec.num_nodes {
            self.exec.shards[n].slot_byte_off[global_eid].store(usize::MAX, Ordering::Release);
        }
        if let Some(ref mut p) = self.tier_plan {
            let old_slot = p.ram_slot_of_eid[layer_id][local_eid];
            if old_slot != u16::MAX {
                p.ram_slot_of_eid[layer_id][local_eid] = u16::MAX;
                p.eid_of_ram_slot[layer_id][old_slot as usize] = u16::MAX;
                p.free_swap_slots[layer_id].push(old_slot);
            }
        }
    }

    pub fn set_nta_for_cold(&self, enabled: bool) {
        self.exec.use_nta_for_cold.store(enabled, Ordering::Relaxed);
    }

    /// Dynamically adjust active compute lanes per NUMA node, clamped strictly to
    /// `1..=self.max_lanes_per_node.min(MAX_LANES_PER_NODE)`.
    pub fn set_active_lanes_per_node(&mut self, lanes: usize) -> usize {
        self.exec.set_active_lanes_per_node(lanes)
    }

    pub fn active_lanes_per_node(&self) -> usize {
        self.exec.active_lanes_per_node.load(Ordering::Acquire)
    }

    pub fn lanes_per_node(&self) -> usize {
        self.exec.lanes_per_node
    }

    pub fn max_lanes_per_node(&self) -> usize {
        self.exec.max_lanes_per_node
    }

    /// Complete any pending L+1 async `io_uring` cold-expert lookahead prefetch and bind its RAM slot.
    #[inline]
    pub fn complete_cold_lookahead_if_any(&mut self) {
        if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
            if ct.has_inflight() {
                if let Err(e) = ct.complete_inflight(&self.exec.shards, plan) {
                    eprintln!("[xflare-cold-tier] ERROR completing lookahead io_uring fetch: {e}");
                }
            }
        }
    }

    /// Submit an async L+1 cold-expert lookahead prefetch via `io_uring` during GPU Attention.
    pub fn submit_cold_lookahead(&mut self, layer_id: usize, local_eids: &[u16], swap_pin_mask: &[u64]) {
        if local_eids.is_empty() {
            return;
        }
        if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
            let avail = ct.count_available_ram_slots(layer_id, swap_pin_mask, plan);
            if avail == 0 {
                return;
            }
            let n = local_eids.len().min(avail).min(2);
            if let Ok(submitted) =
                ct.submit_missing_experts(layer_id, &local_eids[..n], swap_pin_mask, &self.exec.shards, plan)
            {
                ct.lookahead_prefetches += submitted as u64;
            }
        }
    }

    /// Ensure a slice of global expert IDs are RAM-resident (fetching any NVMe cold-tail misses via `io_uring`).
    fn ensure_global_experts_resident(&mut self, global_experts: &[u16]) {
        if self.cold_tier.is_none() {
            return;
        }
        self.complete_cold_lookahead_if_any();
        let num_e = self.exec.geom.num_experts;
        let mut by_layer: Vec<(usize, cold_tier::ExpertPinMask, Vec<u16>)> = Vec::new();
        for &gid_u16 in global_experts {
            if gid_u16 == u16::MAX {
                continue;
            }
            let gid = gid_u16 as usize;
            let lid = gid / num_e;
            let eid = gid % num_e;
            let idx = if let Some(pos) = by_layer.iter().position(|x| x.0 == lid) {
                pos
            } else {
                by_layer.push((lid, [0u64; cold_tier::EXPERT_PIN_MASK_WORDS], Vec::new()));
                by_layer.len() - 1
            };
            cold_tier::pin_active_expert(&mut by_layer[idx].1, eid);
            if !self.exec.shards[0].is_ram_resident(gid) && !by_layer[idx].2.contains(&(eid as u16)) {
                by_layer[idx].2.push(eid as u16);
            }
        }
        if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
            for (lid, pin_mask, missing) in by_layer {
                if !missing.is_empty() {
                    if let Err(e) =
                        ct.ensure_experts_resident_sync(lid, &missing, &pin_mask, &self.exec.shards, plan)
                    {
                        panic!("[xflare-cold-tier] FATAL cold fetch failed for layer {lid}: {e}");
                    }
                }
            }
        }
    }

    /// Repack 1 single expert across ALL 64 physical cores (8 NUMA nodes x 8 lanes) into a
    /// `StageSlabLayout::for_geometry(geom, 1)` pinned buffer in ~0.36 ms (zero cache-line sharing).
    pub fn repack_single_expert_b12x(&mut self, global_eid: usize, slab_base: *mut u8) {
        self.repack_single_expert_b12x_ex(global_eid, slab_base, 2);
    }

    pub fn repack_single_expert_b12x_ex(&mut self, global_eid: usize, slab_base: *mut u8, g1_cols: usize) {
        self.exec.stage_g1_cols.store(if g1_cols == 1 { 1 } else { 2 }, Ordering::Relaxed);
        if self.cold_tier.is_some() && !self.exec.shards[0].is_ram_resident(global_eid) {
            self.ensure_global_experts_resident(&[global_eid as u16]);
        }
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let dst = self.exec.stage_experts.as_ptr() as *mut u16;
            *dst = global_eid as u16;
        }
        self.exec.stage_count.store(1, Ordering::Relaxed);
        self.exec.stage_slab_ptr.store(slab_base as u64, Ordering::Relaxed);
        let jl = self.exec.lanes_per_node;
        self.exec.publish_job(seq, jl, TaskKind::RepackSingleExpert);

        let disp_lane = self.exec.lanes_per_node - 1;
        run_worker_job(&self.exec, 0, disp_lane, seq, jl, TaskKind::RepackSingleExpert as u32, false, &mut self.blackhole);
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
        let jl = self.exec.lanes_per_node;
        self.exec.publish_job(seq, jl, TaskKind::EmptyPing);
        run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, jl, TaskKind::EmptyPing as u32, false, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Phase 3: Repack experts in slot range `[start_slot..end_slot)` from 8-NUMA `XFW1` RAM directly
    /// into bit-exact `b12x` W4A8 layout inside `slab_ptr`.
    pub fn stage_b12x_tile_range(
        &mut self,
        global_experts: &[u16],
        start_slot: usize,
        end_slot: usize,
        slab_ptr: *mut u8,
    ) {
        self.stage_b12x_tile_range_ex(global_experts, start_slot, end_slot, slab_ptr, 2);
    }

    pub fn stage_b12x_tile_range_ex(
        &mut self,
        global_experts: &[u16],
        start_slot: usize,
        end_slot: usize,
        slab_ptr: *mut u8,
        g1_cols: usize,
    ) {
        let end = end_slot.min(global_experts.len()).min(stage::STAGE_TILE_EXPERTS);
        self.exec.stage_g1_cols.store(if g1_cols == 1 { 1 } else { 2 }, Ordering::Relaxed);
        if start_slot >= end || slab_ptr.is_null() {
            return;
        }
        if self.cold_tier.is_some() {
            self.ensure_global_experts_resident(&global_experts[start_slot..end]);
        }
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let p = self.exec.stage_experts.as_ptr() as *mut u16;
            for i in start_slot..end {
                *p.add(i) = global_experts[i];
            }
        }
        self.exec.stage_start.store(start_slot as u32, Ordering::Relaxed);
        self.exec.stage_count.store(end as u32, Ordering::Relaxed);
        self.exec.stage_slab_ptr.store(slab_ptr as u64, Ordering::Relaxed);
        let jl = self.exec.lanes_per_node;
        self.exec.publish_job(seq, jl, TaskKind::StageB12xTile);
        run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, jl, TaskKind::StageB12xTile as u32, false, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Phase 3: Repack up to `STAGE_TILE_EXPERTS` experts into `slab_ptr`.
    pub fn stage_b12x_tile(&mut self, global_experts: &[u16], slab_ptr: *mut u8) {
        self.stage_b12x_tile_range(global_experts, 0, global_experts.len(), slab_ptr);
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
        let pl = if self.exec.prestash_phys_only && self.exec.lanes_per_node > self.exec.phys_cores_per_node {
            self.exec.phys_cores_per_node.max(1)
        } else {
            self.exec.lanes_per_node
        };
        for k in 0..cnt {
            self.exec.prestash_expert_done_lanes[k].store(0, Ordering::Relaxed);
        }
        self.exec.prestash_count.store(cnt as u32, Ordering::Relaxed);
        self.exec.prestash_completed.store(0, Ordering::Relaxed);
        self.exec.publish_job(seq, pl, TaskKind::PrestashL3);
        if pl == self.exec.lanes_per_node {
            run_worker_job(&self.exec, 0, self.exec.lanes_per_node - 1, seq, pl, TaskKind::PrestashL3 as u32, false, &mut self.blackhole);
        }
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    /// Interruptible L3 pre-stash: runs on all 8 NUMA nodes during the GPU attention window and
    /// aborts within ~1 us if `doorbell_seq` advances above `last_seq`! Returns `(aborted, completed_cnt)`.
    pub fn prestash_l3_interruptible(
        &mut self,
        experts: &[u16],
        doorbell_seq: &AtomicU64,
        last_seq: u64,
    ) -> (bool, usize) {
        let cnt = experts.len().min(32);
        if cnt == 0 {
            return (false, 0);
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
        let pl = if self.exec.prestash_phys_only && self.exec.lanes_per_node > self.exec.phys_cores_per_node {
            self.exec.phys_cores_per_node.max(1)
        } else {
            self.exec.lanes_per_node
        };
        for k in 0..cnt {
            self.exec.prestash_expert_done_lanes[k].store(0, Ordering::Relaxed);
        }
        self.exec.prestash_count.store(cnt as u32, Ordering::Relaxed);
        self.exec.prestash_completed.store(0, Ordering::Relaxed);
        self.exec.publish_job(seq, pl, TaskKind::PrestashL3);

        let mut aborted = false;
        let total_active_lanes = (self.exec.num_nodes * pl) as u32;
        if pl == self.exec.lanes_per_node {
            // Dispatcher runs its own lane (node=0, lane=pl-1) while polling GPU doorbell every 8 KiB!
            let shard = &self.exec.shards[0];
            const STRIPE: usize = 8192;
            'disp: for k in 0..cnt {
                if doorbell_seq.load(Ordering::Acquire) != last_seq {
                    self.exec.abort_prestash.store(true, Ordering::Release);
                    aborted = true;
                    break;
                }
                let eid = self.exec.prestash_experts[k] as usize;
                if !shard.is_ram_resident(eid) {
                    self.exec.record_prestash_expert_lane_done(k, total_active_lanes);
                    continue;
                }
                let bytes = shard.total_expert_bytes(eid);
                let chunk = ((bytes / pl) + 255) & !255;
                let start = (pl - 1) * chunk;
                let end = (start + chunk).min(bytes);
                let mut cur = start;
                while cur < end {
                    if doorbell_seq.load(Ordering::Acquire) != last_seq {
                        self.exec.abort_prestash.store(true, Ordering::Release);
                        aborted = true;
                        break 'disp;
                    }
                    let step = (end - cur).min(STRIPE);
                    unsafe {
                        let p = shard.raw_slot_ptr(eid).add(cur);
                        self.blackhole ^= prestash_range_into_l3(p, step);
                    }
                    cur += step;
                }
                self.exec.record_prestash_expert_lane_done(k, total_active_lanes);
            }
            if self.exec.node_phase_b_done_lanes[0].0.fetch_add(1, Ordering::AcqRel) + 1 == (pl as u32) {
                self.exec.node_phase_b_done_lanes[0].0.store(0, Ordering::Relaxed);
                self.exec.node_done_seq[0].0.store(seq, Ordering::Release);
            }
        }
        // When `pl < lanes_per_node` (e.g. native 14 lanes/node on 8-core NPS4 CCD), all `pl` physical
        // cores on every node (including Node 0 lanes 0..pl-1) run L3 pre-stash with zero SMT contention
        // while the dispatcher spins directly on `doorbell_seq` for ~20 ns abort reaction!
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                if !aborted && doorbell_seq.load(Ordering::Acquire) != last_seq {
                    self.exec.abort_prestash.store(true, Ordering::Release);
                    aborted = true;
                }
                std::hint::spin_loop();
            }
        }
        let completed_cnt = self.exec.prestash_completed.load(Ordering::Acquire) as usize;
        (aborted, completed_cnt)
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
        self.exec.x_bf16_ext.store(0, Ordering::Relaxed);
        self.dispatch_routes_tiered(
            num_tokens,
            [u64::MAX; 4],
            routes,
            &[0u64; cold_tier::EXPERT_PIN_MASK_WORDS],
            out_f32,
            ptr::null_mut(),
        );
    }

    /// Execute full two-phase hybrid CPU MoE forward directly from raw contiguous BF16 activations.
    /// Zero-copy read directly from `x_bf16` (pinned Mapped-Host RAM), eliminating single-threaded
    /// `memcpy` before waking workers; Phase B tiles zero & pack active tokens directly -> `out_bf16_opt`!
    pub fn forward_bf16_direct(
        &mut self,
        num_tokens: usize,
        active_tok_mask: [u64; 4],
        x_bf16: &[u16],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
        out_bf16_opt: *mut u16,
    ) {
        self.forward_bf16_tiered_direct(
            num_tokens,
            active_tok_mask,
            x_bf16,
            routes,
            &[0u64; cold_tier::EXPERT_PIN_MASK_WORDS],
            out_f32,
            out_bf16_opt,
        );
    }

    /// Tiered 2-pass NVMe/CPU overlapped BF16 MoE forward (`Stage 1.5`).
    /// - Fast path (all `routes` RAM-resident): 0 extra copies, 1-pass L1D stack accumulator -> `out_bf16_opt`.
    /// - Cold-miss path (`>0` non-resident experts): submits async 4x9100 PRO `O_DIRECT + io_uring` reads
    ///   BEFORE Pass 1 CPU compute, runs Pass 1 across all 64 cores overlapped with NVMe DMA, reaps CQEs,
    ///   accumulates Pass 2 cold experts in exact FP32 (sub-batching if `missing > available_ram_slots`),
    ///   and packs active token rows to BF16 once.
    pub fn forward_bf16_tiered_direct(
        &mut self,
        num_tokens: usize,
        active_tok_mask: [u64; 4],
        x_bf16: &[u16],
        routes: &[CpuRoute],
        swap_pin_mask: &[u64],
        out_f32: &mut [f32],
        out_bf16_opt: *mut u16,
    ) {
        self.exec.x_bf16_ext.store(x_bf16.as_ptr() as u64, Ordering::Relaxed);
        self.dispatch_routes_tiered(
            num_tokens,
            active_tok_mask,
            routes,
            swap_pin_mask,
            out_f32,
            out_bf16_opt,
        );
    }

    /// Execute full two-phase hybrid CPU MoE forward directly from raw contiguous BF16 activations.
    pub fn forward_bf16(
        &mut self,
        num_tokens: usize,
        x_bf16: &[u16],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
    ) {
        self.forward_bf16_tiered_direct(
            num_tokens,
            [u64::MAX; 4],
            x_bf16,
            routes,
            &[0u64; cold_tier::EXPERT_PIN_MASK_WORDS],
            out_f32,
            ptr::null_mut(),
        );
    }

    fn dispatch_routes_tiered(
        &mut self,
        num_tokens: usize,
        active_tok_mask: [u64; 4],
        routes: &[CpuRoute],
        swap_pin_mask: &[u64],
        out_f32: &mut [f32],
        out_bf16_opt: *mut u16,
    ) {
        let max_r = routes.len().min(MAX_ROUTES);
        if max_r == 0 || num_tokens == 0 {
            return;
        }
        if self.cold_tier.is_none() {
            self.execute_grouped_routes(num_tokens, active_tok_mask, &routes[..max_r], out_f32, out_bf16_opt);
            return;
        }

        // Complete any completed L+1 lookahead fetch before checking RAM residency!
        self.complete_cold_lookahead_if_any();

        let num_e = self.exec.geom.num_experts;
        let mut any_missing = false;
        let mut first_missing_layer = usize::MAX;
        let mut multi_layer_missing = false;
        let mut seen_access = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let base_layer = (routes[0].expert_id as usize) / num_e;

        for r in &routes[..max_r] {
            let gid = r.expert_id as usize;
            let lid = gid / num_e;
            let eid = gid % num_e;
            if lid == base_layer && (eid >> 6) < cold_tier::EXPERT_PIN_MASK_WORDS {
                let bit = 1u64 << (eid & 63);
                if (seen_access[eid >> 6] & bit) == 0 {
                    seen_access[eid >> 6] |= bit;
                    if let Some(ref mut ct) = self.cold_tier {
                        ct.record_access(lid, eid);
                    }
                }
            }
            if !self.exec.shards[0].is_ram_resident(gid) {
                any_missing = true;
                if first_missing_layer == usize::MAX {
                    first_missing_layer = lid;
                } else if first_missing_layer != lid {
                    multi_layer_missing = true;
                }
            }
        }

        // Zero-overhead fast path when 100% of routed experts are RAM-resident!
        if !any_missing {
            self.execute_grouped_routes(num_tokens, active_tok_mask, &routes[..max_r], out_f32, out_bf16_opt);
            return;
        }

        // Fallback if a synthetic multi-layer batch mixes missing experts across >1 layer in one call
        if multi_layer_missing {
            let gids: Vec<u16> = routes[..max_r].iter().map(|r| r.expert_id).collect();
            self.ensure_global_experts_resident(&gids);
            self.execute_grouped_routes(num_tokens, active_tok_mask, &routes[..max_r], out_f32, out_bf16_opt);
            return;
        }

        let layer_id = first_missing_layer;
        let mut ram_routes: Vec<CpuRoute> = Vec::with_capacity(max_r);
        let mut cold_routes: Vec<CpuRoute> = Vec::with_capacity(32);
        let mut missing_unique: Vec<u16> = Vec::with_capacity(16);
        let mut missing_mask = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let mut pass1_pin_mask = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let copy_words = swap_pin_mask.len().min(cold_tier::EXPERT_PIN_MASK_WORDS);
        pass1_pin_mask[..copy_words].copy_from_slice(&swap_pin_mask[..copy_words]);

        for &r in &routes[..max_r] {
            let gid = r.expert_id as usize;
            let lid = gid / num_e;
            let eid = gid % num_e;
            if self.exec.shards[0].is_ram_resident(gid) {
                ram_routes.push(r);
                if lid == layer_id {
                    cold_tier::pin_active_expert(&mut pass1_pin_mask, eid);
                }
            } else {
                cold_routes.push(r);
                if !cold_tier::is_expert_pinned(&missing_mask, eid) {
                    cold_tier::pin_active_expert(&mut missing_mask, eid);
                    if !missing_unique.contains(&(eid as u16)) {
                        missing_unique.push(eid as u16);
                    }
                }
            }
        }

        let max_io_batch = (256usize / self.exec.num_nodes.max(1)).min(16).max(1);
        let avail_before = match (self.cold_tier.as_ref(), self.tier_plan.as_ref()) {
            (Some(ct), Some(plan)) => ct.count_available_ram_slots(layer_id, &pass1_pin_mask, plan),
            _ => 0,
        };
        let overlap_cnt = missing_unique.len().min(avail_before).min(max_io_batch);

        // If 0 RAM hits and all cold misses fit in 1 batch, fetch and run 1-pass L1D direct pack!
        if ram_routes.is_empty() && overlap_cnt == missing_unique.len() {
            if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                ct.submit_missing_experts(layer_id, &missing_unique, &pass1_pin_mask, &self.exec.shards, plan)
                    .expect("[xflare-cold-tier] submit_missing_experts failed");
                ct.complete_inflight(&self.exec.shards, plan)
                    .expect("[xflare-cold-tier] complete_inflight failed");
            }
            self.execute_grouped_routes(num_tokens, active_tok_mask, &cold_routes, out_f32, out_bf16_opt);
            return;
        }

        // Kick off async 4x9100 PRO `O_DIRECT` reads BEFORE Pass 1 CPU compute!
        // When `lanes_per_node >= 2` and no elastic SMT siblings are parked, run each node's `O_DIRECT pread`
        // inline on its highest pinned lane (`lane == lanes_per_node - 1`) in parallel with `lanes 0..lanes-1`
        // (zero extra OS threads, zero CFS preemption, 0.5 us submit, 24.3 GB/s!).
        let use_inline_cold_io = overlap_cnt > 0
            && !ram_routes.is_empty()
            && self.exec.lanes_per_node >= 2
            && self.exec.max_lanes_per_node == self.exec.lanes_per_node;
        let mut inline_io_prepared = false;
        if overlap_cnt > 0 {
            if use_inline_cold_io {
                let t_sub = Instant::now();
                if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                    let ops = ct
                        .prepare_missing_experts_ops(
                            layer_id,
                            &missing_unique[..overlap_cnt],
                            &pass1_pin_mask,
                            &self.exec.shards,
                            plan,
                        )
                        .expect("[xflare-cold-tier] prepare_missing_experts_ops failed");
                    if !ops.is_empty() {
                        for n in 0..self.exec.num_nodes {
                            unsafe { (*self.exec.cold_io_ops[n].get()).clear(); }
                            self.exec.cold_io_err[n].store(0, Ordering::Relaxed);
                        }
                        for &op in ops {
                            if op.shard_idx < self.exec.num_nodes {
                                unsafe { (*self.exec.cold_io_ops[op.shard_idx].get()).push(op); }
                            }
                        }
                        ct.total_io_submit_ns += t_sub.elapsed().as_nanos() as u64;
                        ct.decode_overlap_calls += 1;
                        inline_io_prepared = true;
                    }
                }
            } else if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                let submitted = ct
                    .submit_missing_experts(
                        layer_id,
                        &missing_unique[..overlap_cnt],
                        &pass1_pin_mask,
                        &self.exec.shards,
                        plan,
                    )
                    .expect("[xflare-cold-tier] overlapped submit_missing_experts failed");
                if submitted > 0 && !ram_routes.is_empty() {
                    ct.decode_overlap_calls += 1;
                }
            }
        }

        let h = self.exec.geom.hidden;
        let skip_inactive_zero = self.exec.skip_inactive_zero.load(Ordering::Relaxed);
        let tok_active = |t: usize| -> bool {
            let w = t >> 6;
            w < 4 && (active_tok_mask[w] & (1u64 << (t & 63))) != 0
        };

        // Initialize FP32 accumulator for active rows (overlapped with in-flight NVMe DMA!)
        if !out_bf16_opt.is_null() {
            unsafe {
                for t in 0..num_tokens {
                    if tok_active(t) {
                        ptr::write_bytes(out_f32.as_mut_ptr().add(t * h), 0, h);
                    } else if !skip_inactive_zero {
                        ptr::write_bytes(out_bf16_opt.add(t * h), 0, h);
                    }
                }
            }
        }

        // Pass 1: CPU compute on RAM-resident experts (overlapped with 4x9100 PRO NVMe DMA!)
        let mut inline_io_wait_ns = 0u64;
        if !ram_routes.is_empty() {
            inline_io_wait_ns = self.execute_grouped_routes_inner(
                num_tokens,
                active_tok_mask,
                &ram_routes,
                out_f32,
                ptr::null_mut(),
                inline_io_prepared,
            );
        }

        let mut batch_routes: Vec<CpuRoute> = Vec::with_capacity(cold_routes.len());

        // Reap overlapped NVMe completions and run Pass 2 on first cold batch at full lanes!
        if overlap_cnt > 0 {
            if inline_io_prepared {
                if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                    ct.finish_prepared_ops(&self.exec.shards, plan, inline_io_wait_ns);
                }
            } else if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                ct.complete_inflight(&self.exec.shards, plan)
                    .expect("[xflare-cold-tier] overlapped complete_inflight failed");
            }
            let mut batch_mask = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
            cold_tier::pin_active_experts(&mut batch_mask, &missing_unique[..overlap_cnt]);
            batch_routes.clear();
            for &r in &cold_routes {
                let ei = (r.expert_id as usize) % num_e;
                if cold_tier::is_expert_pinned(&batch_mask, ei) || missing_unique[..overlap_cnt].contains(&(ei as u16)) {
                    batch_routes.push(r);
                }
            }
            if !batch_routes.is_empty() {
                self.execute_grouped_routes(num_tokens, active_tok_mask, &batch_routes, out_f32, ptr::null_mut());
            }
        }

        // Any overflow cold experts (`missing_unique[overlap_cnt..]`, e.g. S=0 full-layer prefill chunk):
        // Pass 1 is finished, so `ram_routes` are now unpinned and evictable!
        if overlap_cnt < missing_unique.len() {
            let sub_cap = match (self.cold_tier.as_ref(), self.tier_plan.as_ref()) {
                (Some(ct), Some(plan)) => ct
                    .count_available_ram_slots(layer_id, swap_pin_mask, plan)
                    .min(max_io_batch)
                    .max(1),
                _ => 1,
            };
            for chunk in missing_unique[overlap_cnt..].chunks(sub_cap) {
                if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                    ct.submit_missing_experts(layer_id, chunk, swap_pin_mask, &self.exec.shards, plan)
                        .expect("[xflare-cold-tier] overflow submit_missing_experts failed");
                    ct.complete_inflight(&self.exec.shards, plan)
                        .expect("[xflare-cold-tier] overflow complete_inflight failed");
                }
                let mut batch_mask = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
                cold_tier::pin_active_experts(&mut batch_mask, chunk);
                batch_routes.clear();
                for &r in &cold_routes {
                    let ei = (r.expert_id as usize) % num_e;
                    if cold_tier::is_expert_pinned(&batch_mask, ei) || chunk.contains(&(ei as u16)) {
                        batch_routes.push(r);
                    }
                }
                if !batch_routes.is_empty() {
                    self.execute_grouped_routes(num_tokens, active_tok_mask, &batch_routes, out_f32, ptr::null_mut());
                }
            }
        }

        // Final single BF16 rounding pass from FP32 accumulator -> `out_bf16_opt`
        if !out_bf16_opt.is_null() {
            unsafe {
                for t in 0..num_tokens {
                    if tok_active(t) {
                        pack_f32_to_bf16_avx512(out_f32.as_ptr().add(t * h), out_bf16_opt.add(t * h), h);
                    }
                }
            }
        }
    }

    fn execute_grouped_routes(
        &mut self,
        num_tokens: usize,
        active_tok_mask: [u64; 4],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
        out_bf16_opt: *mut u16,
    ) {
        let _ = self.execute_grouped_routes_inner(
            num_tokens,
            active_tok_mask,
            routes,
            out_f32,
            out_bf16_opt,
            false,
        );
    }

    fn execute_grouped_routes_inner(
        &mut self,
        num_tokens: usize,
        active_tok_mask: [u64; 4],
        routes: &[CpuRoute],
        out_f32: &mut [f32],
        out_bf16_opt: *mut u16,
        cold_io_in_pass1: bool,
    ) -> u64 {

        // 2. O(R) direct-indexed grouping by expert_id (up to MAX_GROUP_M tokens/group, zero sort!)
        let mut n_groups = 0usize;
        let mut row_cursor = 0usize;
        let mut touched_keys = [0u16; 512];
        let mut n_touched = 0usize;
        let max_r = routes.len().min(MAX_ROUTES);
        let groups_mut = unsafe {
            std::slice::from_raw_parts_mut(self.exec.groups.as_ptr() as *mut ExpertGroup, MAX_ROUTES)
        };
        for r in &routes[..max_r] {
            let key = (r.expert_id as usize) & 511;
            let mut placed = false;
            let slot = self.slot_lut[key];
            if slot != u16::MAX {
                let g = &mut groups_mut[slot as usize];
                if g.expert_id == r.expert_id && (g.m as usize) < MAX_GROUP_M {
                    let idx = g.m as usize;
                    g.tokens[idx] = r.token_id as u16;
                    g.weights[idx] = r.weight;
                    g.m += 1;
                    g.is_l3_hot |= r.flags & 1;
                    placed = true;
                } else {
                    // Rare collision or >MAX_GROUP_M overflow: linear fallback
                    for g2 in groups_mut[..n_groups].iter_mut() {
                        if g2.expert_id == r.expert_id && (g2.m as usize) < MAX_GROUP_M {
                            let idx = g2.m as usize;
                            g2.tokens[idx] = r.token_id as u16;
                            g2.weights[idx] = r.weight;
                            g2.m += 1;
                            g2.is_l3_hot |= r.flags & 1;
                            placed = true;
                            break;
                        }
                    }
                }
            }
            if !placed {
                groups_mut[n_groups] = ExpertGroup {
                    expert_id: r.expert_id,
                    m: 1,
                    is_l3_hot: r.flags & 1,
                    row_base: 0,
                    tokens: {
                        let mut a = [0u16; MAX_GROUP_M];
                        a[0] = r.token_id as u16;
                        a
                    },
                    weights: {
                        let mut a = [0.0f32; MAX_GROUP_M];
                        a[0] = r.weight;
                        a
                    },
                };
                if slot == u16::MAX {
                    self.slot_lut[key] = n_groups as u16;
                    touched_keys[n_touched] = key as u16;
                    n_touched += 1;
                }
                n_groups += 1;
            }
        }
        for &k in &touched_keys[..n_touched] {
            self.slot_lut[k as usize] = u16::MAX;
        }
        if n_groups > 1 {
            // Execute L3-prestashed hot experts (`is_l3_hot != 0`) FIRST so Zen 4's 32 MiB CCD L3 cache
            // delivers ~350 GB/s/CCD before un-prestashed DDR5 cold experts evict them!
            groups_mut[..n_groups].sort_unstable_by_key(|g| (g.is_l3_hot == 0, g.expert_id));
        }
        for g in groups_mut[..n_groups].iter_mut() {
            g.row_base = row_cursor as u16;
            row_cursor += g.m as usize;
        }

        // 3. SMT-aware single-pass static partitioning (`n_groups <= 128`, `lanes <= 16`):
        // Dynamically engages parked SMT siblings ONLY on compute-heavy batches (`max_r >= smt_route_thresh`)
        // so `c=1` keeps 100% uncontested physical-core DDR5 bandwidth while `c=2/c=4` scales Zen 4 BF16 compute!
        let active_base = self
            .exec
            .active_lanes_per_node
            .load(Ordering::Relaxed)
            .clamp(1, self.exec.max_lanes_per_node.min(MAX_LANES_PER_NODE));
        let use_smt = !cold_io_in_pass1
            && self.exec.max_lanes_per_node > active_base
            && max_r >= self.exec.smt_route_thresh;
        let downshift_m1 = !cold_io_in_pass1
            && self.exec.m1_phys_only
            && active_base > self.exec.phys_cores_per_node
            && max_r <= n_groups;
        let lanes = if cold_io_in_pass1 {
            (self.exec.lanes_per_node - 1).max(1)
        } else if use_smt {
            self.exec.max_lanes_per_node
        } else if downshift_m1 {
            self.exec.phys_cores_per_node.max(1)
        } else {
            active_base
        };
        let static_part = !self.exec.force_guided && n_groups <= 128 && lanes <= MAX_LANES_PER_NODE;
        self.exec.use_static_partition.store(static_part, Ordering::Relaxed);
        if static_part {
            let mut w_cum = [0usize; MAX_LANES_PER_NODE + 1];
            let sh0 = &self.exec.shards[0];
            let group_cost = |g: &ExpertGroup| -> usize {
                match sh0.expert_format(g.expert_id as usize) {
                    ExpertFormat::Mxfp8Block32 => (2 + g.m as usize) * 2,
                    ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                        let m = g.m as usize;
                        if m <= 2 { 4 + m } else { 5 + m }
                    }
                    ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => 5 + g.m as usize,
                }
            };
            let mut base_weight_sum = 0usize;
            for g in &groups_mut[..n_groups] {
                base_weight_sum += group_cost(g);
            }
            for n in 0..self.exec.num_nodes {
                let w_tot = compute_topology_lane_weights(
                    &self.exec.lane_phys_core_id[n],
                    lanes,
                    &mut w_cum,
                );
                let i_n = self.exec.shards[n].inter_per_node;
                let h_n = self.exec.shards[n].hidden_per_node;
                let quads = h_n / 4;
                let mut prev_r = 0usize;
                self.exec.phase_b_lane_r[n][0].store(0, Ordering::Relaxed);
                for l in 1..lanes {
                    let q_idx = (w_cum[l] * quads + w_tot / 2) / w_tot;
                    let r_val = (q_idx * 4).clamp(prev_r, h_n);
                    self.exec.phase_b_lane_r[n][l].store(r_val as u32, Ordering::Relaxed);
                    prev_r = r_val;
                }
                self.exec.phase_b_lane_r[n][lanes].store(h_n as u32, Ordering::Relaxed);

                let total_gu_rows = n_groups * i_n;
                let align = if n_groups >= 10 && lanes <= 8 && (i_n % 32) == 0 {
                    32usize
                } else if (i_n % 8) == 0 {
                    8usize
                } else {
                    4usize
                };
                let total_cost = base_weight_sum * i_n;
                self.exec.phase_a_lane_q[n][0].store(0, Ordering::Relaxed);
                if total_cost == 0 {
                    for l in 1..=lanes {
                        self.exec.phase_a_lane_q[n][l].store(0, Ordering::Relaxed);
                    }
                } else {
                    let mut cur_g = 0usize;
                    let mut cur_r = 0usize;
                    let mut acc_cost = 0usize;
                    let mut prev_q = 0usize;
                    for l in 1..lanes {
                        let target = (w_cum[l] * total_cost + w_tot / 2) / w_tot;
                        while cur_g < n_groups {
                            let w = group_cost(&groups_mut[cur_g]);
                            let rem_r = i_n - cur_r;
                            let rem_c = rem_r * w;
                            if acc_cost + rem_c <= target {
                                acc_cost += rem_c;
                                cur_g += 1;
                                cur_r = 0;
                            } else {
                                let need_r = (target.saturating_sub(acc_cost) + w / 2) / w;
                                cur_r = (cur_r + need_r).min(i_n);
                                acc_cost += need_r * w;
                                break;
                            }
                        }
                        let raw_q = (cur_g * i_n + cur_r).min(total_gu_rows);
                        let aligned_q = ((raw_q + align / 2) / align * align)
                            .clamp(prev_q, total_gu_rows);
                        self.exec.phase_a_lane_q[n][l].store(aligned_q as u32, Ordering::Relaxed);
                        prev_q = aligned_q;
                    }
                    self.exec.phase_a_lane_q[n][lanes].store(total_gu_rows as u32, Ordering::Relaxed);
                }
            }
        } else {
            for n in 0..self.exec.num_nodes {
                self.exec.node_phase_a_next[n].0.store(0, Ordering::Relaxed);
                self.exec.node_phase_b_next[n].0.store(0, Ordering::Relaxed);
            }
        }
        self.exec.all_tokens_active.store(false, Ordering::Relaxed);
        self.exec.phase_b_zero_f32.store(!out_bf16_opt.is_null(), Ordering::Relaxed);
        for w in 0..4 {
            self.exec.active_tok_mask[w].store(active_tok_mask[w], Ordering::Relaxed);
        }
        self.exec.num_tokens_active.store(num_tokens as u32, Ordering::Relaxed);
        self.exec.num_groups.store(n_groups as u32, Ordering::Relaxed);
        self.exec.out_f32.store(out_f32.as_mut_ptr() as u64, Ordering::Relaxed);
        self.exec.out_bf16.store(out_bf16_opt as u64, Ordering::Relaxed);

        self.seq += 1;
        let seq = self.seq;
        self.exec.publish_job_ex(seq, lanes, TaskKind::MoeForward, cold_io_in_pass1);
        if lanes > self.exec.lanes_per_node {
            self.exec.smt_wake_calls.fetch_add(1, Ordering::Relaxed);
            self.exec
                .smt_job_seq
                .0
                .swap(pack_job(seq, lanes, TaskKind::MoeForward, cold_io_in_pass1), Ordering::SeqCst);
            if self.exec.smt_parked.0.load(Ordering::SeqCst) > 0 {
                self.exec.smt_futex.0.fetch_add(1, Ordering::SeqCst);
                futex_wake_all(&self.exec.smt_futex);
            }
        }
        run_worker_job(
            &self.exec,
            0,
            self.exec.lanes_per_node - 1,
            seq,
            lanes,
            TaskKind::MoeForward as u32,
            cold_io_in_pass1,
            &mut self.blackhole,
        );

        // Wait for all 8 NUMA nodes to finish Phase B
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
        let mut io_wait_ns = 0u64;
        if cold_io_in_pass1 {
            let t_w = Instant::now();
            for n in 0..self.exec.num_nodes {
                while self.exec.node_cold_io_done_seq[n].0.load(Ordering::Acquire) < seq {
                    std::hint::spin_loop();
                }
                let e = self.exec.cold_io_err[n].load(Ordering::Relaxed);
                if e != 0 {
                    panic!("[xflare-cold-tier] inline O_DIRECT pread failed on node {n}: errno={e}");
                }
            }
            io_wait_ns = t_w.elapsed().as_nanos() as u64;
        }
        io_wait_ns
    }

    pub fn num_nodes(&self) -> usize {
        self.exec.num_nodes
    }

    /// ABI v10.4 Single-Shot Batched Medium Prefill (`256 < T <= MAX_BATCH_PREFILL_TOKENS`).
    ///
    /// Groups all `num_tokens * top_k` GPU-filtered cold routes by `expert_id` in `O(E + R)` and
    /// executes **expert-partitioned waves** (`<= MAX_ROUTES` routes per wave) across all NUMA nodes:
    /// - Each cold expert's DDR5 weights are read **1.00x** (eliminating the `2x..4x` redundant DDR5
    ///   weight reads of the `256`-token chunk loop!).
    /// - Multi-group experts (`M > 12`) disable NTA (`is_l3_hot = 1`) so consecutive `M=12` chunks
    ///   reuse weights directly out of L2/L3 cache.
    /// - Accumulates all waves in FP32 (`out_f32`, parallel-zeroed on Wave 0) and performs a single
    ///   parallel AVX-512 BF16 rounding pass into `out_bf16` on the final wave (0-ULP / TVD=0!).
    ///
    /// Returns `(total_routes, num_waves)`.
    pub fn forward_bf16_batch_prefill(
        &mut self,
        layer_id: usize,
        num_tokens: usize,
        top_k: usize,
        x_bf16: &[u16],
        miss_ids: &[i32],
        weights: &[f32],
        out_f32: &mut [f32],
        out_bf16: &mut [u16],
    ) -> (usize, usize) {
        let h = self.exec.geom.hidden;
        let num_e = self.exec.geom.num_experts;
        if num_tokens == 0 || top_k == 0 || num_e == 0 {
            return (0, 0);
        }
        debug_assert!(num_tokens <= mailbox::MAX_BATCH_PREFILL_TOKENS);
        debug_assert!(x_bf16.len() >= num_tokens * h);
        debug_assert!(out_f32.len() >= num_tokens * h);
        debug_assert!(out_bf16.len() >= num_tokens * h);
        let nr = (num_tokens * top_k).min(miss_ids.len()).min(weights.len());

        // 1. O(E + R) counting bucket over local expert IDs [0..num_e)
        let mut counts = vec![0usize; num_e];
        let mut total_routes = 0usize;
        for idx in 0..nr {
            let eid = miss_ids[idx];
            let w = weights[idx];
            if eid >= 0 && (eid as usize) < num_e && w != 0.0 {
                counts[eid as usize] += 1;
                total_routes += 1;
            }
        }
        if total_routes == 0 {
            out_bf16[..num_tokens * h].fill(0);
            return (0, 0);
        }

        let mut offsets = vec![0usize; num_e + 1];
        for e in 0..num_e {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        let mut cursors = offsets[..num_e].to_vec();
        let mut sorted_toks = vec![0u16; total_routes];
        let mut sorted_wts = vec![0.0f32; total_routes];
        for idx in 0..nr {
            let eid = miss_ids[idx];
            let w = weights[idx];
            if eid >= 0 && (eid as usize) < num_e && w != 0.0 {
                let e = eid as usize;
                let pos = cursors[e];
                cursors[e] = pos + 1;
                sorted_toks[pos] = (idx / top_k) as u16;
                sorted_wts[pos] = w;
            }
        }

        // 2. Partition experts into resident-first single-pass `BatchExpertSpan` waves (`<= BATCH_SPAN_MAX_M`
        //    per span, `<= MAX_ROUTES` routes per wave). When NVMe cold-tail tiering is active, schedule
        //    RAM-resident experts FIRST and asynchronously prefetch NVMe cold-tail experts via 8-worker
        //    `O_DIRECT` in parallel with the preceding resident wave's ZMM compute (~0 ms visible NVMe stall!).
        let has_cold = self.cold_tier.is_some() && self.tier_plan.is_some();
        let cold_wave_cap: usize = match (self.cold_tier.as_ref(), self.tier_plan.as_ref()) {
            (Some(ct), Some(plan)) => ct
                .count_available_ram_slots(layer_id, &[0u64; cold_tier::EXPERT_PIN_MASK_WORDS], plan)
                .max(1),
            _ => usize::MAX,
        };
        let cold_io_batch_cap: usize = (256 / self.exec.num_nodes.max(1)).max(1);
        let layer_base = layer_id * num_e;

        struct WaveSlice {
            global_eid: u16,
            start: usize,
            end: usize,
            multi_group: bool,
        }
        let build_waves_for = |eids: &[usize], cap_unique: usize| -> Vec<Vec<WaveSlice>> {
            let mut out: Vec<Vec<WaveSlice>> = Vec::new();
            let mut cur_wave: Vec<WaveSlice> = Vec::new();
            let mut cur_routes = 0usize;
            let mut cur_spans = 0usize;
            let mut cur_unique = 0usize;
            let mut last_eid = u16::MAX;
            for &e in eids {
                let cnt = counts[e];
                if cnt == 0 {
                    continue;
                }
                let global_eid = (layer_base + e) as u16;
                let mut s = offsets[e];
                let e_end = offsets[e + 1];
                let multi_group = cnt > MAX_GROUP_M;
                while s < e_end {
                    let rem = e_end - s;
                    let take = rem.min(BATCH_SPAN_MAX_M).min(MAX_ROUTES);
                    let adds_e = usize::from(global_eid != last_eid);
                    let need_flush = !cur_wave.is_empty()
                        && (cur_routes + take > MAX_ROUTES
                            || cur_spans + 1 > MAX_ROUTES
                            || cur_unique + adds_e > cap_unique);
                    if need_flush {
                        out.push(std::mem::take(&mut cur_wave));
                        cur_routes = 0;
                        cur_spans = 0;
                        cur_unique = 0;
                        last_eid = u16::MAX;
                    }
                    let added_after = usize::from(global_eid != last_eid);
                    cur_wave.push(WaveSlice {
                        global_eid,
                        start: s,
                        end: s + take,
                        multi_group,
                    });
                    cur_routes += take;
                    cur_spans += 1;
                    cur_unique += added_after;
                    last_eid = global_eid;
                    s += take;
                }
            }
            if !cur_wave.is_empty() {
                out.push(cur_wave);
            }
            out
        };

        let mut res_eids: Vec<usize> = Vec::with_capacity(num_e);
        let mut miss_eids: Vec<usize> = Vec::new();
        for e in 0..num_e {
            if counts[e] == 0 {
                continue;
            }
            if has_cold && !self.exec.shards[0].is_ram_resident(layer_base + e) {
                miss_eids.push(e);
            } else {
                res_eids.push(e);
            }
        }
        // Sort resident experts descending by hit count so heavy experts start first in Phase A guided queue
        res_eids.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        miss_eids.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));

        struct BatchNtaGuard(Arc<SharedExec>);
        impl Drop for BatchNtaGuard {
            fn drop(&mut self) {
                self.0.batch_stream_nta.store(false, Ordering::Relaxed);
            }
        }
        let nta_min_experts: usize = std::env::var("XFLARE_BATCH_NTA_MIN_EXPERTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let unique_cold_experts = res_eids.len() + miss_eids.len();
        let enable_batch_nta = nta_min_experts > 0 && unique_cold_experts > nta_min_experts;
        self.exec.batch_stream_nta.store(enable_batch_nta, Ordering::Relaxed);
        let _batch_nta_guard = BatchNtaGuard(Arc::clone(&self.exec));

        let mut res_waves = build_waves_for(&res_eids, usize::MAX);
        let miss_waves = if !miss_eids.is_empty() {
            let cap = cold_wave_cap.min(cold_io_batch_cap).max(1);
            build_waves_for(&miss_eids, cap)
        } else {
            Vec::new()
        };

        // If we have cold misses AND only 1 resident wave (e.g. T=512..768) with insufficient free
        // spare slots to prefetch without evicting active resident experts, peel off `head_e` finished
        // experts into Wave 0 so Wave 1 can compute 100% overlapped with async O_DIRECT cold prefetch!
        if !miss_waves.is_empty() && res_waves.len() == 1 && res_eids.len() >= 2 {
            let need_cold = miss_waves[0]
                .iter()
                .map(|ws| ws.global_eid)
                .collect::<std::collections::HashSet<_>>()
                .len();
            let free_spare = self
                .tier_plan
                .as_ref()
                .and_then(|p| p.free_cold_slots.get(layer_id))
                .map(|v| v.len())
                .unwrap_or(0);
            if free_spare < need_cold && res_eids.len() > need_cold + 4 {
                // Keep lightweight experts in head wave (fast ~2-3ms) so the heavier tail wave hides 100% of NVMe!
                let head_cnt = (need_cold + 4).min(res_eids.len() / 2);
                let split_at = res_eids.len() - head_cnt;
                let tail_res = &res_eids[..split_at];
                let head_res = &res_eids[split_at..];
                let mut w_head = build_waves_for(head_res, usize::MAX);
                let w_tail = build_waves_for(tail_res, usize::MAX);
                w_head.extend(w_tail);
                res_waves = w_head;
            }
        }

        let n_res_waves = res_waves.len();
        let mut waves: Vec<Vec<WaveSlice>> = Vec::with_capacity(n_res_waves + miss_waves.len());
        waves.extend(res_waves);
        waves.extend(miss_waves);

        // 3. Execute waves in sequence: Wave 0 zeroes `out_f32`, last wave packs `out_bf16`.
        let num_waves = waves.len();
        self.exec.x_bf16_ext.store(x_bf16.as_ptr() as u64, Ordering::Relaxed);
        self.exec.batch_toks_ptr.store(sorted_toks.as_ptr() as u64, Ordering::Relaxed);
        self.exec.batch_wts_ptr.store(sorted_wts.as_ptr() as u64, Ordering::Relaxed);
        self.exec.batch_span_mode.store(true, Ordering::Relaxed);
        self.exec.all_tokens_active.store(true, Ordering::Relaxed);
        self.exec.skip_inactive_zero.store(true, Ordering::Relaxed);
        self.exec.out_f32.store(out_f32.as_mut_ptr() as u64, Ordering::Relaxed);

        let active_base = self
            .exec
            .active_lanes_per_node
            .load(Ordering::Relaxed)
            .clamp(1, self.exec.max_lanes_per_node.min(MAX_LANES_PER_NODE));
        // Optional lane override for compute-bound batch prefill benchmarking/tuning (0 = auto).
        static BP_LANES_OVERRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let bp_lanes_ov = *BP_LANES_OVERRIDE.get_or_init(|| {
            std::env::var("XFLARE_BATCH_PREFILL_LANES")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0)
        });
        let mut wave_global_eids: Vec<u16> = Vec::new();
        let mut next_cold_eids: Vec<u16> = Vec::new();
        let mut async_cold_submitted_for: Option<usize> = None;

        for (w_idx, wave) in waves.iter().enumerate() {
            if has_cold {
                // If this wave's cold experts were prefetched asynchronously during the previous wave,
                // finalize the in-flight O_DIRECT reads now (normally ~0.0 ms wait!).
                if async_cold_submitted_for == Some(w_idx) {
                    if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                        if ct.has_inflight() {
                            if let Err(e) = ct.complete_inflight(&self.exec.shards, plan) {
                                panic!("[xflare-cold-tier] FATAL async batch-prefill cold complete failed for layer {layer_id}: {e}");
                            }
                        }
                    }
                    async_cold_submitted_for = None;
                }
                // Guarantee every expert in this wave is resident (no-op for resident waves & prefetched cold waves).
                wave_global_eids.clear();
                let mut any_missing = false;
                for ws in wave {
                    if wave_global_eids.last().copied() != Some(ws.global_eid) {
                        wave_global_eids.push(ws.global_eid);
                    }
                    if !self.exec.shards[0].is_ram_resident(ws.global_eid as usize) {
                        any_missing = true;
                    }
                }
                if any_missing {
                    self.ensure_global_experts_resident(&wave_global_eids);
                }

                // Lookahead: if `w_idx + 1` is a cold-miss wave, asynchronously submit its O_DIRECT
                // fetches RIGHT NOW so 8 NVMe shard workers run 100% overlapped with `w_idx`'s ZMM compute!
                if w_idx + 1 < num_waves && w_idx + 1 >= n_res_waves && async_cold_submitted_for.is_none() {
                    next_cold_eids.clear();
                    for ws in &waves[w_idx + 1] {
                        let le = (ws.global_eid as usize) % num_e;
                        if !self.exec.shards[0].is_ram_resident(ws.global_eid as usize)
                            && !next_cold_eids.contains(&(le as u16))
                        {
                            next_cold_eids.push(le as u16);
                        }
                    }
                    if !next_cold_eids.is_empty() {
                        // Pin EVERY expert in `w_idx` (and any remaining resident waves) so prefetch NEVER
                        // evicts an expert that is currently executing or still needed later!
                        let mut pin_mask = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
                        for ws in wave {
                            cold_tier::pin_active_expert(&mut pin_mask, (ws.global_eid as usize) % num_e);
                        }
                        for fut_w in (w_idx + 1)..n_res_waves {
                            for ws in &waves[fut_w] {
                                cold_tier::pin_active_expert(&mut pin_mask, (ws.global_eid as usize) % num_e);
                            }
                        }
                        if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
                            let avail = ct.count_available_ram_slots(layer_id, &pin_mask, plan);
                            if avail >= next_cold_eids.len() {
                                match ct.submit_missing_experts(
                                    layer_id,
                                    &next_cold_eids,
                                    &pin_mask,
                                    &self.exec.shards,
                                    plan,
                                ) {
                                    Ok(n) if n > 0 => {
                                        async_cold_submitted_for = Some(w_idx + 1);
                                    }
                                    Ok(_) => {}
                                    Err(_) => {}
                                }
                            }
                        }
                    }
                }
            }

            let spans_mut = unsafe {
                std::slice::from_raw_parts_mut(
                    self.exec.batch_spans.as_ptr() as *mut BatchExpertSpan,
                    MAX_ROUTES,
                )
            };
            let mut n_spans = 0usize;
            let mut row_cursor = 0usize;
            for ws in wave {
                let len = ws.end - ws.start;
                spans_mut[n_spans] = BatchExpertSpan {
                    expert_id: ws.global_eid,
                    is_l3_hot: if ws.multi_group { 1 } else { 0 },
                    _pad: 0,
                    row_base: row_cursor as u16,
                    len: len as u16,
                    start: ws.start as u32,
                };
                n_spans += 1;
                row_cursor += len;
            }

            let r0_busy = self
                .r0_inflight_pair
                .as_ref()
                .map_or(false, |(done_a, sent)| done_a.load(Ordering::Acquire) < *sent);
            let lanes = if bp_lanes_ov > 0 {
                bp_lanes_ov.clamp(1, self.exec.max_lanes_per_node.min(MAX_LANES_PER_NODE))
            } else if r0_busy {
                // T5-3 lockstep disjoint physical-core split with `xflare-stage-ring-r0`
                // (Guardrail 5-3A: `has_cold_tier` or `num_tokens <= 2048` always stays 5/3!).
                let (bp_c, _rep_c) = compute_bp_repack_core_split(
                    self.exec.phys_cores_per_node,
                    num_tokens,
                    self.cold_tier.is_some(),
                    configured_bp4k_repack_cores(),
                );
                bp_c.min(active_base)
            } else if self.exec.max_lanes_per_node > active_base
                && row_cursor >= self.exec.smt_route_thresh
            {
                self.exec.max_lanes_per_node
            } else {
                active_base
            };
            self.exec.use_static_partition.store(false, Ordering::Relaxed);
            for n in 0..self.exec.num_nodes {
                self.exec.node_phase_a_next[n].0.store(0, Ordering::Relaxed);
                self.exec.node_phase_b_next[n].0.store(0, Ordering::Relaxed);
            }
            self.exec.num_tokens_active.store(num_tokens as u32, Ordering::Relaxed);
            self.exec.num_groups.store(n_spans as u32, Ordering::Relaxed);
            self.exec.phase_b_zero_f32.store(w_idx == 0, Ordering::Relaxed);
            let out_bf16_ptr = if w_idx + 1 == num_waves {
                out_bf16.as_mut_ptr()
            } else {
                ptr::null_mut()
            };
            self.exec.out_bf16.store(out_bf16_ptr as u64, Ordering::Relaxed);

            self.seq += 1;
            let seq = self.seq;
            self.exec.publish_job_ex(seq, lanes, TaskKind::MoeForward, false);
            if lanes > self.exec.lanes_per_node {
                self.exec.smt_wake_calls.fetch_add(1, Ordering::Relaxed);
                self.exec.smt_job_seq.0.swap(
                    pack_job(seq, lanes, TaskKind::MoeForward, false),
                    Ordering::SeqCst,
                );
                if self.exec.smt_parked.0.load(Ordering::SeqCst) > 0 {
                    self.exec.smt_futex.0.fetch_add(1, Ordering::SeqCst);
                    futex_wake_all(&self.exec.smt_futex);
                }
            }
            run_worker_job(
                &self.exec,
                0,
                self.exec.lanes_per_node - 1,
                seq,
                lanes,
                TaskKind::MoeForward as u32,
                false,
                &mut self.blackhole,
            );
            for n in 0..self.exec.num_nodes {
                while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                    std::hint::spin_loop();
                }
            }
        }

        // Safety cleanup in case any async prefetch remained in flight
        if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_mut()) {
            if ct.has_inflight() {
                let _ = ct.complete_inflight(&self.exec.shards, plan);
            }
        }

        self.exec.batch_span_mode.store(false, Ordering::Relaxed);
        self.exec.batch_toks_ptr.store(0, Ordering::Relaxed);
        self.exec.batch_wts_ptr.store(0, Ordering::Relaxed);
        self.exec.all_tokens_active.store(false, Ordering::Relaxed);
        self.exec.phase_b_zero_f32.store(false, Ordering::Relaxed);
        self.exec.skip_inactive_zero.store(false, Ordering::Relaxed);
        (total_routes, num_waves)
    }


    /// Repack a single expert's TP-sharded `b12x` slice (`MXFP4` or `NVFP4`) across all persistent NUMA lanes.
    pub fn repack_tp_single_expert_parallel(
        &mut self, tp_rank: usize, tp_world: usize, global_eid: usize, slab_base: *mut u8,
    ) {
        self.repack_tp_single_expert_parallel_ex(tp_rank, tp_world, global_eid, slab_base, 2);
    }

    pub fn repack_tp_single_expert_parallel_ex(
        &mut self, tp_rank: usize, tp_world: usize, global_eid: usize, slab_base: *mut u8, g1_cols: usize,
    ) {
        if self.cold_tier.is_some() && !self.exec.shards[0].is_ram_resident(global_eid) {
            self.ensure_global_experts_resident(&[global_eid as u16]);
        }
        self.seq += 1;
        let seq = self.seq;
        unsafe { *(self.exec.stage_experts.as_ptr() as *mut u16) = global_eid as u16; }
        self.exec.stage_count.store(1, Ordering::Relaxed);
        self.exec.stage_slab_ptr.store(slab_base as u64, Ordering::Relaxed);
        self.exec.stage_tp_rank.store(tp_rank as u32, Ordering::Relaxed);
        self.exec.stage_tp_world.store(tp_world as u32, Ordering::Relaxed);
        self.exec.stage_g1_cols.store(if g1_cols == 1 { 1 } else { 2 }, Ordering::Relaxed);
        let jl = self.exec.lanes_per_node;
        self.exec.publish_job(seq, jl, TaskKind::RepackTpSingleExpert);
        let disp_lane = self.exec.lanes_per_node - 1;
        run_worker_job(&self.exec, 0, disp_lane, seq, jl, TaskKind::RepackTpSingleExpert as u32, false, &mut self.blackhole);
        for n in 0..self.exec.num_nodes {
            while self.exec.node_done_seq[n].0.load(Ordering::Acquire) < seq {
                std::hint::spin_loop();
            }
        }
    }

    pub fn repack_tp_single_expert(
        shards: &[NodeWeightShard], geom: MoeGeometry, tp_rank: usize, tp_world: usize, global_eid: usize, slab_base: *mut u8,
    ) {
        Self::repack_tp_single_expert_ex(shards, geom, tp_rank, tp_world, global_eid, slab_base, 2);
    }

    pub fn repack_tp_single_expert_ex(
        shards: &[NodeWeightShard], geom: MoeGeometry, tp_rank: usize, tp_world: usize, global_eid: usize, slab_base: *mut u8, g1_cols: usize,
    ) {
        let slice_geom = MoeGeometry { inter: geom.inter / tp_world, ..geom };
        let fmt = shards[0].expert_format(global_eid);
        let layout = stage::StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, 1, g1_cols);
        unsafe { stage::repack_expert_tp_slice_b12x_ex(shards, geom, &layout, global_eid, 0, slab_base, tp_rank, tp_world); }
    }

    pub fn create_tp_repack_pool(worker_cpus: &[usize]) -> TpRepackPool {
        TpRepackPool::new(worker_cpus)
    }

    pub fn repack_tp_tile_range(
        shards: &[NodeWeightShard], geom: MoeGeometry, tp_rank: usize, tp_world: usize,
        ids: &[u16; stage::STAGE_TILE_EXPERTS], s0: usize, s1: usize, slab_base: *mut u8, worker_cpus: &[usize],
    ) {
        Self::repack_tp_tile_range_ex(shards, geom, tp_rank, tp_world, ids, s0, s1, slab_base, worker_cpus, 2);
    }

    pub fn repack_tp_tile_range_ex(
        shards: &[NodeWeightShard], geom: MoeGeometry, tp_rank: usize, tp_world: usize,
        ids: &[u16; stage::STAGE_TILE_EXPERTS], s0: usize, s1: usize, slab_base: *mut u8, worker_cpus: &[usize], g1_cols: usize,
    ) {
        let jobs: Vec<(usize, usize)> = (s0..s1.min(stage::STAGE_TILE_EXPERTS))
            .filter_map(|slot| {
                let gid = ids[slot];
                if gid == u16::MAX { None } else { Some((slot, gid as usize)) }
            })
            .collect();
        if jobs.is_empty() { return; }
        let slice_geom = MoeGeometry { inter: geom.inter / tp_world, ..geom };
        let fmt = shards[0].expert_format(jobs[0].1);
        let layout = stage::StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, stage::STAGE_TILE_EXPERTS, g1_cols);
        let max_thr = if worker_cpus.is_empty() { 24 } else { worker_cpus.len().min(32) };
        let n_thr = jobs.len().min(max_thr);
        if n_thr <= 1 {
            for (slot, gid) in jobs {
                unsafe { stage::repack_expert_tp_slice_b12x_ex(shards, geom, &layout, gid, slot, slab_base, tp_rank, tp_world); }
            }
            return;
        }
        let slab_addr = slab_base as usize;
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        std::thread::scope(|sc| {
            for (t_idx, part) in jobs.chunks(chunk).enumerate() {
                let cpu_opt = if !worker_cpus.is_empty() { Some(worker_cpus[t_idx % worker_cpus.len()]) } else { None };
                sc.spawn(move || {
                    if let Some(c) = cpu_opt { pin_current_thread(c); }
                    let dst = slab_addr as *mut u8;
                    for &(slot, gid) in part {
                        unsafe { stage::repack_expert_tp_slice_b12x_ex(shards, geom, &layout, gid, slot, dst, tp_rank, tp_world); }
                    }
                });
            }
        });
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
        let mut seed_ema_priors = vec![vec![0.0f32; num_experts]; num_layers];
        let mut miss_counts = vec![vec![0u64; num_experts]; num_layers];

        // Optional cold-tail & elastic hot-swap warm-start from `seed_profile_path`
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
                            let layer_hot_slots = cfg
                                .initial_hot_eids
                                .as_ref()
                                .and_then(|m| m.get(lid))
                                .map(|v| v.len())
                                .filter(|&n| n > 0)
                                .unwrap_or(cfg.hot_slots);
                            let top_cnt = pairs.first().map(|x| x.1).unwrap_or(1.0).max(1e-9);
                            for (rank, &(e, cnt)) in pairs.iter().enumerate() {
                                if cnt > 0.0 && rank < 160 {
                                    let frac = (cnt / top_cnt).clamp(0.0, 1.0) as f32;
                                    seed_ema_priors[lid][e] = if rank < layer_hot_slots {
                                        // Gentle prior for known top-S experts so cold-start aligns quickly without freezing live domain shifts
                                        1.2 + 1.4 * frac.sqrt()
                                    } else {
                                        1.05 * (-(rank as f32) / 48.0).exp()
                                    };
                                }
                            }
                            let start = layer_hot_slots.min(pairs.len());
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
                            "[xflare-cpu] Cold-tail L3 & elastic hot-swap priors loaded from {:?} ({} layers, skipping top {} GPU hot slots)",
                            seed_path, seeded_layers, cfg.hot_slots
                        );
                    }
                }
            }
        }
        let mut last_prestashed_layer: usize = usize::MAX;
        let mut last_prestashed = [u16::MAX; 32];
        let mut last_prestashed_cnt: usize = 0;
        let l3_hot_first = std::env::var("XFLARE_L3_HOT_FIRST")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);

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
        let mut gpu_timeouts: u64 = 0;
        let mut max_single_slab_bytes = stage::StageSlabLayout::for_geometry(self.exec.geom, 1).slab_bytes;
        let mut max_tile_slab_bytes =
            stage::StageSlabLayout::for_geometry(self.exec.geom, stage::STAGE_TILE_EXPERTS).slab_bytes;
        for &fmt in self.exec.shards[0].expert_fmt.iter() {
            let s1 = stage::StageSlabLayout::for_format(self.exec.geom, fmt, 1).slab_bytes;
            let st = stage::StageSlabLayout::for_format(self.exec.geom, fmt, stage::STAGE_TILE_EXPERTS).slab_bytes;
            if s1 > max_single_slab_bytes {
                max_single_slab_bytes = s1;
            }
            if st > max_tile_slab_bytes {
                max_tile_slab_bytes = st;
            }
        }
        let tp_world = cfg.tp_world.max(1);
        let slice_geom = MoeGeometry {
            inter: self.exec.geom.inter / tp_world,
            ..self.exec.geom
        };
        if tp_world > 1 {
            max_single_slab_bytes =
                stage::StageSlabLayout::for_tp_slice_ex(ExpertFormat::Mxfp4Block32, slice_geom, 1, 2).slab_bytes;
            max_tile_slab_bytes = stage::StageSlabLayout::for_tp_slice_ex(
                ExpertFormat::Mxfp4Block32, slice_geom, stage::STAGE_TILE_EXPERTS, 2,
            ).slab_bytes;
            for &fmt in self.exec.shards[0].expert_fmt.iter() {
                let s1 = stage::StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, 1, 2).slab_bytes;
                let st = stage::StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, stage::STAGE_TILE_EXPERTS, 2).slab_bytes;
                if s1 > max_single_slab_bytes { max_single_slab_bytes = s1; }
                if st > max_tile_slab_bytes { max_tile_slab_bytes = st; }
            }
        }
        let mut swapper = swap::DynamicHotSwapper::new_with_max_slab(
            self.exec.geom,
            max_single_slab_bytes,
            num_layers,
            num_experts,
            cfg.dyn_swaps_per_step,
            cfg.cuda_context,
        );
        if tp_world > 1 {
            swapper.configure_tp_peers_with_formats(tp_world, &cfg.tp_peers, &self.exec.shards[0].expert_fmt);
        }
        if self.tier_plan.as_ref().is_some_and(|p| p.vram_exclusive) {
            swapper.set_vram_exclusive(true);
        }
        swapper.set_cpushare_prefill(cfg.cpushare_prefill);
        swapper.set_seed_priors(&seed_ema_priors);
        if let Some(ref init_hot) = cfg.initial_hot_eids {
            swapper.seed_initial_tiles_from_hot_eids_with_cold_order(
                init_hot,
                cfg.cold_rank_order.as_deref(),
                cfg.stage_tile_experts,
                cfg.dyn_swaps_per_step > 0,
            );
        }
        let shared_layer_tiles = swapper.shared_layer_tiles();
        let mut stage_dma: Option<swap::StageDmaEngine> = None;
        let mut stage_dma_failed = false;
        let mut cpushare: Option<swap::CpuShareEngine> = None;
        let mut cpushare_failed = false;
        let mut batch_prefill_dma: Option<swap::BatchPrefillDma> = None;
        let mut batch_prefill_failed = false;
        let mut peer_stage_handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
        let peer_stop = Arc::new(AtomicBool::new(false));
        enum R0StageDmaJob {
            PrefetchRing {
                layer_id: usize,
                n_pref: usize,
                pref_tiles: [[u16; stage::STAGE_TILE_EXPERTS]; mailbox::MAX_STAGE_RING_BUFS],
                stream_seq: u64,
                sync_ack: bool,
            },
            DmaTile {
                layer_id: usize,
                cur_ids: [u16; stage::STAGE_TILE_EXPERTS],
                next_ids: [u16; stage::STAGE_TILE_EXPERTS],
                has_next: bool,
                next_layer_hint: Option<usize>,
                planes: swap::StagePlanes,
                epoch_seq: u64,
            },
        }
        let r0_ring_epoch = Arc::new(AtomicU64::new(0));
        let r0_ring_done_seq = Arc::new(AtomicU64::new(0));
        let r0_bp_tokens = Arc::new(AtomicUsize::new(0));
        let bp4k_repack_cores = configured_bp4k_repack_cores();
        let mut r0_ring_sent_seq: u64 = 0;
        let mut r0_pinned_slots: Vec<(usize, u16)> = Vec::with_capacity(128);
        let mut r0_ring_tx: Option<std::sync::mpsc::SyncSender<Option<R0StageDmaJob>>> = None;
        let mut r0_ring_ack_rx: Option<std::sync::mpsc::Receiver<bool>> = None;
        let mut r0_ring_return_rx: Option<std::sync::mpsc::Receiver<Option<swap::StageDmaEngine>>> = None;
        let mut r0_ring_handle: Option<std::thread::JoinHandle<()>> = None;
        let mut sam_handle: Option<std::thread::JoinHandle<()>> = None;
        let mut r0_stage_cpus: Vec<usize> = Vec::new();
        let mut r0_repack_pool: Option<TpRepackPool> = None;
        let auto_stage_cold_per_layer = self.exec.geom.num_experts.saturating_sub(cfg.hot_slots);
        let auto_stage_tpl = (auto_stage_cold_per_layer + stage::STAGE_TILE_EXPERTS - 1) / stage::STAGE_TILE_EXPERTS;
        let auto_stage_layers = if cfg.num_layers == 40 { 20 } else { cfg.num_layers.max(1) };
        let auto_stage_cap = auto_stage_tpl
            .saturating_mul(auto_stage_layers)
            .saturating_add(8)
            .clamp(16, 256);
        let planned_stage_slabs = swap::StageDmaEngine::plan_stage_slabs(
            max_tile_slab_bytes,
            tp_world,
            auto_stage_cap,
        );
        if cfg.cuda_context != 0 {
            swapper.eager_init();
            match swap::StageDmaEngine::init_with_max_slab_on_numa_tp_slabs_tpl(
                slice_geom,
                max_tile_slab_bytes,
                cfg.cuda_context,
                0,
                cfg.rank0_numa_node,
                tp_world,
                Some(planned_stage_slabs),
                auto_stage_tpl,
            ) {
                Ok(mut eng) => {
                    eng.set_host_layer_tiles(Arc::clone(&shared_layer_tiles));
                    stage_dma = Some(eng);
                }
                Err(e) => {
                    eprintln!("[xflare-stage-dma] WARNING: eager init failed ({e})");
                    stage_dma_failed = true;
                }
            }
            let tp_topo = self.exec.topo.clone();
            let per_rank_repack = if tp_world >= 4 && planned_stage_slabs >= 64 {
                16
            } else if tp_world >= 4 {
                24
            } else {
                32
            };
            let pick_spare_cpus = |numa_opt: Option<usize>, rank_idx: usize| -> (Option<usize>, Vec<usize>) {
                let n = numa_opt.map(|pn| tp_topo.index_for_phys_node(pn)).unwrap_or(0);
                let cpus = &tp_topo.node_cpus[n];
                let used_end = self.exec.lanes_per_node;
                let spare: Vec<usize> = if cpus.len() > used_end + 8 {
                    cpus[used_end..].to_vec()
                } else {
                    // Collect idle SMT cores (`cpus[used_end..]`) across ALL NUMA nodes so Stage-Ring
                    // repacking never contends with active `lanes_per_node` MoE / CpuShare workers!
                    let mut all_spare = Vec::new();
                    for n_cpus in &tp_topo.node_cpus {
                        if n_cpus.len() > used_end {
                            all_spare.extend_from_slice(&n_cpus[used_end..]);
                        }
                    }
                    if all_spare.len() >= 4 {
                        all_spare
                    } else {
                        cpus.iter().copied().skip(1).rev().collect()
                    }
                };
                if spare.is_empty() {
                    return (None, cpus.clone());
                }
                let ded = spare[(spare.len() - 1).saturating_sub(rank_idx % spare.len())];
                let mut pool = Vec::with_capacity(per_rank_repack.min(spare.len()));
                let start = (rank_idx.saturating_mul(per_rank_repack)) % spare.len();
                for k in 0..spare.len() {
                    let c = spare[(start + k) % spare.len()];
                    if c != ded && pool.len() < per_rank_repack {
                        pool.push(c);
                    }
                }
                if pool.is_empty() {
                    pool.push(ded);
                }
                (Some(ded), pool)
            };
            let (r0_ded, r0_pool) = pick_spare_cpus(cfg.rank0_numa_node, 0);
            if stage_dma.is_some() {
                // Spawn dedicated `xflare-stage-ring-r0` thread backed by an independent read-only
                // `TpRepackPool` (`tp_rank = 0, tp_world = tp_world`) owning the single `StageDmaEngine`
                // (with `cuCtxSetCurrent` bound on the worker thread and isolated `r0_ring_epoch`)
                // so autonomous ring streaming (`stream_seq_done`) and `STAGE_DMA_TILE` share one
                // unified pinned slab cache and run 100% concurrently with `CpuShare` & `BatchPrefillDma`
                // on TP1, TP2, and TP4 (including NVMe cold-tail tiering via `r0_pinned_slots` +
                // `r0_ring_done_seq` handshaking and spare-SMT repack pinning)!
                let r0_has_cold_tier = self.cold_tier.is_some();
                if let Some(ref mut eng) = stage_dma {
                    eng.disable_layer_ahead_repack = r0_has_cold_tier;
                }
                let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Option<swap::StageDmaEngine>>(1);
                let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<Option<R0StageDmaJob>>(2);
                let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel::<bool>(2);
                let (ret_tx, ret_rx) = std::sync::mpsc::sync_channel::<Option<swap::StageDmaEngine>>(1);
                let r0_exec = Arc::clone(&self.exec);
                let r0_epoch_w = Arc::clone(&r0_ring_epoch);
                let r0_done_w = Arc::clone(&r0_ring_done_seq);
                let r0_bp_w = Arc::clone(&r0_bp_tokens);
                let r0_mb_addr = mb as *const mailbox::XFlareMailbox as usize;
                let r0_topo = tp_topo.clone();
                let r0_num_shards = self.exec.shards.len();
                let r0_phys_lanes = self.exec.phys_cores_per_node.max(1);
                let r0_pin_phys = !cfg.cpushare_prefill;
                let r0_pool_w = r0_pool.clone();
                if let Ok(hdl) = std::thread::Builder::new()
                    .name("xflare-stage-ring-r0".into())
                    .spawn(move || {
                        if let Some(c) = r0_ded {
                            pin_current_thread(c);
                        }
                        let _ = r0_pin_phys;
                        let mut pool = if tp_world > 1 {
                            TpRepackPool::new(&r0_pool_w)
                        } else {
                            TpRepackPool::new_numa_local_reversed(
                                &r0_topo,
                                r0_num_shards,
                                r0_phys_lanes,
                            )
                        };
                        let mut owned_eng: Option<swap::StageDmaEngine> = init_rx.recv().ok().flatten();
                        if let Some(ref eng) = owned_eng {
                            if !eng.bind_context_to_current_thread() {
                                eprintln!("[xflare-stage-ring-r0] WARNING: cuCtxSetCurrent failed on worker thread");
                            }
                        }
                        let rmb = unsafe { &*(r0_mb_addr as *const mailbox::XFlareMailbox) };
                        while let Ok(Some(job)) = job_rx.recv() {
                            match job {
                                R0StageDmaJob::PrefetchRing {
                                    layer_id,
                                    n_pref,
                                    pref_tiles,
                                    stream_seq,
                                    sync_ack,
                                } => {
                                    if let Some(ref mut eng) = owned_eng {
                                        let mut stream_done_published = false;
                                        let mut acked = false;
                                        let ok = eng.execute_prefetch_ring_v9(
                                            layer_id,
                                            num_layers,
                                            |nl| {
                                                let sh0 = &r0_exec.shards[0];
                                                let idx = (nl * num_experts).min(sh0.expert_fmt.len().saturating_sub(1));
                                                sh0.expert_format(idx)
                                            },
                                            &pref_tiles[..n_pref],
                                            &rmb.stage_ring_v9,
                                            &rmb.layer_tiles,
                                            num_experts,
                                            &r0_epoch_w,
                                            &rmb.abort.abort_flag,
                                            stream_seq,
                                            |ids, s0, s1, slab_ptr| {
                                                let rg1 = if rmb.stage_ring_v9.g1_cols == 1 { 1 } else { 2 };
                                                let active_bp_toks = r0_bp_w.load(Ordering::Acquire);
                                                let max_l = if active_bp_toks > 0 {
                                                    compute_bp_repack_core_split(
                                                        r0_phys_lanes,
                                                        active_bp_toks,
                                                        r0_has_cold_tier,
                                                        bp4k_repack_cores,
                                                    )
                                                    .1
                                                } else {
                                                    r0_phys_lanes
                                                };
                                                pool.repack_tile_range_capped(&r0_exec.shards, r0_exec.geom, 0, tp_world, ids, s0, s1, slab_ptr, rg1, max_l);
                                            },
                                            || {
                                                if !stream_done_published {
                                                    stream_done_published = true;
                                                    rmb.stage_ring_v9.store_stream_done(stream_seq);
                                                }
                                                if sync_ack && !acked {
                                                    acked = true;
                                                    let _ = ack_tx.send(true);
                                                }
                                            },
                                        );
                                        if !stream_done_published {
                                            rmb.stage_ring_v9.store_stream_done(stream_seq);
                                        }
                                        if sync_ack && !acked {
                                            let _ = ack_tx.send(ok);
                                        }
                                    } else {
                                        rmb.stage_ring_v9.store_stream_done(stream_seq);
                                        if sync_ack {
                                            let _ = ack_tx.send(false);
                                        }
                                    }
                                    r0_done_w.fetch_add(1, Ordering::Release);
                                }
                                R0StageDmaJob::DmaTile {
                                    layer_id,
                                    cur_ids,
                                    next_ids,
                                    has_next,
                                    next_layer_hint,
                                    planes,
                                    epoch_seq,
                                } => {
                                    if let Some(ref mut eng) = owned_eng {
                                        let next_opt = if has_next { Some(&next_ids) } else { None };
                                        let mut acked = false;
                                        let ok = eng.execute_tile_planes_with_layer_fmt(
                                            layer_id,
                                            &cur_ids,
                                            next_opt,
                                            next_layer_hint,
                                            &rmb.layer_tiles,
                                            num_experts,
                                            &r0_epoch_w,
                                            epoch_seq,
                                            &planes,
                                            |nl| {
                                                let sh0 = &r0_exec.shards[0];
                                                let idx = (nl * num_experts).min(sh0.expert_fmt.len().saturating_sub(1));
                                                sh0.expert_format(idx)
                                            },
                                            |ids, s0, s1, slab_ptr| {
                                                pool.repack_tile_range_ex(&r0_exec.shards, r0_exec.geom, 0, tp_world, ids, s0, s1, slab_ptr, planes.eff_g1_cols());
                                            },
                                            || false,
                                            || {
                                                if !acked {
                                                    acked = true;
                                                    let _ = ack_tx.send(true);
                                                }
                                            },
                                        );
                                        if !acked {
                                            let _ = ack_tx.send(ok);
                                        }
                                    } else {
                                        let _ = ack_tx.send(false);
                                    }
                                    r0_done_w.fetch_add(1, Ordering::Release);
                                }
                            }
                        }
                        let _ = ret_tx.send(owned_eng);
                    })
                {
                    let _ = init_tx.send(stage_dma.take());
                    r0_ring_tx = Some(job_tx);
                    r0_ring_ack_rx = Some(ack_rx);
                    r0_ring_return_rx = Some(ret_rx);
                    r0_ring_handle = Some(hdl);
                }
            }
            if tp_world > 1 && r0_ring_tx.is_none() {
                r0_repack_pool = Some(TpRepackPool::new(&r0_pool));
            }
            let sam_pin = r0_pool.last().copied().or(r0_ded);
            sam_handle = sam::spawn_sam_worker(
                mb as *const mailbox::XFlareMailbox as usize,
                Arc::clone(&peer_stop),
                sam_pin,
                cfg.rest_repo_path.clone(),
            );
            r0_stage_cpus = r0_pool;
            if tp_world > 1 {
                for peer in &cfg.tp_peers {
                    let p_rank = peer.rank_id;
                    let p_mb_addr = peer.mailbox_addr;
                    let p_ctx = peer.cuda_context;
                    let p_numa = peer.numa_node;
                    let (p_ded_cpu, p_stage_cpus) = pick_spare_cpus(p_numa, p_rank);
                    let p_exec = Arc::clone(&self.exec);
                    let p_stop = Arc::clone(&peer_stop);
                    let p_ready = Arc::new(AtomicBool::new(false));
                    let p_ready_w = Arc::clone(&p_ready);
                    let p_host_tiles = Arc::clone(&shared_layer_tiles);
                    let hdl = std::thread::Builder::new()
                        .name(format!("xflare-tp-stage-r{p_rank}"))
                        .spawn(move || {
                            if let Some(c) = p_ded_cpu {
                                pin_current_thread(c);
                            } else {
                                set_thread_affinity_cpus(&p_stage_cpus);
                            }
                            let mut eng_opt = match swap::StageDmaEngine::init_with_max_slab_on_numa_tp_slabs_tpl(
                                slice_geom,
                                max_tile_slab_bytes,
                                p_ctx,
                                0,
                                p_numa,
                                tp_world,
                                Some(planned_stage_slabs),
                                auto_stage_tpl,
                            ) {
                                Ok(mut e) => {
                                    e.set_host_layer_tiles(Arc::clone(&p_host_tiles));
                                    Some(e)
                                }
                                Err(err) => {
                                    eprintln!("[xflare-stage-dma-r{p_rank}] WARNING: eager init failed ({err})");
                                    None
                                }
                            };
                            let mut p_repack_pool = TpRepackPool::new(&p_stage_cpus);
                            p_ready_w.store(true, Ordering::Release);
                            let pmb = unsafe { &*(p_mb_addr as *const mailbox::XFlareMailbox) };
                            let mut p_last_seq = pmb.door.doorbell_seq.load(Ordering::Acquire);
                            let mut p_first_layer = usize::MAX;
                            let mut p_idle_spins: u32 = 0;
                            while !p_stop.load(Ordering::Relaxed) {
                                let seq = pmb.door.doorbell_seq.load(Ordering::Acquire);
                                if seq == p_last_seq {
                                    p_idle_spins = p_idle_spins.saturating_add(1);
                                    if p_idle_spins > 2_000_000 {
                                        std::thread::sleep(Duration::from_micros(200));
                                    } else {
                                        std::hint::spin_loop();
                                    }
                                    continue;
                                }
                                p_idle_spins = 0;
                                p_last_seq = seq;
                                if pmb.abort.abort_flag.load(Ordering::Acquire) != 0 {
                                    pmb.abort.abort_flag.store(0, Ordering::Release);
                                }
                                let cmd = pmb.door.cmd;
                                let l_id = (pmb.door.layer_id as usize).min(num_layers.saturating_sub(1));
                                let n_t = pmb.door.num_tokens as usize;
                                let n_r = pmb.door.num_routes as usize;
                                let d_flags = pmb.door.flags;
                                if cmd == mailbox::MAILBOX_CMD_STAGE_PREFETCH_RING {
                                    if l_id < p_first_layer {
                                        p_first_layer = l_id;
                                    }
                                    if let Some(ref mut eng) = eng_opt {
                                        let n_pref = n_t.clamp(1, mailbox::MAX_STAGE_RING_BUFS);
                                        let tot_tiles = pmb.stage_ring_v9.total_tiles as usize;
                                        let is_autonomous_stream = tot_tiles > 0;
                                        let n_pack = if is_autonomous_stream
                                            && tot_tiles > n_pref
                                            && tot_tiles <= mailbox::MAX_STAGE_RING_BUFS
                                        {
                                            tot_tiles
                                        } else {
                                            n_pref
                                        };
                                        let layer_off = (l_id * num_experts) as u16;
                                        let mut pref_tiles = [[u16::MAX; stage::STAGE_TILE_EXPERTS]; mailbox::MAX_STAGE_RING_BUFS];
                                        for i in 0..n_r.min(mailbox::MAX_MAILBOX_ROUTES_V9) {
                                            let r = pmb.routes_ext[i];
                                            let b = (r.flags as usize).min(n_pack - 1);
                                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                                            pref_tiles[b][pos] = layer_off + r.expert_id;
                                        }
                                        let mut signaled = false;
                                        let mut stream_done_published = false;
                                        if is_autonomous_stream {
                                            // Latch doorbell immediately (matching `xflare-stage-ring-r0`) so GPU
                                            // `hybrid_stage_wait` overlaps Stage-DMA with Step-B / `self.hot` and
                                            // never deadlocks when `tot_tiles > n_pref`!
                                            signaled = true;
                                            pmb.done.status.store(0, Ordering::Relaxed);
                                            pmb.done.done_seq.store(seq, Ordering::Release);
                                        }
                                        let ok = eng.execute_prefetch_ring_v9(
                                            l_id,
                                            num_layers,
                                            |nl| {
                                                let sh0 = &p_exec.shards[0];
                                                let idx = (nl * num_experts).min(sh0.expert_fmt.len().saturating_sub(1));
                                                sh0.expert_format(idx)
                                            },
                                            &pref_tiles[..n_pack],
                                            &pmb.stage_ring_v9,
                                            &pmb.layer_tiles,
                                            num_experts,
                                            &pmb.door.doorbell_seq,
                                            &pmb.abort.abort_flag,
                                            p_last_seq,
                                            |ids, s0, s1, slab_ptr| {
                                                let rg1 = if pmb.stage_ring_v9.g1_cols == 1 { 1 } else { 2 };
                                                p_repack_pool.repack_tile_range_ex(&p_exec.shards, p_exec.geom, p_rank, tp_world, ids, s0, s1, slab_ptr, rg1);
                                            },
                                            || {
                                                if !stream_done_published {
                                                    stream_done_published = true;
                                                    pmb.stage_ring_v9.store_stream_done(seq);
                                                }
                                                if !signaled {
                                                    signaled = true;
                                                    pmb.done.status.store(0, Ordering::Relaxed);
                                                    pmb.done.done_seq.store(seq, Ordering::Release);
                                                }
                                            },
                                        );
                                        if !stream_done_published {
                                            pmb.stage_ring_v9.store_stream_done(seq);
                                        }
                                        if !signaled {
                                            pmb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                                            pmb.done.done_seq.store(seq, Ordering::Release);
                                        }
                                    } else {
                                        pmb.stage_ring_v9.store_stream_done(seq);
                                        pmb.done.status.store(2, Ordering::Relaxed);
                                        pmb.done.done_seq.store(seq, Ordering::Release);
                                    }
                                } else if cmd == mailbox::MAILBOX_CMD_STAGE_DMA_TILE {
                                    if l_id < p_first_layer {
                                        p_first_layer = l_id;
                                    }
                                    let use_ring = (d_flags & mailbox::MAILBOX_FLAG_STAGE_RING_V9) != 0;
                                    let use_v9 = (d_flags & mailbox::MAILBOX_FLAG_STAGE_V9) != 0;
                                    let buf_id = if use_ring { (d_flags as usize) & 7 } else { (d_flags as usize) & 1 };
                                    if let Some(ref mut eng) = eng_opt {
                                        let layer_off = (l_id * num_experts) as u16;
                                        let mut cur_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                                        let mut next_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                                        let mut has_next = false;
                                        let mut next_layer_hint: Option<usize> = None;
                                        for i in 0..n_r.min(stage::STAGE_TILE_EXPERTS * 2) {
                                            let r = pmb.routes[i];
                                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                                            if r.flags == 0 {
                                                cur_ids[pos] = layer_off + r.expert_id;
                                            } else {
                                                let nl_off = match r.flags {
                                                    f if (f & 0x80) != 0 => {
                                                        let nl = ((f & 0x7F) as usize).min(num_layers - 1);
                                                        next_layer_hint = Some(nl);
                                                        (nl * num_experts) as u16
                                                    }
                                                    3 => {
                                                        let nl = (l_id + 1).min(num_layers - 1);
                                                        next_layer_hint = Some(nl);
                                                        (nl * num_experts) as u16
                                                    }
                                                    5 => {
                                                        let fl = if p_first_layer < num_layers { p_first_layer } else { 0 };
                                                        next_layer_hint = Some(fl);
                                                        (fl * num_experts) as u16
                                                    }
                                                    _ => layer_off,
                                                };
                                                next_ids[pos] = nl_off + r.expert_id;
                                                has_next = true;
                                            }
                                        }
                                        let planes = if use_ring {
                                            swap::StagePlanes::from_ring_v9(&pmb.stage_ring_v9, buf_id)
                                        } else if use_v9 {
                                            swap::StagePlanes::from_v9(&pmb.stage_bufs_v9, buf_id)
                                        } else {
                                            swap::StagePlanes::from_v8(&pmb.stage_bufs, buf_id)
                                        };
                                        let next_opt = if has_next { Some(&next_ids) } else { None };
                                        let mut signaled = false;
                                        let ok = eng.execute_tile_planes_with_layer_fmt(
                                            l_id,
                                            &cur_ids,
                                            next_opt,
                                            next_layer_hint,
                                            &pmb.layer_tiles,
                                            num_experts,
                                            &pmb.door.doorbell_seq,
                                            p_last_seq,
                                            &planes,
                                            |nl| {
                                                let sh0 = &p_exec.shards[0];
                                                let idx = (nl * num_experts).min(sh0.expert_fmt.len().saturating_sub(1));
                                                sh0.expert_format(idx)
                                            },
                                            |ids, s0, s1, slab_ptr| {
                                                p_repack_pool.repack_tile_range_ex(&p_exec.shards, p_exec.geom, p_rank, tp_world, ids, s0, s1, slab_ptr, planes.eff_g1_cols());
                                            },
                                            || false,
                                            || {
                                                if !signaled {
                                                    signaled = true;
                                                    pmb.done.status.store(0, Ordering::Relaxed);
                                                    pmb.done.done_seq.store(seq, Ordering::Release);
                                                }
                                            },
                                        );
                                        if !signaled {
                                            pmb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                                            pmb.done.done_seq.store(seq, Ordering::Release);
                                        }
                                    } else {
                                        pmb.done.status.store(2, Ordering::Relaxed);
                                        pmb.done.done_seq.store(seq, Ordering::Release);
                                    }
                                } else {
                                    pmb.done.status.store(0, Ordering::Relaxed);
                                    pmb.done.done_seq.store(seq, Ordering::Release);
                                }
                            }
                        })
                        .expect("spawn tp peer stage worker");
                    while !p_ready.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    peer_stage_handles.push(hdl);
                }
            }
            if std::env::var("XFLARE_EAGER_CPUSHARE").ok().is_some_and(|v| v != "0") {
                match swap::CpuShareEngine::init_with_max_tokens(self.exec.geom, 65536, cfg.cuda_context, 0) {
                    Ok(eng) => cpushare = Some(eng),
                    Err(e) => {
                        eprintln!("[xflare-cpushare] WARNING: eager init failed ({e})");
                        cpushare_failed = true;
                    }
                }
            }
            if std::env::var("XFLARE_BATCH_PREFILL_DMA")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
            {
                match swap::BatchPrefillDma::init(
                    self.exec.geom,
                    mailbox::MAX_BATCH_PREFILL_TOKENS,
                    cfg.cuda_context,
                    0,
                ) {
                    Ok(eng) => batch_prefill_dma = Some(eng),
                    Err(e) => {
                        eprintln!("[xflare-batch-prefill] WARNING: eager init failed ({e})");
                        batch_prefill_failed = true;
                    }
                }
            }
        }
        let _miss_gpu_pinner = if cfg.cuda_context != 0 {
            if let Some((pinner, layer_meta)) = MissGpuPinner::try_init(
                &self.exec.shards,
                self.exec.geom,
                num_layers,
                cfg.cuda_context,
                mb,
            ) {
                let desc_ptr = &mb.miss_gpu as *const mailbox::MissGpuDesc;
                self.miss_gpu_desc = desc_ptr;
                self.miss_gpu_layer_meta = layer_meta.clone();
                if let Some(ref mut ct) = self.cold_tier {
                    ct.set_miss_gpu_sync(desc_ptr, layer_meta);
                }
                Some(pinner)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(ref flag) = cfg.cuda_ready {
            flag.store(true, Ordering::Release);
        }
        // Pre-allocate scratch arrays ONCE outside hot loop (avoids stack memset on every decode layer!)
        let mut miss_local_eids = vec![0u16; mailbox::MAX_MAILBOX_ROUTES_V9];
        let mut routes_local = vec![CpuRoute::default(); mailbox::MAX_MAILBOX_ROUTES_V9];
        let mut hot_hits_snap = [0u32; mailbox::MAX_HOT_SLOTS_EXT];
        let mut hot_hits_len: usize = mailbox::MAX_HOT_SLOTS_TRACKED;
        let dispatch_idle_win = idle_park_window();
        let mut idle_since: Option<Instant> = None;
        let mut idle_spins: u32 = 0;
        let mut first_routed_layer: usize = usize::MAX;
        let mut step_max_layer: usize = 0;
        let mut last_routed_layer: Option<usize> = None;
        let mut last_pregate_seq: u32 = mb.abort._pad[7].load(Ordering::Acquire);
        let mut pregate_calls: u64 = 0;
        let mut pregate_skipped: u64 = 0;
        let mut layers_since_pregate: usize = 100;
        let max_decode_step_tokens: usize = std::env::var("XFLARE_MAX_DECODE_STEP_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(32);
        let pregate_max_tokens: usize = std::env::var("XFLARE_PREGATE_MAX_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(max_decode_step_tokens);
        // T4-1 (Guardrail 4-1A): Pure-RAM L3 prestash filtering is always active; speculative
        // single-expert pregate NVMe cold-tail lookahead defaults to OFF after T4-1 3-state
        // ablation proved Mode B (RAM-only filter) beats Mode A by +7.1% c=4 / +1.4% c=1 / -16.5% NVMe reads
        // (set XFLARE_PREGATE_COLD_LOOKAHEAD=1 to opt in).
        let pregate_cold_lookahead: bool = std::env::var("XFLARE_PREGATE_COLD_LOOKAHEAD")
            .ok()
            .map(|s| {
                let v = s.trim();
                v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
            })
            .unwrap_or(false);
        let mut last_cmd_was_decode: bool = false;
        let mut last_decode_active_toks: usize = 0;

        while !stop.load(Ordering::Relaxed) {
            let seq = mb.door.doorbell_seq.load(Ordering::Acquire);
            if seq == last_seq {
                // P2-1 / T1-3 / T4-1: Side-stream Pre-Gate exact current-layer L3 warm + single-expert
                // NVMe cold-tail lookahead during Attention!
                let pg_seq = mb.abort._pad[7].load(Ordering::Acquire);
                if pg_seq != last_pregate_seq && cfg.prestash_k > 0 {
                    last_pregate_seq = pg_seq;
                    if !last_cmd_was_decode || last_decode_active_toks > pregate_max_tokens {
                        pregate_skipped += 1;
                    } else {
                        let pg_layer = mb.abort._pad[4].load(Ordering::Relaxed) as usize;
                        let adaptive_k = if last_decode_active_toks <= 10 {
                            cfg.prestash_k
                        } else if last_decode_active_toks <= 20 {
                            cfg.prestash_k.min(4)
                        } else {
                            cfg.prestash_k.min(3)
                        };
                        let raw_pg_cnt = (mb.abort._pad[5].load(Ordering::Relaxed) as usize).min(8);
                        if pg_layer < num_layers
                            && raw_pg_cnt > 0
                            && mb.door.doorbell_seq.load(Ordering::Acquire) == last_seq
                        {
                            let mut raw_in = [u16::MAX; 8];
                            for j in 0..raw_pg_cnt {
                                let word = mb.abort._pad[j >> 1].load(Ordering::Relaxed);
                                raw_in[j] = if (j & 1) == 0 {
                                    (word & 0xFFFF) as u16
                                } else {
                                    (word >> 16) as u16
                                };
                            }
                            let mut swap_pin_pg = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
                            let can_cold_la = pregate_cold_lookahead
                                && self.cold_tier.is_some()
                                && mb.stage_ring_v9.is_stream_idle()
                                && !self.cold_tier.as_ref().is_some_and(|ct| ct.has_inflight());
                            if can_cold_la && swapper.is_enabled() {
                                swapper.fill_inflight_eid_mask(pg_layer, &mut swap_pin_pg);
                            }
                            let (cold_cand, ram_eids, valid_ram_cnt) = plan_pregate_targets(
                                &raw_in[..raw_pg_cnt],
                                num_experts,
                                adaptive_k,
                                can_cold_la,
                                |eid| self.is_expert_ram_resident(pg_layer, eid),
                                &mut swap_pin_pg,
                            );
                            let mut submitted_cold_pg = false;
                            if let Some(miss_e) = cold_cand {
                                if mb.door.doorbell_seq.load(Ordering::Acquire) == last_seq {
                                    self.submit_cold_lookahead(pg_layer, &[miss_e], &swap_pin_pg);
                                    submitted_cold_pg = self
                                        .cold_tier
                                        .as_ref()
                                        .is_some_and(|ct| ct.has_inflight());
                                }
                            }
                            // Guardrail 4-1B: Close pregate state cleanly whenever RAM prestash OR
                            // cold-tail lookahead ran so step-end EMA lookahead never double-fires!
                            if valid_ram_cnt > 0 || submitted_cold_pg {
                                pregate_calls += 1;
                                layers_since_pregate = 0;
                                if valid_ram_cnt > 0 {
                                    let layer_off = (pg_layer * num_experts) as u16;
                                    let mut global_ids = [0u16; 8];
                                    for j in 0..valid_ram_cnt {
                                        last_prestashed[j] = ram_eids[j];
                                        global_ids[j] = layer_off + ram_eids[j];
                                    }
                                    last_prestashed_layer = pg_layer;
                                    prestash_calls += 1;
                                    let (aborted, completed_cnt) = self.prestash_l3_interruptible(
                                        &global_ids[..valid_ram_cnt],
                                        &mb.door.doorbell_seq,
                                        last_seq,
                                    );
                                    if aborted {
                                        prestash_aborts += 1;
                                    }
                                    last_prestashed_cnt = completed_cnt;
                                    if completed_cnt == 0 {
                                        last_prestashed_layer = usize::MAX;
                                    }
                                } else {
                                    last_prestashed_cnt = 0;
                                    last_prestashed_layer = usize::MAX;
                                }
                                idle_since = None;
                                idle_spins = 0;
                                continue;
                            }
                        }
                    }
                }
                // Cooperative Prefill CPU-Share: run ONLY in ZERO-DMA idle gaps between Stage-DMA doorbells
                // (e.g. the 28 ms post-Tile-0-DMA Hot-MoE window -> 0 PCIe H2D interference, 57.5 GB/s preserved!).
                if let Some(ref mut cs) = cpushare {
                    if cs.is_active() {
                        let eng_ptr: *mut HostExpertEngine = self;
                        if cs.poll_and_step(
                            false,
                            |m, xb, rts, of32| unsafe { (*eng_ptr).forward_bf16(m, xb, rts, of32) },
                            |m, xf, xs, rts, of32| unsafe { (*eng_ptr).forward_mxfp8(m, xf, xs, rts, of32) },
                        ) {
                            idle_since = None;
                            idle_spins = 0;
                            continue;
                        }
                    }
                }
                std::hint::spin_loop();
                idle_spins = idle_spins.wrapping_add(1);
                if (idle_spins & 4095) == 0 {
                    if let Some(win) = dispatch_idle_win {
                        let t0 = *idle_since.get_or_insert_with(Instant::now);
                        if t0.elapsed() >= win {
                            std::thread::sleep(IDLE_DISPATCH_SLEEP);
                        }
                    }
                }
                continue;
            }
            last_seq = seq;
            idle_since = None;
            idle_spins = 0;

            if mb.abort.abort_flag.load(Ordering::Acquire) != 0 {
                mb.abort.abort_flag.store(0, Ordering::Release);
                gpu_timeouts += 1;
                if gpu_timeouts <= 10 || gpu_timeouts % 100 == 0 {
                    eprintln!(
                        "[xflare-cpu] WARNING: GPU mailbox timeout detected (count={}, seq={}, cmd={}, layer={})",
                        gpu_timeouts, seq, mb.door.cmd, mb.door.layer_id
                    );
                }
            }

            let cmd = mb.door.cmd;
            let door_flags = mb.door.flags;
            let use_routes_ext = (door_flags & mailbox::MAILBOX_FLAG_ROUTES_EXT) != 0;
            let max_routes_cap = if use_routes_ext {
                mailbox::MAX_MAILBOX_ROUTES_V9
            } else {
                mailbox::MAX_MAILBOX_ROUTES
            };
            let layer_id = (mb.door.layer_id as usize).min(num_layers - 1);
            let num_tokens = (mb.door.num_tokens as usize).min(mailbox::MAX_MAILBOX_TOKENS);
            let num_routes = (mb.door.num_routes as usize).min(max_routes_cap);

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
                    last_cmd_was_decode = false;
                    let slab_id = (mb.door.flags as usize) & 1;
                    if layer_id < first_routed_layer { first_routed_layer = layer_id; }
                    if layer_id == first_routed_layer && slab_id == 0 {
                        // Ensure any in-flight inter-step tile-map DMA has 100% landed before 16K prefill reads tiles
                        swapper.try_flush_pending(true, None);
                        self.complete_cold_lookahead_if_any();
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
                mailbox::MAILBOX_CMD_ELASTIC_INVALIDATE => {
                    r0_ring_epoch.store(seq, Ordering::Release);
                    let used_end_ptr = mb.door.active_tok_mask[0];
                    swapper.invalidate_elastic_slots_below(&mb.elastic_ctrl, used_end_ptr);
                    self.complete_cold_lookahead_if_any();
                    mb.done.status.store(0, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_STAGE_PREFETCH_RING => {
                    last_cmd_was_decode = false;
                    if layer_id < first_routed_layer { first_routed_layer = layer_id; }
                    if layer_id == first_routed_layer {
                        if mb.elastic_ctrl.active_elastic_count.load(Ordering::Acquire) != 0 {
                            let ring_base = mb.stage_ring_v9.w1_ptr[0];
                            let ring_span = if ring_base != 0 {
                                let nv_ring = 5usize * stage::StageSlabLayout::for_format(
                                    self.exec.geom,
                                    ExpertFormat::Nvfp4Block16,
                                    stage::STAGE_TILE_EXPERTS,
                                ).slab_bytes;
                                let mx_ring = 3usize * max_tile_slab_bytes;
                                ring_base.saturating_add(nv_ring.max(mx_ring) as u64)
                            } else {
                                0
                            };
                            swapper.invalidate_elastic_slots_below(&mb.elastic_ctrl, ring_span);
                        } else {
                            swapper.try_flush_pending(true, None);
                        }
                        self.complete_cold_lookahead_if_any();
                    }
                    if stage_dma.is_none() && r0_ring_tx.is_none() && !stage_dma_failed {
                        let hint_ptr = mb.stage_ring_v9.w1_ptr[0];
                        match swap::StageDmaEngine::init_with_max_slab_on_numa_tp_slabs_tpl(
                            slice_geom,
                            max_tile_slab_bytes,
                            cfg.cuda_context,
                            hint_ptr,
                            cfg.rank0_numa_node,
                            tp_world,
                            Some(planned_stage_slabs),
                            auto_stage_tpl,
                        ) {
                            Ok(mut eng) => {
                                eng.set_host_layer_tiles(Arc::clone(&shared_layer_tiles));
                                stage_dma = Some(eng);
                            }
                            Err(e) => {
                                eprintln!("[xflare-stage-dma] FATAL: {e}");
                                stage_dma_failed = true;
                            }
                        }
                    }
                    if r0_ring_tx.is_some() && !stage_dma_failed {
                        r0_ring_epoch.store(seq, Ordering::Release);
                        let n_pref = num_tokens.clamp(1, mailbox::MAX_STAGE_RING_BUFS);
                        let tot_tiles = mb.stage_ring_v9.total_tiles as usize;
                        let is_autonomous_stream = tot_tiles > 0;
                        let n_pack = if is_autonomous_stream
                            && tot_tiles > n_pref
                            && tot_tiles <= mailbox::MAX_STAGE_RING_BUFS
                        {
                            tot_tiles
                        } else {
                            n_pref
                        };
                        let layer_off = (layer_id * num_experts) as u16;
                        let mut pref_tiles = [[u16::MAX; stage::STAGE_TILE_EXPERTS]; mailbox::MAX_STAGE_RING_BUFS];
                        for i in 0..num_routes.min(mailbox::MAX_MAILBOX_ROUTES_V9) {
                            let r = mb.routes_ext[i];
                            let b = (r.flags as usize).min(n_pack - 1);
                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                            pref_tiles[b][pos] = layer_off + r.expert_id;
                        }
                        if self.cold_tier.is_some() {
                            while r0_ring_done_seq.load(Ordering::Acquire) < r0_ring_sent_seq {
                                std::hint::spin_loop();
                            }
                            if !r0_pinned_slots.is_empty() {
                                if let Some(ct) = self.cold_tier.as_mut() {
                                    ct.unpin_ram_slots(&r0_pinned_slots);
                                }
                                r0_pinned_slots.clear();
                            }
                            let mut r0_eids = Vec::with_capacity(n_pack * stage::STAGE_TILE_EXPERTS);
                            for b in 0..n_pack {
                                for &gid in &pref_tiles[b] {
                                    if gid != u16::MAX && !r0_eids.contains(&gid) {
                                        r0_eids.push(gid);
                                    }
                                }
                            }
                            if !r0_eids.is_empty() {
                                self.ensure_global_experts_resident(&r0_eids);
                                if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_ref()) {
                                    for &gid in &r0_eids {
                                        let lid = (gid as usize) / num_experts;
                                        let le = (gid as usize) % num_experts;
                                        if lid < plan.ram_slot_of_eid.len() && le < plan.ram_slot_of_eid[lid].len() {
                                            let slot = plan.ram_slot_of_eid[lid][le];
                                            if slot != u16::MAX {
                                                r0_pinned_slots.push((lid, slot));
                                            }
                                        }
                                    }
                                    ct.pin_ram_slots(&r0_pinned_slots);
                                }
                            }
                        }
                        let job = R0StageDmaJob::PrefetchRing {
                            layer_id,
                            n_pref: n_pack,
                            pref_tiles,
                            stream_seq: seq,
                            sync_ack: !is_autonomous_stream,
                        };
                        if r0_ring_tx.as_ref().unwrap().send(Some(job)).is_ok() {
                            r0_ring_sent_seq += 1;
                            let ok = if is_autonomous_stream {
                                true
                            } else {
                                r0_ring_ack_rx
                                    .as_ref()
                                    .and_then(|rx| rx.recv().ok())
                                    .unwrap_or(false)
                            };
                            mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                            mb.done.done_seq.store(seq, Ordering::Release);
                        } else {
                            mb.stage_ring_v9.store_stream_done(seq);
                            mb.done.status.store(2, Ordering::Relaxed);
                            mb.done.done_seq.store(seq, Ordering::Release);
                        }
                    } else if let Some(ref mut eng) = stage_dma {
                        let n_pref = num_tokens.clamp(1, mailbox::MAX_STAGE_RING_BUFS);
                        let tot_tiles = mb.stage_ring_v9.total_tiles as usize;
                        let n_pack = if tot_tiles > n_pref && tot_tiles <= mailbox::MAX_STAGE_RING_BUFS {
                            tot_tiles
                        } else {
                            n_pref
                        };
                        let layer_off = (layer_id * num_experts) as u16;
                        let mut pref_tiles = [[u16::MAX; stage::STAGE_TILE_EXPERTS]; mailbox::MAX_STAGE_RING_BUFS];
                        for i in 0..num_routes.min(mailbox::MAX_MAILBOX_ROUTES_V9) {
                            let r = mb.routes_ext[i];
                            let b = (r.flags as usize).min(n_pack - 1);
                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                            pref_tiles[b][pos] = layer_off + r.expert_id;
                        }
                        let eng_ptr: *mut HostExpertEngine = self;
                        let mut signaled = false;
                        let ok = eng.execute_prefetch_ring_v9(
                            layer_id,
                            num_layers,
                            |nl| unsafe {
                                let sh0 = &(&(*eng_ptr).exec).shards[0];
                                let idx = (nl * num_experts).min(sh0.expert_fmt.len().saturating_sub(1));
                                sh0.expert_format(idx)
                            },
                            &pref_tiles[..n_pack],
                            &mb.stage_ring_v9,
                            &mb.layer_tiles,
                            num_experts,
                            &mb.door.doorbell_seq,
                            &mb.abort.abort_flag,
                            last_seq,
                            |ids, s0, s1, slab_ptr| unsafe {
                                if tp_world > 1 {
                                    if let Some(ref mut pool) = r0_repack_pool {
                                        pool.repack_tile_range(
                                            &(&(*eng_ptr).exec).shards,
                                            (&(*eng_ptr).exec).geom,
                                            0,
                                            tp_world,
                                            ids,
                                            s0,
                                            s1,
                                            slab_ptr,
                                        );
                                    } else {
                                        HostExpertEngine::repack_tp_tile_range(
                                            &(&(*eng_ptr).exec).shards,
                                            (&(*eng_ptr).exec).geom,
                                            0,
                                            tp_world,
                                            ids,
                                            s0,
                                            s1,
                                            slab_ptr,
                                            &r0_stage_cpus,
                                        );
                                    }
                                } else {
                                    let rg1 = if mb.stage_ring_v9.g1_cols == 1 { 1 } else { 2 };
                                    (*eng_ptr).stage_b12x_tile_range_ex(ids, s0, s1, slab_ptr, rg1)
                                }
                            },
                            || {
                                mb.stage_ring_v9.store_stream_done(seq);
                                if !signaled {
                                    signaled = true;
                                    mb.done.status.store(0, Ordering::Relaxed);
                                    mb.done.done_seq.store(seq, Ordering::Release);
                                }
                            },
                        );
                        mb.stage_ring_v9.store_stream_done(seq);
                        if !signaled {
                            mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                            mb.done.done_seq.store(seq, Ordering::Release);
                        }
                    } else {
                        mb.stage_ring_v9.store_stream_done(seq);
                        mb.done.status.store(2, Ordering::Relaxed);
                        mb.done.done_seq.store(seq, Ordering::Release);
                    }
                }
                mailbox::MAILBOX_CMD_STAGE_DMA_TILE => {
                    last_cmd_was_decode = false;
                    let use_stage_ring_v9 = (door_flags & mailbox::MAILBOX_FLAG_STAGE_RING_V9) != 0;
                    let use_stage_v9 = (door_flags & mailbox::MAILBOX_FLAG_STAGE_V9) != 0;
                    let buf_id = if use_stage_ring_v9 {
                        (door_flags as usize) & 7
                    } else {
                        (door_flags as usize) & 1
                    };
                    if layer_id < first_routed_layer { first_routed_layer = layer_id; }
                    if layer_id == first_routed_layer && buf_id == 0 {
                        if mb.elastic_ctrl.active_elastic_count.load(Ordering::Acquire) != 0 {
                            swapper.invalidate_elastic_slots(&mb.elastic_ctrl);
                        } else {
                            swapper.try_flush_pending(true, None);
                        }
                        self.complete_cold_lookahead_if_any();
                    }
                    if stage_dma.is_none() && r0_ring_tx.is_none() && !stage_dma_failed {
                        let hint_ptr = if use_stage_ring_v9 {
                            mb.stage_ring_v9.w1_ptr[buf_id]
                        } else if use_stage_v9 {
                            mb.stage_bufs_v9.w1_ptr[buf_id]
                        } else {
                            mb.stage_bufs.w1_fp4_ptr[0]
                        };
                        match swap::StageDmaEngine::init_with_max_slab_on_numa_tp_slabs_tpl(
                            slice_geom,
                            max_tile_slab_bytes,
                            cfg.cuda_context,
                            hint_ptr,
                            cfg.rank0_numa_node,
                            tp_world,
                            Some(planned_stage_slabs),
                            auto_stage_tpl,
                        ) {
                            Ok(mut eng) => {
                                eng.set_host_layer_tiles(Arc::clone(&shared_layer_tiles));
                                stage_dma = Some(eng);
                            }
                            Err(e) => {
                                eprintln!("[xflare-stage-dma] FATAL: {e}");
                                stage_dma_failed = true;
                            }
                        }
                    }
                    let parse_dma_tile = || {
                        let layer_off = (layer_id * num_experts) as u16;
                        let mut cur_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                        let mut next_ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
                        let mut has_next = false;
                        let mut next_layer_hint: Option<usize> = None;
                        for i in 0..num_routes.min(stage::STAGE_TILE_EXPERTS * 2) {
                            let r = mb.routes[i];
                            let pos = (r.token_id as usize).min(stage::STAGE_TILE_EXPERTS - 1);
                            if r.flags == 0 {
                                cur_ids[pos] = layer_off + r.expert_id;
                            } else {
                                let next_layer_off = match r.flags {
                                    f if (f & 0x80) != 0 => {
                                        let nl = ((f & 0x7F) as usize).min(num_layers - 1);
                                        next_layer_hint = Some(nl);
                                        (nl * num_experts) as u16
                                    }
                                    3 => {
                                        let nl = (layer_id + 1).min(num_layers - 1);
                                        next_layer_hint = Some(nl);
                                        (nl * num_experts) as u16
                                    }
                                    5 => {
                                        let fl = if first_routed_layer < num_layers { first_routed_layer } else { 0 };
                                        next_layer_hint = Some(fl);
                                        (fl * num_experts) as u16
                                    }
                                    _ => layer_off,
                                };
                                next_ids[pos] = next_layer_off + r.expert_id;
                                has_next = true;
                            }
                        }
                        let planes = if use_stage_ring_v9 {
                            swap::StagePlanes::from_ring_v9(&mb.stage_ring_v9, buf_id)
                        } else if use_stage_v9 {
                            swap::StagePlanes::from_v9(&mb.stage_bufs_v9, buf_id)
                        } else {
                            swap::StagePlanes::from_v8(&mb.stage_bufs, buf_id)
                        };
                        (cur_ids, next_ids, has_next, next_layer_hint, planes)
                    };
                    if r0_ring_tx.is_some() && !stage_dma_failed {
                        r0_ring_epoch.store(seq, Ordering::Release);
                        let (cur_ids, next_ids, has_next, next_layer_hint, planes) = parse_dma_tile();
                        if self.cold_tier.is_some() {
                            while r0_ring_done_seq.load(Ordering::Acquire) < r0_ring_sent_seq {
                                std::hint::spin_loop();
                            }
                            if !r0_pinned_slots.is_empty() {
                                if let Some(ct) = self.cold_tier.as_mut() {
                                    ct.unpin_ram_slots(&r0_pinned_slots);
                                }
                                r0_pinned_slots.clear();
                            }
                            let mut r0_eids = Vec::with_capacity(stage::STAGE_TILE_EXPERTS * 2);
                            for &gid in &cur_ids {
                                if gid != u16::MAX && !r0_eids.contains(&gid) {
                                    r0_eids.push(gid);
                                }
                            }
                            if has_next {
                                for &gid in &next_ids {
                                    if gid != u16::MAX && !r0_eids.contains(&gid) {
                                        r0_eids.push(gid);
                                    }
                                }
                            }
                            if !r0_eids.is_empty() {
                                self.ensure_global_experts_resident(&r0_eids);
                                if let (Some(ct), Some(plan)) = (self.cold_tier.as_mut(), self.tier_plan.as_ref()) {
                                    for &gid in &r0_eids {
                                        let lid = (gid as usize) / num_experts;
                                        let le = (gid as usize) % num_experts;
                                        if lid < plan.ram_slot_of_eid.len() && le < plan.ram_slot_of_eid[lid].len() {
                                            let slot = plan.ram_slot_of_eid[lid][le];
                                            if slot != u16::MAX {
                                                r0_pinned_slots.push((lid, slot));
                                            }
                                        }
                                    }
                                    ct.pin_ram_slots(&r0_pinned_slots);
                                }
                            }
                        }
                        let job = R0StageDmaJob::DmaTile {
                            layer_id,
                            cur_ids,
                            next_ids,
                            has_next,
                            next_layer_hint,
                            planes,
                            epoch_seq: seq,
                        };
                        let ok = if r0_ring_tx.as_ref().unwrap().send(Some(job)).is_ok() {
                            r0_ring_sent_seq += 1;
                            r0_ring_ack_rx
                                .as_ref()
                                .and_then(|rx| rx.recv().ok())
                                .unwrap_or(false)
                        } else {
                            false
                        };
                        mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                        mb.done.done_seq.store(seq, Ordering::Release);
                    } else if let Some(ref mut eng) = stage_dma {
                        let (cur_ids, next_ids, has_next, next_layer_hint, planes) = parse_dma_tile();
                        let next_opt = if has_next { Some(&next_ids) } else { None };
                        let eng_ptr: *mut HostExpertEngine = self;
                        let mut signaled = false;
                        let ok = eng.execute_tile_planes_with_layer_fmt(
                            layer_id,
                            &cur_ids,
                            next_opt,
                            next_layer_hint,
                            &mb.layer_tiles,
                            num_experts,
                            &mb.door.doorbell_seq,
                            last_seq,
                            &planes,
                            |nl| unsafe {
                                let sh0 = &(&(*eng_ptr).exec).shards[0];
                                let idx = (nl * num_experts).min(sh0.expert_fmt.len().saturating_sub(1));
                                sh0.expert_format(idx)
                            },
                            |ids, s0, s1, slab_ptr| unsafe {
                                if tp_world > 1 {
                                    if let Some(ref mut pool) = r0_repack_pool {
                                        pool.repack_tile_range(
                                            &(&(*eng_ptr).exec).shards,
                                            (&(*eng_ptr).exec).geom,
                                            0,
                                            tp_world,
                                            ids,
                                            s0,
                                            s1,
                                            slab_ptr,
                                        );
                                    } else {
                                        HostExpertEngine::repack_tp_tile_range(
                                            &(&(*eng_ptr).exec).shards,
                                            (&(*eng_ptr).exec).geom,
                                            0,
                                            tp_world,
                                            ids,
                                            s0,
                                            s1,
                                            slab_ptr,
                                            &r0_stage_cpus,
                                        );
                                    }
                                } else {
                                    (*eng_ptr).stage_b12x_tile_range_ex(ids, s0, s1, slab_ptr, planes.eff_g1_cols())
                                }
                            },
                            || false,
                            || {
                                if !signaled {
                                    signaled = true;
                                    mb.done.status.store(0, Ordering::Relaxed);
                                    mb.done.done_seq.store(seq, Ordering::Release);
                                }
                            },
                        );
                        if !signaled {
                            mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                            mb.done.done_seq.store(seq, Ordering::Release);
                        }
                    } else {
                        mb.done.status.store(2, Ordering::Relaxed);
                        mb.done.done_seq.store(seq, Ordering::Release);
                    }
                }
                mailbox::MAILBOX_CMD_CPUSHARE_START => {
                    last_cmd_was_decode = false;
                    if layer_id < first_routed_layer { first_routed_layer = layer_id; }
                    if layer_id == first_routed_layer {
                        swapper.try_flush_pending(true, None);
                        self.complete_cold_lookahead_if_any();
                    }
                    let req_tok = mb.cpushare.num_tokens as usize;
                    // CRITICAL: Never invoke `cuMemHostRegister` / `cuMemHostUnregister` lazily while a
                    // GPU CUDA Graph kernel is spinning on `done_seq` (deadlocks NVIDIA Driver 595+!).
                    // Cores that use CPU-Share MUST initialize `CpuShareEngine` eagerly at boot via
                    // `XFLARE_EAGER_CPUSHARE=1`.
                    if cpushare.is_none() && !cpushare_failed {
                        eprintln!(
                            "[xflare-cpushare] WARNING: mid-graph lazy init disabled to prevent CUDA driver deadlock (set XFLARE_EAGER_CPUSHARE=1 at boot; req_tok={req_tok})"
                        );
                        cpushare_failed = true;
                    }
                    let ok = if let Some(ref mut cs) = cpushare {
                        if req_tok > cs.max_tokens() {
                            eprintln!(
                                "[xflare-cpushare] WARNING: req_tok={req_tok} exceeds eager max_tokens={} (set XFLARE_CPUSHARE_MAX_TOKENS={req_tok})",
                                cs.max_tokens()
                            );
                            false
                        } else {
                            let desc = mb.cpushare;
                            cs.start_layer(layer_id, &desc, mb)
                        }
                    } else {
                        false
                    };
                    mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_CPUSHARE_COLLECT => {
                    last_cmd_was_decode = false;
                    let batch_idx = mb.door.flags as usize;
                    let ok = if let Some(ref mut cs) = cpushare {
                        let eng_ptr: *mut HostExpertEngine = self;
                        cs.collect_batch(
                            batch_idx,
                            mb,
                            |m, xb, rts, of32| unsafe { (*eng_ptr).forward_bf16(m, xb, rts, of32) },
                            |m, xf, xs, rts, of32| unsafe { (*eng_ptr).forward_mxfp8(m, xf, xs, rts, of32) },
                        )
                    } else {
                        unsafe {
                            let mb_mut = mb as *const mailbox::XFlareMailbox as *mut mailbox::XFlareMailbox;
                            (*mb_mut).cpushare.batch_rows = 0;
                            (*mb_mut).cpushare.more_batches = 0;
                        }
                        false
                    };
                    mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                }
                mailbox::MAILBOX_CMD_BATCH_PREFILL => {
                    last_cmd_was_decode = false;
                    if layer_id < first_routed_layer {
                        first_routed_layer = layer_id;
                    }
                    if layer_id == first_routed_layer {
                        swapper.try_flush_pending(true, None);
                        self.complete_cold_lookahead_if_any();
                    }
                    let desc = mb.batch_prefill;
                    let req_tok = desc.num_tokens as usize;
                    let req_k = desc.top_k as usize;
                    let bp_layer = (desc.layer_id as usize).min(num_layers - 1);
                    if batch_prefill_dma.is_none() && !batch_prefill_failed {
                        eprintln!(
                            "[xflare-batch-prefill] WARNING: BatchPrefillDma unavailable (req_tok={req_tok}); ensure eager boot init succeeded"
                        );
                        batch_prefill_failed = true;
                    }
                    let ok = if let Some(ref mut bp) = batch_prefill_dma {
                        if req_tok > bp.max_tokens() {
                            eprintln!(
                                "[xflare-batch-prefill] WARNING: req_tok={req_tok} exceeds max_tokens={} (set XFLARE_BATCH_PREFILL_MAX_TOKENS={req_tok})",
                                bp.max_tokens()
                            );
                            false
                        } else if bp.fetch_layer(&desc) {
                            let tc0 = std::time::Instant::now();
                            let (x_s, ids_s, w_s, out_f32_s, out_bf16_s) =
                                bp.host_slices_mut(req_tok, req_k);
                            if r0_ring_done_seq.load(Ordering::Acquire) < r0_ring_sent_seq {
                                self.r0_inflight_pair = Some((Arc::clone(&r0_ring_done_seq), r0_ring_sent_seq));
                            } else {
                                self.r0_inflight_pair = None;
                            }
                            r0_bp_tokens.store(req_tok.max(1), Ordering::Release);
                            let (n_routes, n_waves) = self.forward_bf16_batch_prefill(
                                bp_layer,
                                req_tok,
                                req_k,
                                x_s,
                                ids_s,
                                w_s,
                                out_f32_s,
                                out_bf16_s,
                            );
                            r0_bp_tokens.store(0, Ordering::Release);
                            self.r0_inflight_pair = None;
                            bp.total_compute_ns += tc0.elapsed().as_nanos() as u64;
                            bp.total_layers += 1;
                            bp.total_tokens += req_tok as u64;
                            bp.total_routes += n_routes as u64;
                            bp.total_waves += n_waves as u64;
                            bp.push_output(&desc)
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    mb.done.status.store(if ok { 0 } else { 2 }, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                    total_calls += 1;
                }
                mailbox::MAILBOX_CMD_MOE_FORWARD => {
                    if !r0_pinned_slots.is_empty() {
                        while r0_ring_done_seq.load(Ordering::Acquire) < r0_ring_sent_seq {
                            std::hint::spin_loop();
                        }
                        if let Some(ct) = self.cold_tier.as_mut() {
                            ct.unpin_ram_slots(&r0_pinned_slots);
                        }
                        r0_pinned_slots.clear();
                    }
                    if layer_id < first_routed_layer { first_routed_layer = layer_id; }
                    let t0 = std::time::Instant::now();
                    let is_decode_step = num_tokens <= max_decode_step_tokens;
                    if is_decode_step {
                        r0_ring_epoch.store(seq, Ordering::Release);
                        if last_done_layer != usize::MAX && layer_id < last_done_layer && layer_id == first_routed_layer {
                            // Observed a true step wrap-around: latch the highest routed layer seen in a full pass
                            // (prevents false mid-step swap triggers on step 1 while supporting dense-prefix + MTP models).
                            if step_max_layer > first_routed_layer {
                                if last_routed_layer.map_or(true, |prev| step_max_layer > prev) {
                                    last_routed_layer = Some(step_max_layer);
                                }
                            }
                            step_max_layer = layer_id;
                        }
                        if let Some(prev_t) = last_done_instant {
                            let gap_ns = t0.duration_since(prev_t).as_nanos() as u64;
                            if gap_ns < 50_000_000 { // ignore idle gaps > 50 ms between requests
                                if layer_id == last_done_layer + 1 {
                                    inter_layer_ns += gap_ns;
                                    inter_layer_cnt += 1;
                                } else if last_done_layer != usize::MAX
                                    && layer_id < last_done_layer
                                    && layer_id == first_routed_layer
                                {
                                    inter_step_ns += gap_ns;
                                    inter_step_cnt += 1;
                                }
                            }
                        }
                    }
                    let mut t_after_zero_ns = 0u64;
                    let mut t_before_pack_ns = 0u64;
                    let door_flags = mb.door.flags;
                    if is_decode_step && (door_flags & 1) != 0 {
                        if (door_flags & mailbox::MAILBOX_FLAG_HOT_HITS_EXT) != 0 {
                            let n_ext = (mb.tp_coop.hot_slots_ext as usize).min(mailbox::MAX_HOT_SLOTS_EXT);
                            hot_hits_snap[..n_ext].copy_from_slice(&mb.tp_coop.hot_hits_ext[..n_ext]);
                            hot_hits_len = n_ext;
                        } else {
                            hot_hits_snap[..mailbox::MAX_HOT_SLOTS_TRACKED].copy_from_slice(&mb.hot_hits);
                            hot_hits_len = mailbox::MAX_HOT_SLOTS_TRACKED;
                        }
                    }
                    let mut active_routes = 0usize;
                    let mut active_tok_mask = [0u64; 4]; // bitset up to 256 tokens
                    if num_routes > 0 && num_tokens > 0 {
                        let out_len = num_tokens * h;
                        let layer_off = layer_id * num_experts;
                        let ps_hot_match = l3_hot_first
                            && is_decode_step
                            && last_prestashed_layer == layer_id
                            && last_prestashed_cnt > 0;
                        for i in 0..num_routes {
                            let mut r = if use_routes_ext { mb.routes_ext[i] } else { mb.routes[i] };
                            let tid = r.token_id as usize;
                            if tid < 256 {
                                active_tok_mask[tid >> 6] |= 1u64 << (tid & 63);
                            }
                            let local_e = r.expert_id as usize;
                            if ps_hot_match && last_prestashed[..last_prestashed_cnt].contains(&(local_e as u16)) {
                                r.flags |= 1;
                            }
                            r.expert_id = (local_e + layer_off) as u16;
                            routes_local[i] = r;
                        }
                        active_routes = num_routes;
                        t_after_zero_ns = t0.elapsed().as_nanos() as u64;

                        let mut swap_pin_mask = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
                        if self.cold_tier.is_some() && swapper.is_enabled() {
                            swapper.fill_inflight_eid_mask(layer_id, &mut swap_pin_mask);
                        }
                        if (door_flags & mailbox::MAILBOX_FLAG_MISS_GPU_STOLEN) != 0 {
                            let n_st = (mb.miss_gpu.active_stolen_count as usize).min(mailbox::MAX_MISS_GPU_SLOTS);
                            for s in 0..n_st {
                                let se = mb.miss_gpu.active_stolen_eids[s] as usize;
                                if se < num_experts {
                                    cold_tier::pin_active_expert(&mut swap_pin_mask, se);
                                }
                            }
                        }
                        // Direct-pack Phase B: each NUMA lane zeroes its own L1 tile & packs directly -> mb.out_bf16!
                        // When GPU `combine` skips inactive rows (`flags & 2 != 0`), CPU skips zeroing inactive rows too!
                        self.exec.skip_inactive_zero.store((door_flags & 2) != 0, Ordering::Relaxed);
                        self.forward_bf16_tiered_direct(
                            num_tokens,
                            active_tok_mask,
                            &mb.x_bf16[..num_tokens * h],
                            &routes_local[..num_routes],
                            &swap_pin_mask,
                            &mut out_f32[..out_len],
                            mb.out_bf16.as_ptr() as *mut u16,
                        );
                        t_before_pack_ns = t0.elapsed().as_nanos() as u64;
                    }
                    // Swallow any late-arriving Pre-Gate seq for this just-executed layer strictly BEFORE
                    // unblocking GPU `combine` so we never replay stale L hints or swallow L+1!
                    last_pregate_seq = mb.abort._pad[7].load(Ordering::Acquire);
                    mb.done.status.store(0, Ordering::Relaxed);
                    mb.done.done_seq.store(seq, Ordering::Release);
                    let t_done = std::time::Instant::now();
                    last_done_instant = Some(t_done);
                    last_done_layer = layer_id;
                    last_cmd_was_decode = is_decode_step;
                    if is_decode_step {
                        let mask_pop: usize = active_tok_mask.iter().map(|w| w.count_ones() as usize).sum();
                        last_decode_active_toks = if active_routes > 0 && mask_pop > 0 {
                            mask_pop
                        } else {
                            num_tokens
                        };
                    }

                    // Post-done_seq telemetry & EMA updates (0 us added to GPU wake-up latency!)
                    let mut unique_cnt = 0usize;
                    let mut miss_local_cnt = 0usize;
                    if active_routes > 0 {
                        let layer_off = layer_id * num_experts;
                        let mut seen = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
                        let ps_match = last_prestashed_layer == layer_id;
                        if is_decode_step {
                            for v in miss_scores[layer_id].iter_mut() {
                                *v *= 0.65;
                            }
                        }
                        for i in 0..active_routes {
                            let local_e = (routes_local[i].expert_id as usize).saturating_sub(layer_off);
                            if local_e < num_experts {
                                if is_decode_step && miss_local_cnt < mailbox::MAX_MAILBOX_ROUTES_V9 {
                                    miss_local_eids[miss_local_cnt] = local_e as u16;
                                    miss_local_cnt += 1;
                                }
                                miss_counts[layer_id][local_e] += 1;
                                let w = local_e >> 6;
                                let bit = 1u64 << (local_e & 63);
                                if w < cold_tier::EXPERT_PIN_MASK_WORDS && (seen[w] & bit) == 0 {
                                    seen[w] |= bit;
                                    unique_cnt += 1;
                                    if is_decode_step {
                                        miss_scores[layer_id][local_e] += 1.0;
                                    }
                                    if ps_match && last_prestashed[..last_prestashed_cnt].contains(&(local_e as u16)) {
                                        prestash_hits += 1;
                                    }
                                }
                            }
                        }
                    }

                    let elapsed_ns = t_done.duration_since(t0).as_nanos() as u64;
                    total_calls += 1;
                    if is_decode_step {
                        decode_calls += 1;
                        layers_since_pregate = layers_since_pregate.saturating_add(1);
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
                        if layer_id > step_max_layer {
                            step_max_layer = layer_id;
                        }
                        let swap_trigger_layer = last_routed_layer.unwrap_or(num_layers.saturating_sub(1));
                        // Phase 3.5: Observe GPU hot hits + CPU misses (post-done_seq -> 0 us latency penalty!)
                        if swapper.is_enabled() && layer_id < mailbox::MAX_HOT_LAYERS {
                            swapper.observe_step_tokens(num_tokens);
                            swapper.observe_layer_cpu_us(layer_id, us as f32);
                            swapper.observe_layer_auto_elastic(
                                layer_id,
                                &mb.layer_hot[layer_id],
                                &mb.layer_hot_v9[layer_id],
                                Some(&mb.layer_elastic_v9[layer_id]),
                                &mb.layer_tiles[layer_id],
                                (door_flags & 1) != 0,
                                &hot_hits_snap[..hot_hits_len],
                                &miss_local_eids[..miss_local_cnt],
                            );
                            if layer_id == swap_trigger_layer {
                                if (door_flags & mailbox::MAILBOX_FLAG_MISS_GPU_STOLEN) != 0 {
                                    let t_mg = Instant::now();
                                    while mb.miss_gpu.load_done_seq.load(Ordering::Acquire) < seq {
                                        if t_mg.elapsed() >= Duration::from_millis(5) {
                                            break;
                                        }
                                        std::hint::spin_loop();
                                    }
                                }
                                self.complete_cold_lookahead_if_any();
                                // Run pipelined async DMA swaps strictly inside the inter-step draft window!
                                // Split borrow via raw pointer (only one closure runs at any instant on this single thread!).
                                if mb.stage_ring_v9.is_stream_idle() {
                                    let eng_ptr: *mut HostExpertEngine = self;
                                    swapper.run_inter_step_swaps_tp(
                                        &mb.door.doorbell_seq,
                                        last_seq,
                                        Some(&mb.elastic_ctrl.active_elastic_count),
                                        &mut miss_scores,
                                        |rank_id, global_eid, slab_ptr| unsafe {
                                            let l_idx = global_eid / num_experts;
                                            let g1c = if l_idx < mailbox::MAX_HOT_LAYERS && mb.layer_hot_v9[l_idx].g1_cols == 1 { 1 } else { 2 };
                                            if tp_world > 1 {
                                                (*eng_ptr).repack_tp_single_expert_parallel_ex(
                                                    rank_id, tp_world, global_eid, slab_ptr, g1c,
                                                );
                                            } else {
                                                (*eng_ptr).repack_single_expert_b12x_ex(global_eid, slab_ptr, g1c);
                                            }
                                        },
                                        |l, e| unsafe { (*eng_ptr).is_expert_ram_resident(l, e) },
                                        |l| unsafe { (*eng_ptr).alloc_swap_ram_slot(l) },
                                        |l, s| unsafe { (*eng_ptr).free_swap_ram_slot(l, s) },
                                        |l, old_e, ram_slot, d2h_ptr| unsafe {
                                            let g1c = if l < mailbox::MAX_HOT_LAYERS && mb.layer_hot_v9[l].g1_cols == 1 { 1 } else { 2 };
                                            (*eng_ptr).unpack_and_bind_expert_ex(l, old_e, ram_slot, d2h_ptr, g1c);
                                        },
                                        |l, new_e| unsafe {
                                            (*eng_ptr).unbind_and_reclaim_swap_expert(l, new_e);
                                        },
                                    );
                                }
                            }
                        }
                        // Phase 2: Interruptible attention-window L3 pre-stash for Layer (L+1)!
                        // When P2-1 Pre-Gate is actively feeding exact current-layer cold experts (`layers_since_pregate <= 2`),
                        // keep CPU free so next layer's Pre-Gate launches with ~20 ns latency instead of competing with stale EMA.
                        if cfg.prestash_k > 0 && layers_since_pregate > 2 && last_decode_active_toks <= pregate_max_tokens {
                            let fl = if first_routed_layer < num_layers { first_routed_layer } else { 0 };
                            let next_l = if layer_id >= swap_trigger_layer || layer_id + 1 >= num_layers {
                                fl
                            } else {
                                layer_id + 1
                            };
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
                                if self.cold_tier.is_some() && top_val[0] >= 1.5 {
                                    let cand_e = top_idx[0] as usize;
                                    if !self.is_expert_ram_resident(next_l, cand_e) {
                                        let mut swap_pin_next = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
                                        if swapper.is_enabled() {
                                            swapper.fill_inflight_eid_mask(next_l, &mut swap_pin_next);
                                        }
                                        self.submit_cold_lookahead(next_l, &[top_idx[0]], &swap_pin_next);
                                    }
                                }
                                let next_off = (next_l * num_experts) as u16;
                                let mut global_ids = [0u16; 16];
                                for j in 0..found {
                                    last_prestashed[j] = top_idx[j];
                                    global_ids[j] = next_off + top_idx[j];
                                }
                                last_prestashed_layer = next_l;
                                prestash_calls += 1;
                                let (aborted, completed_cnt) = self.prestash_l3_interruptible(
                                    &global_ids[..found],
                                    &mb.door.doorbell_seq,
                                    last_seq,
                                );
                                if aborted {
                                    prestash_aborts += 1;
                                }
                                last_prestashed_cnt = completed_cnt;
                                if completed_cnt == 0 {
                                    last_prestashed_layer = usize::MAX;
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
                            let comb_c = mb.abort.combine_calls.load(Ordering::Relaxed);
                            let wait_us = if comb_c > 0 {
                                (mb.abort.gpu_wait_ns.load(Ordering::Relaxed) as f64) / (comb_c as f64 * 1000.0)
                            } else {
                                0.0
                            };
                            let early_pct = if comb_c > 0 {
                                100.0 * (mb.abort.cpu_early_calls.load(Ordering::Relaxed) as f64) / (comb_c as f64)
                            } else {
                                0.0
                            };
                            eprintln!(
                                "[xflare-cpu] decode_calls={} avg_cpu={:.1}us gpu_wait_cpu={:.1}us(early={:.1}%) max={:.1}us avg_routes={:.2} avg_uniq={:.2} prestash={}(pregate={},skip={},aborts={},hits={}) dyn_swaps={}(hit={:.1}%,burst={}/{},aborts={})",
                                decode_calls, avg_us, wait_us, early_pct, decode_max_us, avg_r, avg_u, prestash_calls, pregate_calls, pregate_skipped, prestash_aborts, prestash_hits,
                                swapper.total_swaps, hit_pct, swapper.total_burst_steps, swapper.total_burst_episodes, swapper.total_aborts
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

        peer_stop.store(true, Ordering::SeqCst);
        if !r0_pinned_slots.is_empty() {
            while r0_ring_done_seq.load(Ordering::Acquire) < r0_ring_sent_seq {
                std::hint::spin_loop();
            }
            if let Some(ct) = self.cold_tier.as_mut() {
                ct.unpin_ram_slots(&r0_pinned_slots);
            }
            r0_pinned_slots.clear();
        }
        if let Some(tx) = r0_ring_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(rx) = r0_ring_return_rx.take() {
            if let Ok(Some(returned_eng)) = rx.recv() {
                stage_dma = Some(returned_eng);
            }
        }
        if let Some(hdl) = r0_ring_handle.take() {
            let _ = hdl.join();
        }
        if let Some(hdl) = sam_handle.take() {
            let _ = hdl.join();
        }
        for hdl in peer_stage_handles.drain(..) {
            let _ = hdl.join();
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
            let est_step_ms = ((num_layers as f64) * avg_us + (num_layers.saturating_sub(1) as f64) * avg_gap_us + avg_step_gap_us) / 1000.0;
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
            self.complete_cold_lookahead_if_any();
            if let Some(ref ct) = self.cold_tier {
                let mb_read = ct.total_bytes_read as f64 / (1024.0 * 1024.0);
                let avg_wait_us = if ct.total_fetches > 0 {
                    (ct.total_io_wait_ns as f64) / (ct.total_fetches as f64 * 1000.0)
                } else {
                    0.0
                };
                let avg_sub_us = if ct.total_fetches > 0 {
                    (ct.total_io_submit_ns as f64) / (ct.total_fetches as f64 * 1000.0)
                } else {
                    0.0
                };
                eprintln!(
                    "[xflare-cold-tier SUMMARY] O_DIRECT={} fetches={} evictions={} read={:.1}MiB avg_sub={:.1}us avg_wait={:.1}us overlap_calls={} lookahead={}",
                    ct.direct_io_enabled,
                    ct.total_fetches,
                    ct.total_evictions,
                    mb_read,
                    avg_sub_us,
                    avg_wait_us,
                    ct.decode_overlap_calls,
                    ct.lookahead_prefetches,
                );
            }
            if !self.miss_gpu_desc.is_null() {
                let (sc, se, sr) = unsafe {
                    (
                        ptr::read_volatile(&(*self.miss_gpu_desc).steal_calls),
                        ptr::read_volatile(&(*self.miss_gpu_desc).stolen_experts_total),
                        ptr::read_volatile(&(*self.miss_gpu_desc).stolen_routes_total),
                    )
                };
                let lseq = mb.miss_gpu.load_done_seq.load(Ordering::Acquire);
                eprintln!(
                    "[xflare-miss-gpu SUMMARY] steal_calls={} stolen_experts={} ({:.2}/call) stolen_routes={} ({:.2}/call) load_done_seq={}",
                    sc,
                    se,
                    if sc > 0 { se as f64 / sc as f64 } else { 0.0 },
                    sr,
                    if sc > 0 { sr as f64 / sc as f64 } else { 0.0 },
                    lseq,
                );
            }
            if let Some(ref eng) = stage_dma {
                let dma_s = (eng.total_dma_ns as f64 / 1e9).max(1e-9);
                let gb = eng.total_dma_bytes as f64 / 1e9;
                let rep_s = eng.total_repack_ns as f64 / 1e9;
                eprintln!(
                    "[xflare-stage-dma SUMMARY] total_tiles={} lookahead_hits={} ({:.1}%) early_signals={} trimmed_slots={} | bytes={:.2}GB dma={:.2}s ({:.1}GB/s) repack={:.2}s",
                    eng.total_tiles,
                    eng.lookahead_hits,
                    if eng.total_tiles > 0 { 100.0 * eng.lookahead_hits as f64 / eng.total_tiles as f64 } else { 0.0 },
                    eng.early_signals,
                    eng.trimmed_slots,
                    gb,
                    eng.total_dma_ns as f64 / 1e9,
                    gb / dma_s,
                    rep_s,
                );
            }
            if let Some(ref cs) = cpushare {
                if cs.total_layers > 0 {
                    let nl = cs.total_layers as f64;
                    let tot_sl = (cs.slices_overlapped + cs.slices_at_collect).max(1) as f64;
                    eprintln!(
                        "[xflare-cpushare SUMMARY] layers={} overflows={} avg_routes={:.0} avg_rows={:.0} | avg_d2h={:.2}ms avg_compute={:.1}ms avg_collect_wait={:.1}ms avg_h2d={:.2}ms | overlap={:.1}% ({}/{})",
                        cs.total_layers,
                        cs.total_overflows,
                        cs.total_routes as f64 / nl,
                        cs.total_touched_rows as f64 / nl,
                        cs.total_d2h_ns as f64 / (nl * 1e6),
                        cs.total_compute_ns as f64 / (nl * 1e6),
                        cs.total_collect_wait_ns as f64 / (nl * 1e6),
                        cs.total_h2d_ns as f64 / (nl * 1e6),
                        100.0 * (cs.slices_overlapped as f64) / tot_sl,
                        cs.slices_overlapped,
                        cs.slices_overlapped + cs.slices_at_collect,
                    );
                }
            }
            if let Some(ref bp) = batch_prefill_dma {
                if bp.total_layers > 0 {
                    let nl = bp.total_layers as f64;
                    eprintln!(
                        "[xflare-batch-prefill SUMMARY] layers={} avg_tok={:.0} avg_routes={:.0} avg_waves={:.2} | avg_d2h={:.2}ms avg_compute={:.2}ms avg_h2d={:.2}ms",
                        bp.total_layers,
                        bp.total_tokens as f64 / nl,
                        bp.total_routes as f64 / nl,
                        bp.total_waves as f64 / nl,
                        bp.total_d2h_ns as f64 / (nl * 1e6),
                        bp.total_compute_ns as f64 / (nl * 1e6),
                        bp.total_h2d_ns as f64 / (nl * 1e6),
                    );
                }
            }
            let tot_obs = swapper.total_hot_hits + swapper.total_cold_misses;
            let hit_pct = if tot_obs > 0 {
                100.0 * (swapper.total_hot_hits as f64) / (tot_obs as f64)
            } else {
                0.0
            };
            let sw_n = swapper.total_swaps.max(1) as f64;
            let (elas_act, elas_tot) = swapper.elastic_active_counts();
            let elas_str = if elas_tot > 0 {
                format!(",elas={}/{}", elas_act, elas_tot)
            } else {
                String::new()
            };
            let comb_calls = mb.abort.combine_calls.load(Ordering::Relaxed);
            let gpu_wait_str = if comb_calls > 0 {
                let wait_us = (mb.abort.gpu_wait_ns.load(Ordering::Relaxed) as f64) / (comb_calls as f64 * 1000.0);
                let early_pct = 100.0 * (mb.abort.cpu_early_calls.load(Ordering::Relaxed) as f64) / (comb_calls as f64);
                format!(" | gpu_wait_cpu={:.1}us(cpu_early={:.1}%)", wait_us, early_pct)
            } else {
                String::new()
            };
            let smt_str = if self.exec.max_lanes_per_node > self.exec.lanes_per_node {
                let sw = self.exec.smt_wake_calls.load(Ordering::Relaxed);
                format!(
                    " | smt_elastic={}/{}({}->{},wakes={})",
                    sw,
                    decode_calls,
                    self.exec.lanes_per_node * self.exec.num_nodes,
                    self.exec.max_lanes_per_node * self.exec.num_nodes,
                    sw
                )
            } else {
                String::new()
            };
            eprintln!(
                "[xflare-cpu SUMMARY] total_calls={} decode_calls={} avg_tok={:.2} avg_routes={:.2} avg_uniq={:.2} | avg_cpu={:.1}us (p50={:.1} p95={:.1} p99={:.1} prep={:.1} pack={:.1} max={:.1}us) | gpu_inter_layer={:.1}us gpu_inter_step={:.1}us{}{} | est_step={:.2}ms | prestash={}(pregate={},skip={},aborts={},hits={}) | dyn_swaps={}(gpu_hit={:.1}%{},burst={}/{},aborts={},evict={:.0}us,repack={:.0}us,dma={:.0}us,pub={:.0}us) | timeouts={}",
                total_calls, decode_calls, avg_tok, avg_r, avg_u,
                avg_us, p50, p95, p99, avg_zero_us, avg_pack_us, decode_max_us,
                avg_gap_us, avg_step_gap_us, gpu_wait_str, smt_str, est_step_ms,
                prestash_calls, pregate_calls, pregate_skipped, prestash_aborts, prestash_hits,
                swapper.total_swaps, hit_pct, elas_str, swapper.total_burst_steps, swapper.total_burst_episodes, swapper.total_aborts,
                swapper.evict_ns as f64 / (sw_n * 1000.0),
                swapper.repack_ns as f64 / (sw_n * 1000.0),
                swapper.dma_enq_ns as f64 / (sw_n * 1000.0),
                swapper.pub_ns as f64 / (sw_n * 1000.0),
                gpu_timeouts,
            );
        }
        if let Some(ref dump_path) = cfg.dump_profile_path {
            let layer_ids: Vec<usize> = (0..num_layers).collect();
            let counts: Vec<Vec<u64>> = if swapper.total_hot_hits + swapper.total_cold_misses > 0 {
                swapper.total_route_counts()
            } else {
                miss_counts.clone()
            };
            let payload = serde_json::json!({
                "num_layers": num_layers,
                "num_experts": num_experts,
                "decode_calls": decode_calls,
                "total_hot_hits": swapper.total_hot_hits,
                "total_cold_misses": swapper.total_cold_misses,
                "layer_ids": layer_ids,
                "counts": counts,
                "miss_counts": miss_counts,
            });
            if let Ok(s) = serde_json::to_string(&payload) {
                let _ = std::fs::write(dump_path, s);
                eprintln!(
                    "[xflare-cpu] Dumped {} layers (hot_hits={}, cold_misses={}) -> {:?}",
                    num_layers, swapper.total_hot_hits, swapper.total_cold_misses, dump_path
                );
            }
        }
    }

    /// Reference scalar FP32 verification of BF16 activations against the exact packed shards
    /// across all `ExpertFormat`s (`Mxfp4Block32`, `Nvfp4Block16`, `Mxfp8Block32`), `GatedAct`s,
    /// and uniform or non-uniform NUMA column partitions.
    pub fn forward_bf16_scalar_ref(&self, x_bf16: &[u16], routes: &[CpuRoute], num_tokens: usize) -> Vec<f32> {
        let h = self.exec.geom.hidden;
        let i_total = self.exec.geom.inter;
        let h_blks = h / 32;
        let i_blks = i_total / 32;
        let act = self.exec.geom.act;

        let mut x_f32 = vec![0.0f32; num_tokens * h];
        for (idx, &w) in x_bf16[..num_tokens * h].iter().enumerate() {
            x_f32[idx] = f32::from_bits((w as u32) << 16);
        }

        let mut out = vec![0.0f32; num_tokens * h];
        let mut tmp_bf16_g = [0u16; 32];
        let mut tmp_bf16_u = [0u16; 32];
        let mut tmp_bf16_d = [0u16; 32];

        for route in routes {
            let e = route.expert_id as usize;
            let t = route.token_id as usize;
            let mut mid = vec![0.0f32; i_total];
            for n in 0..self.exec.num_nodes {
                let shard = &self.exec.shards[n];
                let fmt = shard.expert_format(e);
                let gu_rb = fmt.gate_up_row_bytes(h);
                let i_n = shard.inter_per_node;
                let i_off = shard.inter_col_offset;
                let (scale_g, scale_u) = if fmt.is_nvfp4() {
                    let meta = unsafe { shard.nvfp4_meta(e) };
                    (meta.scale_gu, meta.effective_scale_up())
                } else {
                    (1.0f32, 1.0f32)
                };
                let base = unsafe { shard.gate_up_ptr(e) };
                for r in 0..i_n {
                    let rp = unsafe { base.add(r * gu_rb) };
                    let mut g_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    match fmt {
                        ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                            let mut sg_s = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                            let mut su_s = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                            let (sg_p, su_p, w_off) = if fmt == ExpertFormat::Mxfp4Scale2b {
                                let v_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_blks);
                                unsafe {
                                    decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_s.as_mut_ptr());
                                    decode_ue8m0_s2b_vec_avx512(rp.add(v_b), h_blks, shard, su_s.as_mut_ptr());
                                }
                                (sg_s.as_ptr(), su_s.as_ptr(), ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h))
                            } else {
                                (rp, unsafe { rp.add(h_blks) }, 2 * h_blks)
                            };
                            for b in 0..h_blks {
                                let sg = unsafe { *sg_p.add(b) } as usize;
                                let su = unsafe { *su_p.add(b) } as usize;
                                let wp = unsafe { rp.add(w_off + b * 32) };
                                for j in 0..32 {
                                    let bg = unsafe { *wp.add(j / 2) };
                                    let bu = unsafe { *wp.add(16 + j / 2) };
                                    let ng = if (j & 1) == 0 { bg & 0xF } else { bg >> 4 } as usize;
                                    let nu = if (j & 1) == 0 { bu & 0xF } else { bu >> 4 } as usize;
                                    let wg = f32::from_bits((MXFP4_LUT.tbl[sg][ng] as u32) << 16);
                                    let wu = f32::from_bits((MXFP4_LUT.tbl[su][nu] as u32) << 16);
                                    let xv = x_f32[t * h + b * 32 + j];
                                    g_acc += wg * xv;
                                    u_acc += wu * xv;
                                }
                            }
                        }
                        ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                            let s_stride = h / 16;
                            for b in 0..h_blks {
                                let sg_lo = unsafe { *rp.add(2 * b) } as usize;
                                let sg_hi = unsafe { *rp.add(2 * b + 1) } as usize;
                                let su_lo = unsafe { *rp.add(s_stride + 2 * b) } as usize;
                                let su_hi = unsafe { *rp.add(s_stride + 2 * b + 1) } as usize;
                                let wp = unsafe { rp.add(2 * s_stride + b * 32) };
                                for j in 0..32 {
                                    let bg = unsafe { *wp.add(j / 2) };
                                    let bu = unsafe { *wp.add(16 + j / 2) };
                                    let ng = if (j & 1) == 0 { bg & 0xF } else { bg >> 4 } as usize;
                                    let nu = if (j & 1) == 0 { bu & 0xF } else { bu >> 4 } as usize;
                                    let sg = if j < 16 { sg_lo } else { sg_hi };
                                    let su = if j < 16 { su_lo } else { su_hi };
                                    let wg = f32::from_bits((NVFP4_LUT.tbl[sg][ng] as u32) << 16);
                                    let wu = f32::from_bits((NVFP4_LUT.tbl[su][nu] as u32) << 16);
                                    let xv = x_f32[t * h + b * 32 + j];
                                    g_acc += wg * xv;
                                    u_acc += wu * xv;
                                }
                            }
                            g_acc *= scale_g;
                            u_acc *= scale_u;
                        }
                        ExpertFormat::Mxfp8Block32 => {
                            for b in 0..h_blks {
                                let sg = unsafe { *rp.add(b) };
                                let su = unsafe { *rp.add(h_blks + b) };
                                let wp = unsafe { rp.add(2 * h_blks + b * 64) };
                                unsafe {
                                    unpack_mxfp8_32_to_bf16(wp, sg, tmp_bf16_g.as_mut_ptr());
                                    unpack_mxfp8_32_to_bf16(wp.add(32), su, tmp_bf16_u.as_mut_ptr());
                                }
                                for j in 0..32 {
                                    let wg = f32::from_bits((tmp_bf16_g[j] as u32) << 16);
                                    let wu = f32::from_bits((tmp_bf16_u[j] as u32) << 16);
                                    let xv = x_f32[t * h + b * 32 + j];
                                    g_acc += wg * xv;
                                    u_acc += wu * xv;
                                }
                            }
                        }
                    }
                    let mv = f32::from_bits((f32_to_bf16(apply_gated_act(act, g_acc, u_acc)) as u32) << 16);
                    mid[i_off + r] = mv;
                }
            }
            for n in 0..self.exec.num_nodes {
                let shard = &self.exec.shards[n];
                let fmt = shard.expert_format(e);
                let dn_rb = fmt.down_row_bytes(i_total);
                let h_n = shard.hidden_per_node;
                let h_off = shard.hidden_col_offset;
                let scale_dn = if fmt.is_nvfp4() {
                    unsafe { shard.nvfp4_meta(e).scale_dn }
                } else {
                    1.0f32
                };
                let base = unsafe { shard.down_ptr(e) };
                for r in 0..h_n {
                    let rp = unsafe { base.add(r * dn_rb) };
                    let mut acc = 0.0f32;
                    match fmt {
                        ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                            let mut sd_s = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                            let (sd_p, w_off) = if fmt == ExpertFormat::Mxfp4Scale2b {
                                unsafe {
                                    decode_ue8m0_s2b_vec_avx512(rp, i_blks, shard, sd_s.as_mut_ptr());
                                }
                                (sd_s.as_ptr(), ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(i_total))
                            } else {
                                (rp, i_blks)
                            };
                            for b in 0..i_blks {
                                let sd = unsafe { *sd_p.add(b) } as usize;
                                let wp = unsafe { rp.add(w_off + b * 16) };
                                for j in 0..32 {
                                    let bd = unsafe { *wp.add(j / 2) };
                                    let nd = if (j & 1) == 0 { bd & 0xF } else { bd >> 4 } as usize;
                                    let wd = f32::from_bits((MXFP4_LUT.tbl[sd][nd] as u32) << 16);
                                    acc += wd * mid[b * 32 + j];
                                }
                            }
                        }
                        ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                            let s_stride = i_total / 16;
                            for b in 0..i_blks {
                                let sd_lo = unsafe { *rp.add(2 * b) } as usize;
                                let sd_hi = unsafe { *rp.add(2 * b + 1) } as usize;
                                let wp = unsafe { rp.add(s_stride + b * 16) };
                                for j in 0..32 {
                                    let bd = unsafe { *wp.add(j / 2) };
                                    let nd = if (j & 1) == 0 { bd & 0xF } else { bd >> 4 } as usize;
                                    let sd = if j < 16 { sd_lo } else { sd_hi };
                                    let wd = f32::from_bits((NVFP4_LUT.tbl[sd][nd] as u32) << 16);
                                    acc += wd * mid[b * 32 + j];
                                }
                            }
                            acc *= scale_dn;
                        }
                        ExpertFormat::Mxfp8Block32 => {
                            for b in 0..i_blks {
                                let sd = unsafe { *rp.add(b) };
                                let wp = unsafe { rp.add(i_blks + b * 32) };
                                unsafe {
                                    unpack_mxfp8_32_to_bf16(wp, sd, tmp_bf16_d.as_mut_ptr());
                                }
                                for j in 0..32 {
                                    let wd = f32::from_bits((tmp_bf16_d[j] as u32) << 16);
                                    acc += wd * mid[b * 32 + j];
                                }
                            }
                        }
                    }
                    out[t * h + h_off + r] += acc * route.weight;
                }
            }
        }
        out
    }

    /// Reference scalar FP32 verification of MXFP8 activations against the exact packed shard.
    pub fn forward_scalar_ref(&self, x_mxfp8: &[u8], x_scales: &[u8], routes: &[CpuRoute], num_tokens: usize) -> Vec<f32> {
        let h = self.exec.geom.hidden;
        let h_blks = h / 32;
        let mut x_bf16 = vec![0u16; num_tokens * h];
        for t in 0..num_tokens {
            for b in 0..h_blks {
                unsafe {
                    unpack_mxfp8_32_to_bf16(
                        x_mxfp8.as_ptr().add(t * h + b * 32),
                        x_scales[t * h_blks + b],
                        x_bf16.as_mut_ptr().add(t * h + b * 32),
                    );
                }
            }
        }
        self.forward_bf16_scalar_ref(&x_bf16, routes, num_tokens)
    }
}

impl Drop for HostExpertEngine {
    fn drop(&mut self) {
        self.exec.shutdown.store(true, Ordering::SeqCst);
        if self.exec.max_lanes_per_node > self.exec.lanes_per_node {
            self.exec.smt_futex.0.fetch_add(1, Ordering::SeqCst);
            futex_wake_all(&self.exec.smt_futex);
        }
        self.exec.worker_futex.0.fetch_add(1, Ordering::SeqCst);
        futex_wake_all(&self.exec.worker_futex);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Configurable physical-core reserve per NUMA node for `xflare-stage-ring-r0` AVX-512 tile repack
/// during `T > 2048` concurrent Selective Top-K (`BatchPrefillDma || Stage-Ring`) on non-cold-tier models.
/// Env `XFLARE_BP4K_REPACK_CORES` supports A/B tuning (`3` -> 5/3, `4` -> 4/4, `5` -> 3/5 on 8-core CCD).
#[inline]
pub(crate) fn configured_bp4k_repack_cores() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("XFLARE_BP4K_REPACK_CORES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 7)
    })
}

/// Lockstep disjoint physical-core split `(bp_cores, repack_cores)` per NUMA node.
/// `BatchPrefillDma` uses physical cores `[0 .. bp_cores)` while `TpRepackPool::new_numa_local_reversed`
/// uses reversed physical cores `[phys_lanes - repack_cores .. phys_lanes)` -> strictly 0 core overlap.
///
/// Guardrail 5-3A: when `has_cold_tier == true` (e.g. GLM-5.4 NVMe cold-tail) OR `bp_tokens <= 2048`,
/// always keep the proven `phys_lanes - 3 / 3` (`5/3` on 8-core CCD) split unchanged.
#[inline]
pub(crate) fn compute_bp_repack_core_split(
    phys_lanes: usize,
    bp_tokens: usize,
    has_cold_tier: bool,
    repack_cores_4k: usize,
) -> (usize, usize) {
    let p = phys_lanes.max(2);
    let want_repack = if !has_cold_tier && bp_tokens > 2048 {
        repack_cores_4k.clamp(1, p.saturating_sub(1))
    } else {
        3usize.min(p.saturating_sub(1))
    };
    let bp_c = p.saturating_sub(want_repack).max(1);
    let rep_c = p.saturating_sub(bp_c).max(1);
    (bp_c, rep_c)
}

#[cfg(test)]
mod p64_tests {
    use super::*;

    #[test]
    fn test_p64_gate_up_r4_and_balanced_partition_parity() {
        let geom = MoeGeometry {
            hidden: 5120,
            inter: 2304,
            num_experts: 32,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        let mut engine = HostExpertEngine::new_synthetic(geom, 32, 8, false, false).unwrap();
        let num_tokens = 12usize;
        let h_blks = geom.hidden / 32;
        let mut x_mxfp8 = vec![0u8; num_tokens * geom.hidden];
        let x_scales = vec![125u8; num_tokens * h_blks];
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        for b in x_mxfp8.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            // Signed E4M3FN values in [-1.75, +1.75] (bit 7 = sign, bits 0..5 = mag)
            *b = ((rng >> 32) as u8) & 0xBF;
        }
        // Mixed-M routes spanning M=1, M=2, M=3, M=5, M=6 across 10 experts (tests R=4, R=2, R=1, 32-row balanced split)
        let mut routes = Vec::new();
        for e in 0..5u16 {
            routes.push(CpuRoute { expert_id: e, token_id: (e % 12) as u8, flags: 0, weight: 0.25 });
        }
        for t in 0..2u8 {
            routes.push(CpuRoute { expert_id: 5, token_id: t, flags: 0, weight: 0.3 });
        }
        for t in 0..5u8 {
            routes.push(CpuRoute { expert_id: 6, token_id: t + 2, flags: 0, weight: 0.2 });
        }
        for t in 0..6u8 {
            routes.push(CpuRoute { expert_id: 7, token_id: t + 4, flags: 0, weight: 0.15 });
        }
        for e in 8..10u16 {
            routes.push(CpuRoute { expert_id: e, token_id: 11, flags: 0, weight: 0.4 });
        }
        let ref_out = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes, num_tokens);
        let mut simd_out = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut simd_out);
        let mut max_abs = 0.0f32;
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for (&a, &b) in ref_out.iter().zip(simd_out.iter()) {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_sq_err += (d as f64) * (d as f64);
            sum_sq_ref += (a as f64) * (a as f64);
        }
        let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
        println!("P6.4 parity OK: max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}, ref_rms={:.4}", (sum_sq_ref / ref_out.len() as f64).sqrt());
        assert!(rel_l2 < 1e-5, "P6.4 parity failed: max_abs={max_abs}, rel_l2={rel_l2}");

        // Round 4: Verify bit-exact parity (0 bit diffs!) between global out_f32 and L1-local stack accumulator!
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            let v = ((i % 29) as f32 - 14.0) * 0.0625;
            *w = f32_to_bf16(v);
        }
        let mut out_global = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_global);
        let mut ref_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, &v) in out_global.iter().enumerate() {
            ref_bf16[i] = f32_to_bf16(v);
        }
        let mut active_mask = [0u64; 4];
        for r in &routes {
            active_mask[(r.token_id as usize) >> 6] |= 1u64 << ((r.token_id as usize) & 63);
        }
        let mut dummy_f32 = vec![123.0f32; num_tokens * geom.hidden];
        let mut direct_bf16 = vec![0xBEEFu16; num_tokens * geom.hidden];
        engine.exec.skip_inactive_zero.store(false, Ordering::Relaxed);
        engine.forward_bf16_direct(
            num_tokens,
            active_mask,
            &x_bf16,
            &routes,
            &mut dummy_f32,
            direct_bf16.as_mut_ptr(),
        );
        let mut diffs = 0usize;
        for i in 0..ref_bf16.len() {
            if ref_bf16[i] != direct_bf16[i] {
                diffs += 1;
            }
        }
        assert_eq!(diffs, 0, "Round 4 L1-local Phase B bit-exact parity failed: {diffs} diffs!");
        println!("Round 4 L1-local Phase B parity OK: 0/{} bit diffs!", ref_bf16.len());
    }

    #[test]
    fn test_v26_wide_m_1_to_12_and_elastic_smt_parity() {
        let geom = MoeGeometry {
            hidden: 5120,
            inter: 2304,
            num_experts: 32,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        unsafe {
            std::env::set_var("XFLARE_ELASTIC_SMT_LANES", "14");
            std::env::set_var("XFLARE_SMT_ROUTE_THRESH", "24");
        }
        let mut engine = HostExpertEngine::new_synthetic(geom, 32, 8, false, false).unwrap();
        unsafe {
            std::env::remove_var("XFLARE_ELASTIC_SMT_LANES");
            std::env::remove_var("XFLARE_SMT_ROUTE_THRESH");
        }

        let num_tokens = 24usize;
        let h_blks = geom.hidden / 32;
        let mut x_mxfp8 = vec![0u8; num_tokens * geom.hidden];
        let x_scales = vec![125u8; num_tokens * h_blks];
        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        for b in x_mxfp8.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = ((rng >> 32) as u8) & 0xBF;
        }

        // 1) Low-route batch (< 24 routes -> physical cores only): M=1, 2, 5, 6
        let mut routes_lo = Vec::new();
        routes_lo.push(CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.3 });
        for t in 0..5u8 {
            routes_lo.push(CpuRoute { expert_id: 1, token_id: t, flags: 0, weight: 0.2 });
        }
        for t in 0..6u8 {
            routes_lo.push(CpuRoute { expert_id: 2, token_id: t + 2, flags: 0, weight: 0.15 });
        }
        let ref_lo = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes_lo, num_tokens);
        let mut out_lo = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes_lo, &mut out_lo);
        let (mut err_sq, mut ref_sq) = (0.0f64, 0.0f64);
        for (&a, &b) in ref_lo.iter().zip(out_lo.iter()) {
            let d = (a - b) as f64;
            err_sq += d * d;
            ref_sq += (a as f64) * (a as f64);
        }
        let rel_lo = (err_sq / ref_sq.max(1e-30)).sqrt();
        assert!(rel_lo < 1e-5, "v2.6 low-route M=1..6 parity failed: rel_l2={rel_lo}");
        assert_eq!(engine.exec.smt_wake_calls.load(Ordering::Relaxed), 0);

        // 2) Heavy-route batch (>= 24 routes -> wakes elastic SMT): spans M=5, 6, 9, 12, and overflow M=14 (12+2)
        let mut routes_hi = Vec::new();
        for t in 0..5u8 {
            routes_hi.push(CpuRoute { expert_id: 3, token_id: t, flags: 0, weight: 0.2 });
        }
        for t in 0..6u8 {
            routes_hi.push(CpuRoute { expert_id: 4, token_id: t + 3, flags: 0, weight: 0.25 });
        }
        for t in 0..9u8 {
            routes_hi.push(CpuRoute { expert_id: 5, token_id: t + 2, flags: 0, weight: 0.15 });
        }
        for t in 0..12u8 {
            routes_hi.push(CpuRoute { expert_id: 6, token_id: t + 5, flags: 0, weight: 0.12 });
        }
        for t in 0..14u8 {
            routes_hi.push(CpuRoute { expert_id: 7, token_id: t + 10, flags: 0, weight: 0.10 });
        }
        let ref_hi = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes_hi, num_tokens);
        let mut out_hi = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes_hi, &mut out_hi);
        let (mut err_sq2, mut ref_sq2) = (0.0f64, 0.0f64);
        for (&a, &b) in ref_hi.iter().zip(out_hi.iter()) {
            let d = (a - b) as f64;
            err_sq2 += d * d;
            ref_sq2 += (a as f64) * (a as f64);
        }
        let rel_hi = (err_sq2 / ref_sq2.max(1e-30)).sqrt();
        assert!(rel_hi < 1e-5, "v2.6 heavy-route M=5..12+SMT parity failed: rel_l2={rel_hi}");
        // Also test parking + re-wake after >2ms idle
        std::thread::sleep(std::time::Duration::from_millis(3));
        engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes_hi, &mut out_hi);
        assert!(
            engine.exec.max_lanes_per_node == engine.exec.lanes_per_node
                || engine.exec.smt_wake_calls.load(Ordering::Relaxed) >= 2
        );
        println!("v2.6 wide-M (1..12) + elastic SMT parity OK: rel_lo={rel_lo:.3e}, rel_hi={rel_hi:.3e}");
    }

    #[test]
    fn test_mailbox_abi_v9_and_2048_routes() {
        assert_eq!(mailbox::MAILBOX_ABI_VERSION, 10);
        assert_eq!(std::mem::offset_of!(mailbox::XFlareMailbox, routes_ext), 6_377_984);
        assert_eq!(std::mem::offset_of!(mailbox::XFlareMailbox, miss_gpu), 6_431_872);
        assert_eq!(std::mem::offset_of!(mailbox::XFlareMailbox, sam_ctrl), 6_521_472);
        assert_eq!(std::mem::offset_of!(mailbox::XFlareMailbox, batch_prefill), 6_824_704);
        assert_eq!(mailbox::XFlareMailbox::byte_size(), 6_824_832);
        assert!(mailbox::XFlareMailbox::byte_size() <= mailbox::MAILBOX_ALLOC_BYTES);

        let geom = MoeGeometry {
            hidden: 256,
            inter: 256,
            num_experts: 32,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        let mut engine = HostExpertEngine::new_synthetic(geom, 32, 2, false, false).unwrap();
        let num_tokens = 256;
        let top_k = 8; // 256 * 8 = 2048 routes (> legacy 1536 MAX_MAILBOX_ROUTES)
        let h_blks = geom.hidden / 32;
        let mut x_mxfp8 = vec![0u8; num_tokens * geom.hidden];
        let x_scales = vec![125u8; num_tokens * h_blks];
        for (i, b) in x_mxfp8.iter_mut().enumerate() {
            *b = ((i * 17 + 5) as u8) & 0x3F;
        }
        let mut routes = Vec::with_capacity(num_tokens * top_k);
        for t in 0..num_tokens {
            for k in 0..top_k {
                let eid = ((t * 7 + k * 5) % 32) as u16;
                routes.push(CpuRoute {
                    expert_id: eid,
                    token_id: t as u8,
                    flags: 0,
                    weight: 0.125,
                });
            }
        }
        let ref_out = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes, num_tokens);
        let mut simd_out = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut simd_out);
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for (&a, &b) in ref_out.iter().zip(simd_out.iter()) {
            let d = (a - b) as f64;
            sum_sq_err += d * d;
            sum_sq_ref += (a as f64) * (a as f64);
        }
        let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
        assert!(rel_l2 < 1e-5, "ABI v9 2048-route parity failed: rel_l2={rel_l2}");
    }

    #[test]
    fn test_stage12_nvfp4_mxfp8_situ_and_xfw_v2_parity() {
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::SiTU { gate_cap: 4.0, up_cap: 25.0 },
        };
        let layer_fmts = [ExpertFormat::Nvfp4Block16, ExpertFormat::Mxfp8Block32];
        let mut engine = HostExpertEngine::new_synthetic_with_formats(geom, &layer_fmts, 8, 2, false, false).unwrap();

        let num_tokens = 12usize;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            let v = (((i * 13 + 7) % 41) as f32 - 20.0) * 0.05;
            *w = f32_to_bf16(v);
        }

        // Test Layer 0 (Nvfp4Block16, experts 0..8) across M=1, M=2, M=5 (covering R=4 and R=1 paths)
        let mut routes_nvfp4 = Vec::new();
        routes_nvfp4.push(CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.35 });
        routes_nvfp4.push(CpuRoute { expert_id: 1, token_id: 1, flags: 0, weight: 0.25 });
        routes_nvfp4.push(CpuRoute { expert_id: 1, token_id: 2, flags: 0, weight: 0.30 });
        for t in 3..8u8 {
            routes_nvfp4.push(CpuRoute { expert_id: 2, token_id: t, flags: 0, weight: 0.15 });
        }
        let ref_nv = engine.forward_bf16_scalar_ref(&x_bf16, &routes_nvfp4, num_tokens);
        let mut simd_nv = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_bf16(num_tokens, &x_bf16, &routes_nvfp4, &mut simd_nv);
        let mut err_nv = 0.0f64;
        let mut norm_nv = 0.0f64;
        for (&a, &b) in ref_nv.iter().zip(simd_nv.iter()) {
            let d = (a - b) as f64;
            err_nv += d * d;
            norm_nv += (a as f64) * (a as f64);
        }
        let rel_nv = (err_nv / norm_nv.max(1e-30)).sqrt();
        println!("Stage 1.2 NVFP4 + SiTU parity: rel_l2={rel_nv:.6e}, norm={:.4}", norm_nv.sqrt());
        assert!(norm_nv.sqrt() > 1.0, "NVFP4 norm too small: {}", norm_nv.sqrt());
        assert!(rel_nv < 1e-5, "NVFP4 + SiTU parity failed: rel_l2={rel_nv}");

        // Test Layer 1 (Mxfp8Block32, global experts 8..16) across M=1, M=2, M=5
        let mut routes_mxfp8 = Vec::new();
        routes_mxfp8.push(CpuRoute { expert_id: 8, token_id: 0, flags: 0, weight: 0.40 });
        routes_mxfp8.push(CpuRoute { expert_id: 9, token_id: 1, flags: 0, weight: 0.20 });
        routes_mxfp8.push(CpuRoute { expert_id: 9, token_id: 2, flags: 0, weight: 0.35 });
        for t in 4..9u8 {
            routes_mxfp8.push(CpuRoute { expert_id: 10, token_id: t, flags: 0, weight: 0.18 });
        }
        let ref_m8 = engine.forward_bf16_scalar_ref(&x_bf16, &routes_mxfp8, num_tokens);
        let mut simd_m8 = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_bf16(num_tokens, &x_bf16, &routes_mxfp8, &mut simd_m8);
        let mut err_m8 = 0.0f64;
        let mut norm_m8 = 0.0f64;
        for (&a, &b) in ref_m8.iter().zip(simd_m8.iter()) {
            let d = (a - b) as f64;
            err_m8 += d * d;
            norm_m8 += (a as f64) * (a as f64);
        }
        let rel_m8 = (err_m8 / norm_m8.max(1e-30)).sqrt();
        println!("Stage 1.2 MXFP8 + SiTU parity: rel_l2={rel_m8:.6e}, norm={:.4}", norm_m8.sqrt());
        assert!(norm_m8.sqrt() > 1.0, "MXFP8 norm too small: {}", norm_m8.sqrt());
        assert!(rel_m8 < 1e-5, "MXFP8 + SiTU parity failed: rel_l2={rel_m8}");

        // Test XFW v2 mixed-layer disk roundtrip (write 8 shards -> load_pool_parallel -> bit-exact output!)
        let tmp_dir = std::env::temp_dir().join(format!("xfw_v2_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let num_nodes = engine.num_nodes();
        let mut shard_files = Vec::with_capacity(num_nodes);
        for n in 0..num_nodes {
            let sh = &engine.exec.shards[n];
            let p = tmp_dir.join(format!("node{n}.xfw"));
            let mut f = std::fs::File::create(&p).unwrap();
            let mut ext = xfw::XfwHeaderV2Ext {
                act_up_cap: 25.0,
                inter_col_offset: sh.inter_col_offset as u32,
                inter_per_node: sh.inter_per_node as u32,
                hidden_col_offset: sh.hidden_col_offset as u32,
                hidden_per_node: sh.hidden_per_node as u32,
                ..Default::default()
            };
            let mut cur_file_off = xfw::XFW_HEADER_BYTES as u64;
            for (l, &fmt) in layer_fmts.iter().enumerate() {
                let eid0 = l * 8;
                ext.layer_formats[l] = fmt.code();
                ext.layer_expert_stride[l] = sh.stride_lut[eid0];
                ext.layer_gu_bytes[l] = sh.gu_bytes_lut[eid0];
                ext.layer_dn_bytes[l] = sh.dn_bytes_lut[eid0];
                ext.layer_file_offset[l] = cur_file_off;
                cur_file_off += (sh.stride_lut[eid0] as u64) * 8;
            }
            let total_payload = cur_file_off - (xfw::XFW_HEADER_BYTES as u64);
            let hdr = xfw::XfwHeader {
                magic: xfw::XFW_MAGIC,
                version: xfw::XFW_VERSION_V2,
                num_layers: 2,
                num_experts: 8,
                hidden: geom.hidden as u32,
                inter: geom.inter as u32,
                num_nodes: num_nodes as u32,
                node_id: n as u32,
                act_kind: 2,
                act_limit: 4.0,
                expert_stride: sh.expert_stride as u64,
                gu_bytes: sh.gate_up_bytes_per_expert as u64,
                dn_bytes: sh.down_bytes_per_expert as u64,
                payload_offset: xfw::XFW_HEADER_BYTES as u64,
                total_payload_bytes: total_payload,
            };
            xfw::write_xfw_header_v2(&mut f, &hdr, &ext).unwrap();
            let payload_slice = unsafe { std::slice::from_raw_parts(sh.buf.ptr, total_payload as usize) };
            std::io::Write::write_all(&mut f, payload_slice).unwrap();
            shard_files.push(p.to_string_lossy().to_string());
        }
        let manifest_path = tmp_dir.join("manifest.json");
        let manifest = xfw::XfwPoolManifest {
            format: "XFW2".to_string(),
            model_name: "unit-test-mixed".to_string(),
            source_checkpoint: "synthetic".to_string(),
            num_layers: 2,
            num_experts: 8,
            hidden: geom.hidden,
            inter: geom.inter,
            num_nodes,
            act_kind: "situ".to_string(),
            act_limit: 4.0,
            act_up_cap: 25.0,
            expert_stride: engine.exec.shards[0].expert_stride,
            layer_formats: vec!["nvfp4".to_string(), "mxfp8".to_string()],
            inter_blocks_per_node: vec![],
            hidden_blocks_per_node: vec![],
            shard_files,
        };
        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

        let (_loaded_m, mut loaded_eng) = HostExpertEngine::from_xfw_pool(&manifest_path, 2, false).unwrap();
        let mut mixed_routes = routes_nvfp4.clone();
        mixed_routes.extend_from_slice(&routes_mxfp8);
        let mut out_orig = vec![0.0f32; num_tokens * geom.hidden];
        let mut out_loaded = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_bf16(num_tokens, &x_bf16, &mixed_routes, &mut out_orig);
        loaded_eng.forward_bf16(num_tokens, &x_bf16, &mixed_routes, &mut out_loaded);
        for (a, b) in out_orig.iter().zip(out_loaded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "XFW v2 roundtrip bit mismatch!");
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_stage13_multiformat_repack_and_unpack_roundtrip_bit_exact() {
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::SiTU { gate_cap: 4.0, up_cap: 25.0 },
        };
        let fmts = [
            ExpertFormat::Mxfp4Block32,
            ExpertFormat::Nvfp4Block16,
            ExpertFormat::Mxfp8Block32,
        ];
        let mut engine = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 8, 2, false, false).unwrap();

        for (l, &fmt) in fmts.iter().enumerate() {
            let layout1 = stage::StageSlabLayout::for_format(geom, fmt, 1);
            let mut slab = vec![0u8; layout1.slab_bytes + 64];
            let aligned_off = (64 - ((slab.as_ptr() as usize) & 63)) & 63;
            let slab_ptr = unsafe { slab.as_mut_ptr().add(aligned_off) };

            let src_eid = l * 8 + 2;
            let dst_eid = l * 8 + 7;
            engine.repack_single_expert_b12x(src_eid, slab_ptr);

            // Unpack from slab back into `dst_eid`'s RAM slot across all 8 NUMA shards and verify 100% bit-exactness!
            for n in 0..engine.num_nodes() {
                let sh = &engine.exec.shards[n];
                let dst_off = sh.slot_byte_off[dst_eid].load(Ordering::Relaxed);
                let src_off = sh.slot_byte_off[src_eid].load(Ordering::Relaxed);
                let valid_bytes = sh.total_expert_bytes(src_eid);
                unsafe {
                    ptr::write_bytes(sh.buf.ptr.add(dst_off), 0xAA, valid_bytes);
                    stage::unpack_expert_node_range_from_slab(
                        sh,
                        geom,
                        fmt,
                        1,
                        0,
                        slab_ptr as *const u8,
                        dst_off,
                        0,
                        sh.inter_per_node,
                        0,
                        sh.hidden_per_node,
                    );
                    let s_slice = std::slice::from_raw_parts(sh.buf.ptr.add(src_off), valid_bytes);
                    let d_slice = std::slice::from_raw_parts(sh.buf.ptr.add(dst_off), valid_bytes);
                    assert_eq!(s_slice, d_slice, "Stage 1.3 repack->unpack mismatch on fmt={fmt:?} node={n}");
                }
            }
        }
    }

    #[test]
    fn test_stage14_scheme_b_nonuniform_32row_numa_split_parity() {
        // Production geometry H=4608 (144 blocks), I=2304 (72 blocks) with non-uniform B4 split [7,9,9,9,10,9,10,9]
        let geom = MoeGeometry {
            hidden: 4608,
            inter: 2304,
            num_experts: 4,
            act: GatedAct::SiTU { gate_cap: 4.0, up_cap: 25.0 },
        };
        let fmts = [ExpertFormat::Nvfp4Block16, ExpertFormat::Mxfp8Block32];
        let mut eng_uniform = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 4, 2, false, false).unwrap();
        if eng_uniform.num_nodes() != 8 {
            return;
        }
        let ib = [7, 9, 9, 9, 10, 9, 10, 9];
        let hb = [14, 18, 18, 18, 20, 18, 20, 18];
        let mut eng_nonuni =
            HostExpertEngine::new_synthetic_nonuniform(geom, &fmts, 4, &ib, &hb, 2, false, false).unwrap();

        // Copy exact weights from uniform shards -> GPU slab -> non-uniform shards!
        let max_slab = stage::StageSlabLayout::for_format(geom, ExpertFormat::Mxfp8Block32, 1).slab_bytes;
        let mut slab = vec![0u8; max_slab + 64];
        let aligned_off = (64 - ((slab.as_ptr() as usize) & 63)) & 63;
        let slab_ptr = unsafe { slab.as_mut_ptr().add(aligned_off) };
        for l in 0..2 {
            for e in 0..4 {
                let ge = l * 4 + e;
                eng_uniform.repack_single_expert_b12x(ge, slab_ptr);
                eng_nonuni.unpack_and_bind_expert(l, e, e as u16, slab_ptr as *const u8);
            }
        }

        let num_tokens = 8;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 19 + 3) % 37) as f32 - 18.0) * 0.04);
        }
        let routes = vec![
            CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.4 },
            CpuRoute { expert_id: 1, token_id: 1, flags: 0, weight: 0.3 },
            CpuRoute { expert_id: 1, token_id: 2, flags: 0, weight: 0.5 },
            CpuRoute { expert_id: 4, token_id: 3, flags: 0, weight: 0.6 },
            CpuRoute { expert_id: 5, token_id: 4, flags: 0, weight: 0.25 },
            CpuRoute { expert_id: 5, token_id: 5, flags: 0, weight: 0.35 },
            CpuRoute { expert_id: 5, token_id: 6, flags: 0, weight: 0.45 },
        ];
        let mut out_uni = vec![0.0f32; num_tokens * geom.hidden];
        let mut out_non = vec![0.0f32; num_tokens * geom.hidden];
        eng_uniform.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_uni);
        eng_nonuni.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_non);
        for (a, b) in out_uni.iter().zip(out_non.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "Scheme B non-uniform 32-row split mismatch!");
        }
        println!("Stage 1.4 Scheme B non-uniform [7,9,9,9,10,9,10,9] parity: 0/{} bit diffs!", out_uni.len());
    }

    #[test]
    fn test_stage14_scheme_a_vram_exclusive_tiered_load_and_bidirectional_swap() {
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::SiTU { gate_cap: 4.0, up_cap: 25.0 },
        };
        let fmts = [ExpertFormat::Nvfp4Block16, ExpertFormat::Mxfp8Block32];
        let mut full_eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 8, 2, false, false).unwrap();

        // Write XFW v2 pool to temp dir
        let tmp_dir = std::env::temp_dir().join(format!("xfw_stage14_a_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let num_nodes = full_eng.num_nodes();
        let mut shard_files = Vec::with_capacity(num_nodes);
        for n in 0..num_nodes {
            let sh = &full_eng.exec.shards[n];
            let p = tmp_dir.join(format!("node{n}.xfw"));
            let mut f = std::fs::File::create(&p).unwrap();
            let mut ext = xfw::XfwHeaderV2Ext {
                act_up_cap: 25.0,
                inter_col_offset: sh.inter_col_offset as u32,
                inter_per_node: sh.inter_per_node as u32,
                hidden_col_offset: sh.hidden_col_offset as u32,
                hidden_per_node: sh.hidden_per_node as u32,
                ..Default::default()
            };
            let mut cur_file_off = xfw::XFW_HEADER_BYTES as u64;
            for (l, &fmt) in fmts.iter().enumerate() {
                let eid0 = l * 8;
                ext.layer_formats[l] = fmt.code();
                ext.layer_expert_stride[l] = sh.stride_lut[eid0];
                ext.layer_gu_bytes[l] = sh.gu_bytes_lut[eid0];
                ext.layer_dn_bytes[l] = sh.dn_bytes_lut[eid0];
                ext.layer_file_offset[l] = cur_file_off;
                cur_file_off += (sh.stride_lut[eid0] as u64) * 8;
            }
            let total_payload = cur_file_off - (xfw::XFW_HEADER_BYTES as u64);
            let hdr = xfw::XfwHeader {
                magic: xfw::XFW_MAGIC,
                version: xfw::XFW_VERSION_V2,
                num_layers: 2,
                num_experts: 8,
                hidden: geom.hidden as u32,
                inter: geom.inter as u32,
                num_nodes: num_nodes as u32,
                node_id: n as u32,
                act_kind: 2,
                act_limit: 4.0,
                expert_stride: sh.expert_stride as u64,
                gu_bytes: sh.gate_up_bytes_per_expert as u64,
                dn_bytes: sh.down_bytes_per_expert as u64,
                payload_offset: xfw::XFW_HEADER_BYTES as u64,
                total_payload_bytes: total_payload,
            };
            xfw::write_xfw_header_v2(&mut f, &hdr, &ext).unwrap();
            let payload_slice = unsafe { std::slice::from_raw_parts(sh.buf.ptr, total_payload as usize) };
            std::io::Write::write_all(&mut f, payload_slice).unwrap();
            shard_files.push(p.to_string_lossy().to_string());
        }
        let manifest_path = tmp_dir.join("manifest.json");
        let manifest = xfw::XfwPoolManifest {
            format: "XFW2".to_string(),
            model_name: "unit-test-scheme-a".to_string(),
            source_checkpoint: "synthetic".to_string(),
            num_layers: 2,
            num_experts: 8,
            hidden: geom.hidden,
            inter: geom.inter,
            num_nodes,
            act_kind: "situ".to_string(),
            act_limit: 4.0,
            act_up_cap: 25.0,
            expert_stride: full_eng.exec.shards[0].expert_stride,
            layer_formats: vec!["nvfp4".to_string(), "mxfp8".to_string()],
            inter_blocks_per_node: vec![],
            hidden_blocks_per_node: vec![],
            shard_files,
        };
        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

        // Load with VRAM-exclusive tiering: experts [0, 1, 2] per layer live in GPU VRAM (excluded from RAM!)
        let tier_cfg = xfw::PoolTierConfig {
            vram_exclusive: true,
            hot_slots: 3,
            seed_profile_path: None,
            explicit_hot_eids: Some(vec![vec![0, 1, 2], vec![0, 1, 2]]),
            cold_tail_experts: 0,
            spare_swap_slots_per_layer: 2,
            spare_cold_slots_per_layer: 0,
            node0_reserve_bytes: 0,
        };
        let (_m, mut excl_eng) = HostExpertEngine::from_xfw_pool_tiered(&manifest_path, 2, false, &tier_cfg).unwrap();

        // Verify hot experts 0..3 are NOT in RAM, warm experts 3..8 ARE in RAM, and RAM slots/layer = 5 + 2 = 7 < 8
        for l in 0..2 {
            assert_eq!(excl_eng.exec.shards[0].layer_ram_slots[l], 7);
            for e in 0..3 {
                assert!(!excl_eng.is_expert_ram_resident(l, e));
            }
            for e in 3..8 {
                assert!(excl_eng.is_expert_ram_resident(l, e));
            }
        }

        // Simulate bidirectional swap on Layer 0 (NVFP4) & Layer 1 (MXFP8):
        // Evict GPU-hot expert `1` (from full_eng repacked GPU slab) into a spare RAM slot, and promote RAM expert `4`!
        let max_slab = stage::StageSlabLayout::for_format(geom, ExpertFormat::Mxfp8Block32, 1).slab_bytes;
        let mut d2h_slab = vec![0u8; max_slab + 64];
        let mut h2d_slab = vec![0u8; max_slab + 64];
        let d2h_ptr = unsafe { d2h_slab.as_mut_ptr().add((64 - ((d2h_slab.as_ptr() as usize) & 63)) & 63) };
        let h2d_ptr = unsafe { h2d_slab.as_mut_ptr().add((64 - ((h2d_slab.as_ptr() as usize) & 63)) & 63) };

        for l in 0..2 {
            full_eng.repack_single_expert_b12x(l * 8 + 1, d2h_ptr);
            let spare_slot = excl_eng.alloc_swap_ram_slot(l).expect("missing spare swap slot");
            excl_eng.unpack_and_bind_expert(l, 1, spare_slot, d2h_ptr as *const u8);
            excl_eng.repack_single_expert_b12x(l * 8 + 4, h2d_ptr);
            excl_eng.unbind_and_reclaim_swap_expert(l, 4);
            assert!(excl_eng.is_expert_ram_resident(l, 1));
            assert!(!excl_eng.is_expert_ram_resident(l, 4));
            assert_eq!(excl_eng.tier_plan.as_ref().unwrap().free_swap_slots[l].len(), 2);
        }

        // Verify `excl_eng` computes bit-exact output on newly D2H-evicted expert `1` + warm expert `5` across both layers!
        let num_tokens = 4;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 11 + 5) % 31) as f32 - 15.0) * 0.05);
        }
        let routes = vec![
            CpuRoute { expert_id: 1, token_id: 0, flags: 0, weight: 0.5 },
            CpuRoute { expert_id: 5, token_id: 1, flags: 0, weight: 0.4 },
            CpuRoute { expert_id: 9, token_id: 2, flags: 0, weight: 0.6 },
            CpuRoute { expert_id: 13, token_id: 3, flags: 0, weight: 0.3 },
        ];
        let mut out_full = vec![0.0f32; num_tokens * geom.hidden];
        let mut out_excl = vec![0.0f32; num_tokens * geom.hidden];
        full_eng.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_full);
        excl_eng.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_excl);
        for (a, b) in out_full.iter().zip(out_excl.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "Scheme A bidirectional swap output mismatch!");
        }
        println!("Stage 1.4 Scheme A VRAM-exclusive load + bidirectional swap parity: 0/{} bit diffs!", out_full.len());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_stage15_cold_tier_io_uring_two_pass_overlap_and_s0_overflow_parity() {
        use std::io::Write;
        let geom = MoeGeometry {
            hidden: 256,
            inter: 256,
            num_experts: 16,
            act: GatedAct::SiTU { gate_cap: 4.0, up_cap: 25.0 },
        };
        let layer_fmts = [ExpertFormat::Nvfp4Block16, ExpertFormat::Mxfp8Block32];
        let mut full_eng =
            HostExpertEngine::new_synthetic_with_formats(geom, &layer_fmts, 16, 2, false, false).unwrap();
        let num_nodes = full_eng.num_nodes();

        let tmp_dir = std::env::temp_dir().join(format!("xflare_test_stage15_cold_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut shard_files = Vec::new();
        for n in 0..num_nodes {
            let sh = &full_eng.exec.shards[n];
            let p = tmp_dir.join(format!("node{n}.xfw"));
            let mut f = std::fs::File::create(&p).unwrap();
            let mut ext = xfw::XfwHeaderV2Ext {
                act_up_cap: 25.0,
                inter_col_offset: sh.inter_col_offset as u32,
                inter_per_node: sh.inter_per_node as u32,
                hidden_col_offset: sh.hidden_col_offset as u32,
                hidden_per_node: sh.hidden_per_node as u32,
                ..Default::default()
            };
            let mut cur_file_off = xfw::XFW_HEADER_BYTES as u64;
            for (l, &fmt) in layer_fmts.iter().enumerate() {
                let eid0 = l * 16;
                ext.layer_formats[l] = fmt.code();
                ext.layer_expert_stride[l] = sh.stride_lut[eid0];
                ext.layer_gu_bytes[l] = sh.gu_bytes_lut[eid0];
                ext.layer_dn_bytes[l] = sh.dn_bytes_lut[eid0];
                ext.layer_file_offset[l] = cur_file_off;
                cur_file_off += (sh.stride_lut[eid0] as u64) * 16;
            }
            let total_payload = cur_file_off - (xfw::XFW_HEADER_BYTES as u64);
            let hdr = xfw::XfwHeader {
                magic: xfw::XFW_MAGIC,
                version: xfw::XFW_VERSION_V2,
                num_layers: 2,
                num_experts: 16,
                hidden: geom.hidden as u32,
                inter: geom.inter as u32,
                num_nodes: num_nodes as u32,
                node_id: n as u32,
                act_kind: 2,
                act_limit: 4.0,
                expert_stride: sh.expert_stride as u64,
                gu_bytes: sh.gate_up_bytes_per_expert as u64,
                dn_bytes: sh.down_bytes_per_expert as u64,
                payload_offset: xfw::XFW_HEADER_BYTES as u64,
                total_payload_bytes: total_payload,
            };
            xfw::write_xfw_header_v2(&mut f, &hdr, &ext).unwrap();
            let payload_slice = unsafe { std::slice::from_raw_parts(sh.buf.ptr, total_payload as usize) };
            f.write_all(payload_slice).unwrap();
            f.sync_all().unwrap();
            shard_files.push(p.to_string_lossy().to_string());
        }

        let manifest_path = tmp_dir.join("manifest.json");
        let manifest = xfw::XfwPoolManifest {
            format: "XFW2".to_string(),
            model_name: "unit-test-stage15-cold".to_string(),
            source_checkpoint: "synthetic".to_string(),
            num_layers: 2,
            num_experts: 16,
            hidden: geom.hidden,
            inter: geom.inter,
            num_nodes,
            act_kind: "situ".to_string(),
            act_limit: 4.0,
            act_up_cap: 25.0,
            expert_stride: full_eng.exec.shards[0].expert_stride,
            layer_formats: vec!["nvfp4".to_string(), "mxfp8".to_string()],
            inter_blocks_per_node: vec![],
            hidden_blocks_per_node: vec![],
            shard_files,
        };
        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

        // Scheme A + Stage 1.5:
        // - 3 GPU-hot experts [0, 1, 2] excluded from RAM
        // - 7 warm experts [3..10] loaded into RAM
        // - 6 cold-tail experts [10..16] left on NVMe!
        // - 2 spare swap slots + 4 spare cold slots -> total RAM slots/layer = 7 + 2 + 4 = 13 (< 16, warm+cold=11 < 13 non-GPU!)
        let tier_cfg = xfw::PoolTierConfig {
            vram_exclusive: true,
            hot_slots: 3,
            seed_profile_path: None,
            explicit_hot_eids: Some(vec![vec![0, 1, 2], vec![0, 1, 2]]),
            cold_tail_experts: 6,
            spare_swap_slots_per_layer: 2,
            spare_cold_slots_per_layer: 4,
            node0_reserve_bytes: 0,
        };
        let (_m, mut cold_eng) =
            HostExpertEngine::from_xfw_pool_tiered(&manifest_path, 2, false, &tier_cfg).unwrap();
        assert!(cold_eng.cold_tier.is_some());
        for l in 0..2 {
            assert_eq!(cold_eng.exec.shards[0].layer_ram_slots[l], 13);
            for e in 3..10 {
                assert!(cold_eng.is_expert_ram_resident(l, e));
            }
            for e in 10..16 {
                assert!(!cold_eng.is_expert_ram_resident(l, e));
            }
        }

        // 1. Test 2-pass CPU/NVMe overlap on Layer 0 (NVFP4) mixing warm experts [3, 5, 8] + cold experts [12, 15]!
        let num_tokens = 4;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 13 + 7) % 37) as f32 - 18.0) * 0.04);
        }
        let l0_routes = vec![
            CpuRoute { expert_id: 3, token_id: 0, flags: 0, weight: 0.45 },
            CpuRoute { expert_id: 12, token_id: 0, flags: 0, weight: 0.55 },
            CpuRoute { expert_id: 5, token_id: 1, flags: 0, weight: 0.35 },
            CpuRoute { expert_id: 15, token_id: 1, flags: 0, weight: 0.65 },
            CpuRoute { expert_id: 8, token_id: 2, flags: 0, weight: 0.50 },
            CpuRoute { expert_id: 12, token_id: 2, flags: 0, weight: 0.50 },
        ];
        let active_mask = [0b0111u64, 0, 0, 0];
        let mut f32_full = vec![0.0f32; num_tokens * geom.hidden];
        let mut f32_cold = vec![0.0f32; num_tokens * geom.hidden];
        let mut bf16_full = vec![0xFFFFu16; num_tokens * geom.hidden];
        let mut bf16_cold = vec![0xFFFFu16; num_tokens * geom.hidden];

        // Kick off L+1 lookahead for Layer 1 cold expert `14` before running Layer 0!
        cold_eng.submit_cold_lookahead(1, &[14], &[0u64; 8]);
        full_eng.forward_bf16_direct(
            num_tokens,
            active_mask,
            &x_bf16,
            &l0_routes,
            &mut f32_full,
            bf16_full.as_mut_ptr(),
        );
        cold_eng.forward_bf16_tiered_direct(
            num_tokens,
            active_mask,
            &x_bf16,
            &l0_routes,
            &[0u64; 8],
            &mut f32_cold,
            bf16_cold.as_mut_ptr(),
        );
        assert!(cold_eng.is_expert_ram_resident(0, 12));
        assert!(cold_eng.is_expert_ram_resident(0, 15));
        // Lookahead for Layer 1 expert `14` was completed automatically!
        assert!(cold_eng.is_expert_ram_resident(1, 14));
        // Inactive token 3 must be zeroed identically!
        for c in 0..geom.hidden {
            assert_eq!(bf16_cold[3 * geom.hidden + c], 0);
        }
        let mut num_sq = 0.0f64;
        let mut den_sq = 0.0f64;
        for i in 0..(3 * geom.hidden) {
            let a = f32::from_bits((bf16_full[i] as u32) << 16) as f64;
            let b = f32::from_bits((bf16_cold[i] as u32) << 16) as f64;
            num_sq += (a - b) * (a - b);
            den_sq += a * a;
        }
        let rel_l2_l0 = (num_sq / den_sq.max(1e-30)).sqrt();
        assert!(rel_l2_l0 < 1e-3, "Layer 0 2-pass cold-tier BF16 rel_l2 too high: {rel_l2_l0}");

        // 2. Test full-layer overflow on Layer 1 (MXFP8): route ALL 13 non-GPU experts [3..16] in 1 batch
        // (13 unique experts > 9 warm+cold RAM slots -> forces Pass 1 + sub-batched overflow Pass 2!)
        let mut l1_routes = Vec::new();
        for e in 3..16 {
            l1_routes.push(CpuRoute {
                expert_id: (16 + e) as u16,
                token_id: ((e - 3) % num_tokens) as u8,
                flags: 0,
                weight: 0.125,
            });
        }
        let mut out_l1_full = vec![0.0f32; num_tokens * geom.hidden];
        let mut out_l1_cold = vec![0.0f32; num_tokens * geom.hidden];
        full_eng.forward_bf16(num_tokens, &x_bf16, &l1_routes, &mut out_l1_full);
        cold_eng.forward_bf16(num_tokens, &x_bf16, &l1_routes, &mut out_l1_cold);
        let mut n2 = 0.0f64;
        let mut d2 = 0.0f64;
        for (a, b) in out_l1_full.iter().zip(out_l1_cold.iter()) {
            let da = (*a as f64) - (*b as f64);
            n2 += da * da;
            d2 += (*a as f64) * (*a as f64);
        }
        let rel_l2_l1 = (n2 / d2.max(1e-30)).sqrt();
        assert!(rel_l2_l1 < 1e-6, "Layer 1 overflow cold-tier FP32 rel_l2 too high: {rel_l2_l1}");
        // Verify swap slots were NEVER touched by cold-tier evictions!
        assert_eq!(cold_eng.tier_plan.as_ref().unwrap().free_swap_slots[0].len(), 2);
        assert_eq!(cold_eng.tier_plan.as_ref().unwrap().free_swap_slots[1].len(), 2);

        // 3. Test `stage_b12x_tile` when tile includes evicted/NVMe cold experts on Layer 0 & Layer 1!
        let max_tile_bytes =
            stage::StageSlabLayout::for_format(geom, ExpertFormat::Mxfp8Block32, stage::STAGE_TILE_EXPERTS).slab_bytes;
        let mut slab_full = vec![0u8; max_tile_bytes + 64];
        let mut slab_cold = vec![0u8; max_tile_bytes + 64];
        let p_full = unsafe { slab_full.as_mut_ptr().add((64 - ((slab_full.as_ptr() as usize) & 63)) & 63) };
        let p_cold = unsafe { slab_cold.as_mut_ptr().add((64 - ((slab_cold.as_ptr() as usize) & 63)) & 63) };
        let tile_l1 = [16 + 3, 16 + 7, 16 + 11, 16 + 13, 16 + 15];
        full_eng.stage_b12x_tile(&tile_l1, p_full);
        cold_eng.stage_b12x_tile(&tile_l1, p_cold);
        let s_full = unsafe { std::slice::from_raw_parts(p_full, max_tile_bytes) };
        let s_cold = unsafe { std::slice::from_raw_parts(p_cold, max_tile_bytes) };
        assert_eq!(s_full, s_cold, "Cold-tier stage_b12x_tile slab mismatch!");

        let ct = cold_eng.cold_tier.as_ref().unwrap();
        println!(
            "Stage 1.5 Cold-Tier io_uring test passed: O_DIRECT={} fetches={} evictions={} overlap_calls={} lookahead={} rel_l2_l0={:.2e} rel_l2_l1={:.2e}",
            ct.direct_io_enabled,
            ct.total_fetches,
            ct.total_evictions,
            ct.decode_overlap_calls,
            ct.lookahead_prefetches,
            rel_l2_l0,
            rel_l2_l1,
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_mxfp8_vbmi_exhaustive_65536() {
        let mut raw = [0u8; 32];
        let mut ref_bf16 = [0u16; 32];
        let mut got_bf16 = [0u16; 32];
        unsafe {
            let t_lo = _mm512_load_si512(MXFP8_VBMI_ADJ.0.as_ptr() as *const __m512i);
            let t_hi = _mm512_load_si512(MXFP8_VBMI_ADJ.0.as_ptr().add(64) as *const __m512i);
            let one512 = _mm512_set1_epi16(1);
            let zero512 = _mm512_setzero_si512();
            let sign_8000 = _mm512_set1_epi16(-32768i16);
            for s in 0..=254u8 {
                for chunk in 0..8usize {
                    for k in 0..32usize {
                        raw[k] = (chunk * 32 + k) as u8;
                    }
                    unpack_mxfp8_32_to_bf16(raw.as_ptr(), s, ref_bf16.as_mut_ptr());
                    let v = unpack_mxfp8_32_fast(raw.as_ptr(), s, t_lo, t_hi, one512, zero512, sign_8000);
                    _mm512_storeu_si512(got_bf16.as_mut_ptr() as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(v));
                    for k in 0..32usize {
                        let a = f32::from_bits((ref_bf16[k] as u32) << 16);
                        let b = f32::from_bits((got_bf16[k] as u32) << 16);
                        // Both FTZ subnormals < 2^-126 to 0; check exact equality for normal BF16 & 0/NaN
                        if ref_bf16[k] != got_bf16[k] {
                            assert!(
                                a.abs() < 2.0f32.powi(-125) && b.abs() < 2.0f32.powi(-125),
                                "Mismatch at scale={} raw=0x{:02x}: ref=0x{:04x} ({}) got=0x{:04x} ({})",
                                s,
                                raw[k],
                                ref_bf16[k],
                                a,
                                got_bf16[k],
                                b
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_multifmt_8numa_decode_bw() {
        let geom = MoeGeometry {
            hidden: 4608,
            inter: 2304,
            num_experts: 64,
            act: GatedAct::SiTU { gate_cap: 4.0, up_cap: 25.0 },
        };
        let fmts = [ExpertFormat::Nvfp4Block16, ExpertFormat::Mxfp8Block32];
        let num_tokens = 10usize;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 13 + 7) % 37) as f32 - 18.0) * 0.04);
        }
        // Build realistic decode batch: 30 unique experts across 45 routes (mix of M=1, M=2, M=3, M=4)
        let build_routes = |layer_off: u16| -> Vec<CpuRoute> {
            let mut r = Vec::with_capacity(45);
            for idx in 0..45usize {
                let e = (idx % 30) * 2; // 30 distinct experts (15 with M=2, 15 with M=1)
                r.push(CpuRoute {
                    expert_id: layer_off + e as u16,
                    token_id: (idx % num_tokens) as u8,
                    flags: 0,
                    weight: 0.11,
                });
            }
            r
        };
        let r_nv = build_routes(0);
        let r_m8 = build_routes(64);
        let active_mask = [(1u64 << num_tokens) - 1, 0, 0, 0];

        for lanes in [8usize, 12, 14, 16] {
            let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 64, lanes, false, false).unwrap();
            let mut out_f32 = vec![0.0f32; num_tokens * geom.hidden];
            let mut out_bf16 = vec![0u16; num_tokens * geom.hidden];
            for _ in 0..8 {
                eng.forward_bf16_direct(num_tokens, active_mask, &x_bf16, &r_nv, &mut out_f32, out_bf16.as_mut_ptr());
                eng.forward_bf16_direct(num_tokens, active_mask, &x_bf16, &r_m8, &mut out_f32, out_bf16.as_mut_ptr());
            }
            let mut nv_us = Vec::with_capacity(60);
            let mut m8_us = Vec::with_capacity(60);
            for it in 0..60 {
                // Shift expert IDs slightly each iter to defeat L3 cache (force cold DDR5 reads!)
                let shift = ((it * 7) % 34) as u16;
                let rn: Vec<CpuRoute> = r_nv.iter().map(|c| CpuRoute { expert_id: (c.expert_id + shift) % 64, ..*c }).collect();
                let t0 = std::time::Instant::now();
                eng.forward_bf16_direct(num_tokens, active_mask, &x_bf16, &rn, &mut out_f32, out_bf16.as_mut_ptr());
                nv_us.push(t0.elapsed().as_secs_f64() * 1e6);

                let rm: Vec<CpuRoute> = r_m8.iter().map(|c| CpuRoute { expert_id: 64 + ((c.expert_id - 64 + shift) % 64), ..*c }).collect();
                let t1 = std::time::Instant::now();
                eng.forward_bf16_direct(num_tokens, active_mask, &x_bf16, &rm, &mut out_f32, out_bf16.as_mut_ptr());
                m8_us.push(t1.elapsed().as_secs_f64() * 1e6);
            }
            nv_us.sort_by(|a, b| a.total_cmp(b));
            m8_us.sort_by(|a, b| a.total_cmp(b));
            let nv_p50 = nv_us[30];
            let m8_p50 = m8_us[30];
            let nv_bytes = 30.0 * (2304.0 * 5184.0 + 4608.0 * 1296.0);
            let m8_bytes = 30.0 * (2304.0 * 9504.0 + 4608.0 * 2376.0);
            let step_48l_ms = (40.0 * nv_p50 + 8.0 * m8_p50) / 1000.0;
            println!(
                "[BENCH 30E/45R] lanes={:2} ({:3} thr) | NVFP4 p50={:6.1} us ({:5.1} GB/s) | MXFP8 p50={:6.1} us ({:5.1} GB/s) | 40*NV+8*MX={:5.2} ms",
                lanes,
                lanes * eng.num_nodes(),
                nv_p50,
                (nv_bytes / 1e9) / (nv_p50 * 1e-6),
                m8_p50,
                (m8_bytes / 1e9) / (m8_p50 * 1e-6),
                step_48l_ms
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_mxfp4_8numa_smt_sweep() {
        let geom = MoeGeometry {
            hidden: 5120,
            inter: 2304,
            num_experts: 256,
            act: GatedAct::SwiGlu,
        };
        let fmts = [ExpertFormat::Mxfp4Block32];
        let num_tokens = 16usize;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 17 + 11) % 41) as f32 - 20.0) * 0.03);
        }
        // Scenarios: (name, n_uniq, m_per_expert, cold_rotate)
        let scenarios: [(&str, usize, usize, bool); 5] = [
            ("c1_cold_8E_M1", 8, 1, true),
            ("c1_l3hot_8E_M1", 8, 1, false),
            ("c2_cold_10E_M2", 10, 2, true),
            ("c4_cold_16E_M2", 16, 2, true),
            ("c4_heavy_10E_M4", 10, 4, true),
        ];
        let expert_bytes = 2304.0 * (5120.0 + 320.0) + 5120.0 * (1152.0 + 72.0);
        for lanes in [8usize, 10, 12, 14, 16] {
            let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 256, lanes, false, false).unwrap();
            let mut out_f32 = vec![0.0f32; num_tokens * geom.hidden];
            let mut out_bf16 = vec![0u16; num_tokens * geom.hidden];
            let mut line = format!("[MXFP4 lanes={:2} ({:3} thr)]", lanes, lanes * eng.num_nodes());
            for &(sname, n_uniq, m_each, rotate) in &scenarios {
                let active_t = (n_uniq * m_each).min(num_tokens).max(m_each);
                let active_mask = [(1u64 << active_t) - 1, 0, 0, 0];
                let make_routes = |shift: usize| -> Vec<CpuRoute> {
                    let mut v = Vec::with_capacity(n_uniq * m_each);
                    for e in 0..n_uniq {
                        let eid = ((e * 3 + shift) % 256) as u16;
                        for k in 0..m_each {
                            v.push(CpuRoute {
                                expert_id: eid,
                                token_id: ((e + k) % active_t) as u8,
                                flags: if rotate { 0 } else { 1 },
                                weight: 0.16,
                            });
                        }
                    }
                    v
                };
                for w in 0..10 {
                    let r = make_routes(if rotate { w * 19 } else { 0 });
                    eng.forward_bf16_direct(active_t, active_mask, &x_bf16, &r, &mut out_f32, out_bf16.as_mut_ptr());
                }
                let mut samples = Vec::with_capacity(80);
                for it in 0..80 {
                    let r = make_routes(if rotate { (it + 10) * 19 } else { 0 });
                    let t0 = std::time::Instant::now();
                    eng.forward_bf16_direct(active_t, active_mask, &x_bf16, &r, &mut out_f32, out_bf16.as_mut_ptr());
                    samples.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                samples.sort_by(|a, b| a.total_cmp(b));
                let p50 = samples[40];
                let p95 = samples[76];
                let bw = ((n_uniq as f64) * expert_bytes / 1e9) / (p50 * 1e-6);
                line.push_str(&format!(" | {}={:5.1}us(p95={:5.1},{:3.0}GB/s)", sname, p50, p95, bw));
            }
            println!("{line}");
        }
    }

    #[test]
    fn test_idle_park_wake_and_shutdown() {
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        let mut engine = HostExpertEngine::new_synthetic(geom, 8, 4, false, false).unwrap();

        let expected_sleeping = (engine.exec.num_nodes * engine.exec.lanes_per_node - 1) as u32;
        let deadline = Instant::now() + Duration::from_millis(1200);
        while engine.exec.sleeping_workers.0.load(Ordering::Acquire) < expected_sleeping
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            engine.exec.sleeping_workers.0.load(Ordering::Acquire),
            expected_sleeping
        );

        engine.empty_ping();

        let num_tokens = 4usize;
        let h_blks = geom.hidden / 32;
        let mut x_mxfp8 = vec![0u8; num_tokens * geom.hidden];
        let x_scales = vec![125u8; num_tokens * h_blks];
        let mut rng: u64 = 0x0BAD_F00D_DEAD_BEEF;
        for b in x_mxfp8.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = ((rng >> 32) as u8) & 0xBF;
        }
        let routes = vec![
            CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 1.0 },
            CpuRoute { expert_id: 1, token_id: 1, flags: 0, weight: 1.0 },
            CpuRoute { expert_id: 2, token_id: 2, flags: 0, weight: 1.0 },
            CpuRoute { expert_id: 3, token_id: 3, flags: 0, weight: 1.0 },
        ];

        let ref_out = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes, num_tokens);
        let mut simd_out = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut simd_out);
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for (&a, &b) in ref_out.iter().zip(simd_out.iter()) {
            let d = (a - b) as f64;
            sum_sq_err += d * d;
            sum_sq_ref += (a as f64) * (a as f64);
        }
        let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
        assert!(rel_l2 < 1e-5, "idle wake parity failed: rel_l2={rel_l2}");

        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            let v = ((i % 29) as f32 - 14.0) * 0.0625;
            *w = f32_to_bf16(v);
        }
        let mut out_bf16 = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_bf16);
        assert!(out_bf16.iter().all(|v| v.is_finite()));

        drop(engine);
    }

    #[test]
    fn test_b12x_nvfp4_avx512_and_repack_roundtrip() {
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::SwiGlu,
        };
        let layer_fmts = [ExpertFormat::Nvfp4B12xBlock16];
        let mut engine = HostExpertEngine::new_synthetic_with_formats(geom, &layer_fmts, 8, 2, false, false).unwrap();

        // 1. Verify AVX-512 kernel vs scalar ref with distinct scale_gu != scale_up across M=1, M=2, M=4, M=5!
        let num_tokens = 5usize;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            let v = (((i * 17 + 3) % 41) as f32 - 20.0) * 0.04;
            *w = f32_to_bf16(v);
        }
        let routes = vec![
            // Expert 0: M=1 (hits M<=3 R=4 path)
            CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.7 },
            // Expert 1: M=2 (hits M<=3 R=4 path)
            CpuRoute { expert_id: 1, token_id: 0, flags: 0, weight: 0.4 },
            CpuRoute { expert_id: 1, token_id: 1, flags: 0, weight: 0.6 },
            // Expert 2: M=4 (hits M<=4 R=2 path with _mm_setr_ps(scale_g, scale_g, scale_u, scale_u)!)
            CpuRoute { expert_id: 2, token_id: 0, flags: 0, weight: 0.2 },
            CpuRoute { expert_id: 2, token_id: 1, flags: 0, weight: 0.3 },
            CpuRoute { expert_id: 2, token_id: 2, flags: 0, weight: 0.4 },
            CpuRoute { expert_id: 2, token_id: 3, flags: 0, weight: 0.5 },
            // Expert 3: M=5 (hits M>4 scalar tail path!)
            CpuRoute { expert_id: 3, token_id: 0, flags: 0, weight: 0.15 },
            CpuRoute { expert_id: 3, token_id: 1, flags: 0, weight: 0.25 },
            CpuRoute { expert_id: 3, token_id: 2, flags: 0, weight: 0.35 },
            CpuRoute { expert_id: 3, token_id: 3, flags: 0, weight: 0.45 },
            CpuRoute { expert_id: 3, token_id: 4, flags: 0, weight: 0.55 },
        ];
        let ref_out = engine.forward_bf16_scalar_ref(&x_bf16, &routes, num_tokens);
        let mut simd_out = vec![0.0f32; num_tokens * geom.hidden];
        engine.forward_bf16(num_tokens, &x_bf16, &routes, &mut simd_out);
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&a, &b) in ref_out.iter().zip(simd_out.iter()) {
            let d = (a - b) as f64;
            sq_err += d * d;
            sq_ref += (a as f64) * (a as f64);
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
        assert!(rel_l2 < 1e-4, "Nvfp4B12xBlock16 AVX-512 parity failed: rel_l2={rel_l2}");

        // 2. Verify bit-exact repack (with 128x4 scale swizzle + [up, gate] ordering) <-> unpack round-trip!
        let layout = stage::StageSlabLayout::for_format(geom, ExpertFormat::Nvfp4B12xBlock16, 2);
        let mut slab = vec![0u8; layout.slab_bytes + 64];
        let align_off = (64 - (slab.as_ptr() as usize % 64)) % 64;
        let slab_ptr = unsafe { slab.as_mut_ptr().add(align_off) };
        let test_eid = 3usize;
        let slot = 1usize;

        for node in 0..engine.exec.num_nodes {
            unsafe {
                stage::repack_expert_node_to_b12x(
                    &engine.exec.shards[node],
                    geom,
                    &layout,
                    node,
                    test_eid,
                    slot,
                    slab_ptr,
                );
            }
        }

        // Verify g1 = [scale_up, scale_gu] and g2 = [scale_dn]
        let meta0 = unsafe { engine.exec.shards[0].nvfp4_meta(test_eid) };
        assert_ne!(meta0.scale_gu, meta0.effective_scale_up(), "test requires distinct gate/up scales");
        unsafe {
            let g1 = (slab_ptr.add(layout.g1_off) as *const f32).add(slot * 2);
            let g2 = (slab_ptr.add(layout.g2_off) as *const f32).add(slot);
            assert_eq!(*g1, meta0.effective_scale_up());
            assert_eq!(*g1.add(1), meta0.scale_gu);
            assert_eq!(*g2, meta0.scale_dn);
        }

        // Verify exact inverse unpack into another expert slot matches original shard bytes bit-for-bit!
        let dst_eid = 7usize;
        for node in 0..engine.exec.num_nodes {
            let sh = &engine.exec.shards[node];
            let orig_off = sh.slot_byte_off[test_eid].load(Ordering::Relaxed);
            let dst_off = sh.slot_byte_off[dst_eid].load(Ordering::Relaxed);
            let exp_bytes = sh.total_expert_bytes(test_eid);
            unsafe {
                stage::unpack_expert_node_range_from_slab(
                    sh,
                    geom,
                    ExpertFormat::Nvfp4B12xBlock16,
                    2,
                    slot,
                    slab_ptr as *const u8,
                    dst_off,
                    0,
                    sh.inter_per_node,
                    0,
                    sh.hidden_per_node,
                );
                // Meta: scale_gu, scale_dn, scale_up must match exactly; payload bytes after meta must match bit-for-bit!
                let dst_meta = sh.nvfp4_meta(dst_eid);
                assert_eq!(dst_meta.scale_gu, meta0.scale_gu);
                assert_eq!(dst_meta.scale_dn, meta0.scale_dn);
                assert_eq!(dst_meta.effective_scale_up(), meta0.effective_scale_up());
                let meta_b = ExpertFormat::Nvfp4B12xBlock16.meta_bytes();
                let orig_payload = std::slice::from_raw_parts(sh.buf.ptr.add(orig_off + meta_b), exp_bytes - meta_b);
                let dst_payload = std::slice::from_raw_parts(sh.buf.ptr.add(dst_off + meta_b), exp_bytes - meta_b);
                assert_eq!(orig_payload, dst_payload, "node {node} unpack payload mismatch");
            }
        }
        drop(engine);
    }

    #[test]
    #[ignore]
    fn bench_glm53_nvfp4_8numa_tuning() {
        let geom = MoeGeometry {
            hidden: 6144,
            inter: 2048,
            num_experts: 256,
            act: GatedAct::SwiGlu,
        };
        let fmts = [ExpertFormat::Nvfp4B12xBlock16];
        let num_tokens = 5usize;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 19 + 7) % 41) as f32 - 20.0) * 0.03);
        }
        // Realistic GLM-5.3 decode miss profiles (cold DDR5 rotation across 256 experts = 5.2 GB >> 256 MiB L3!):
        //   1. typical_16E_22R: 11x M=1 + 4x M=2 + 1x M=3 (22 routes, 16 unique)
        //   2. heavy_16E_30R:   8x M=1 + 4x M=2 + 2x M=3 + 2x M=4 (30 routes, 16 unique)
        //   3. pure_m1_16E:     16x M=1 (16 routes, 16 unique)
        //   4. pure_m2_14E:     14x M=2 (28 routes, 14 unique)
        //   5. pure_m4_10E:     10x M=4 (40 routes, 10 unique)
        let build_mix = |kind: usize, shift: usize| -> Vec<CpuRoute> {
            let mut v = Vec::with_capacity(40);
            let spec: &[(usize, usize)] = match kind {
                0 => &[(11, 1), (4, 2), (1, 3)],
                1 => &[(8, 1), (4, 2), (2, 3), (2, 4)],
                2 => &[(16, 1)],
                3 => &[(14, 2)],
                _ => &[(10, 4)],
            };
            let mut e_idx = 0usize;
            for &(cnt, m) in spec {
                for _ in 0..cnt {
                    let eid = ((e_idx * 5 + shift) % 256) as u16;
                    for k in 0..m {
                        v.push(CpuRoute {
                            expert_id: eid,
                            token_id: ((e_idx + k) % num_tokens) as u8,
                            flags: 0,
                            weight: 0.125,
                        });
                    }
                    e_idx += 1;
                }
            }
            v
        };
        let names = ["typ_16E_22R", "hvy_16E_30R", "m1_16E", "m2_14E", "m4_10E"];
        let uniqs = [16.0f64, 16.0, 16.0, 14.0, 10.0];
        let expert_bytes = 2048.0 * 6912.0 + 6144.0 * 1152.0; // 21,233,664 B (~20.25 MiB)
        let active_mask = [(1u64 << num_tokens) - 1, 0, 0, 0];

        let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 256, 16, false, false).unwrap();
        let mut out_f32 = vec![0.0f32; num_tokens * geom.hidden];
        let mut out_bf16 = vec![0u16; num_tokens * geom.hidden];
        for kind in 0..names.len() {
            for w in 0..10 {
                let r = build_mix(kind, w * 29);
                eng.forward_bf16_direct(num_tokens, active_mask, &x_bf16, &r, &mut out_f32, out_bf16.as_mut_ptr());
            }
            let mut samples = Vec::with_capacity(80);
            for it in 0..80 {
                let r = build_mix(kind, (it + 10) * 29);
                let t0 = std::time::Instant::now();
                eng.forward_bf16_direct(num_tokens, active_mask, &x_bf16, &r, &mut out_f32, out_bf16.as_mut_ptr());
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            let p50 = samples[40];
            let p95 = samples[76];
            let avg: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
            let bw = (uniqs[kind] * expert_bytes / 1e9) / (p50 * 1e-6);
            println!(
                "[GLM53-NVFP4 lanes=16] {:12} | avg={:6.1}us p50={:6.1}us p95={:6.1}us | {:5.1} GB/s",
                names[kind], avg, p50, p95, bw
            );
        }
        drop(eng);
    }

    #[test]
    #[ignore]
    fn bench_glm54_nvfp4_batch_prefill() {
        let geom = MoeGeometry {
            hidden: 6144,
            inter: 2048,
            num_experts: 256,
            act: GatedAct::SwiGlu,
        };
        for &fmt in &[ExpertFormat::Nvfp4B12xBlock16, ExpertFormat::Mxfp4Block32] {
        let fmts = [fmt];
        for &lanes in &[8usize, 14usize, 16usize] {
            let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 256, lanes, false, false).unwrap();
            for &t_real in &[256usize, 512, 723, 1024, 1536, 2048] {
                let top_k = 8usize;
                let mut x_bf16 = vec![0u16; t_real * geom.hidden];
                for (i, w) in x_bf16.iter_mut().enumerate() {
                    *w = f32_to_bf16((((i * 19 + 7) % 41) as f32 - 20.0) * 0.03);
                }
                // Realistic ~90% cold routes (240 cold experts, Zipf-ish distribution)
                let mut miss_ids = vec![-1i32; t_real * top_k];
                let mut weights = vec![0.0f32; t_real * top_k];
                let mut rng = 0x9e37_79b9_7f4a_7c15u64;
                for tok in 0..t_real {
                    for k in 0..top_k {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        let u = (rng & 0xFFFF) as f64 / 65536.0;
                        // ~10% hot hit (-1), ~90% cold distributed with Zipf skew across 240 experts
                        if (rng >> 16) % 10 == 0 {
                            continue;
                        }
                        let eid = ((u * u * 240.0) as usize).min(239) + 16;
                        miss_ids[tok * top_k + k] = eid as i32;
                        weights[tok * top_k + k] = 0.125;
                    }
                }
                let mut out_f32 = vec![0.0f32; t_real * geom.hidden];
                let mut out_bf16 = vec![0u16; t_real * geom.hidden];
                // Warmup 1 call
                let (nr, nw) = eng.forward_bf16_batch_prefill(0, t_real, top_k, &x_bf16, &miss_ids, &weights, &mut out_f32, &mut out_bf16);
                let iters = if t_real <= 1024 { 5 } else { 3 };
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    eng.forward_bf16_batch_prefill(0, t_real, top_k, &x_bf16, &miss_ids, &weights, &mut out_f32, &mut out_bf16);
                }
                let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let tot_103_s = avg_ms * 103.0 / 1000.0;
                let flops_per_layer = (nr as f64) * 3.0 * (geom.hidden as f64) * (geom.inter as f64) * 2.0;
                let tflops = flops_per_layer / (avg_ms * 1e-3) / 1e12;
                println!(
                    "[GLM54-BP {:?} lanes={lanes:2}] T={t_real:4} routes={nr:5} waves={nw} | {avg_ms:6.2} ms/L | 103L={tot_103_s:5.2}s | {tflops:5.2} TFLOPs",
                    fmt
                );
            }
            drop(eng);
        }
        }
    }

    #[test]
    fn test_smt_phys_only_prestash_and_m1_downshift_parity() {
        let topo = NumaTopology::detect();
        let phys = detect_phys_cores_on_node(&topo.node_cpus[0]);
        let max_node_cpus = topo.node_cpus.iter().map(|c| c.len()).min().unwrap_or(phys);
        let lanes = if max_node_cpus > phys {
            (phys + 2).min(max_node_cpus).min(14)
        } else {
            phys.max(2)
        };
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        let fmts = [ExpertFormat::Mxfp4Block32];
        unsafe {
            std::env::set_var("XFLARE_M1_PHYS_ONLY", "1");
            std::env::set_var("XFLARE_PRESTASH_PHYS_ONLY", "1");
        }
        let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 8, lanes, false, false).unwrap();
        unsafe {
            std::env::remove_var("XFLARE_M1_PHYS_ONLY");
            std::env::remove_var("XFLARE_PRESTASH_PHYS_ONLY");
        }

        // 1. Verify phys-only PrestashL3 completes cleanly without deadlock and reports completed_cnt.
        let door = AtomicU64::new(7);
        let (aborted, completed) = eng.prestash_l3_interruptible(&[0, 1, 2, 3], &door, 7);
        assert!(!aborted);
        assert_eq!(completed, 4);

        // 2. Verify M=1 downshift (`max_r == n_groups`) and M>=2 full-SMT (`max_r > n_groups`) both match scalar ref.
        let num_tokens = 6usize;
        let mut x_bf16 = vec![0u16; num_tokens * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 11 + 3) % 37) as f32 - 18.0) * 0.04);
        }
        let routes_m1 = vec![
            CpuRoute { expert_id: 0, token_id: 0, flags: 1, weight: 0.4 },
            CpuRoute { expert_id: 1, token_id: 1, flags: 0, weight: 0.3 },
            CpuRoute { expert_id: 2, token_id: 2, flags: 1, weight: 0.25 },
            CpuRoute { expert_id: 3, token_id: 3, flags: 0, weight: 0.35 },
        ];
        let routes_m2 = vec![
            CpuRoute { expert_id: 0, token_id: 0, flags: 1, weight: 0.4 },
            CpuRoute { expert_id: 0, token_id: 1, flags: 1, weight: 0.3 },
            CpuRoute { expert_id: 2, token_id: 2, flags: 0, weight: 0.25 },
            CpuRoute { expert_id: 2, token_id: 3, flags: 0, weight: 0.35 },
            CpuRoute { expert_id: 4, token_id: 4, flags: 0, weight: 0.2 },
            CpuRoute { expert_id: 4, token_id: 5, flags: 0, weight: 0.15 },
        ];
        for routes in [&routes_m1, &routes_m2] {
            let ref_out = eng.forward_bf16_scalar_ref(&x_bf16, routes, num_tokens);
            let mut simd_out = vec![0.0f32; num_tokens * geom.hidden];
            eng.forward_bf16(num_tokens, &x_bf16, routes, &mut simd_out);
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&a, &b) in ref_out.iter().zip(simd_out.iter()) {
                let d = (a - b) as f64;
                err += d * d;
                norm += (a as f64) * (a as f64);
            }
            let rel = (err / norm.max(1e-30)).sqrt();
            assert!(rel < 1e-5, "SMT/M1 parity failed: rel_l2={rel}");
        }
        drop(eng);
    }

    #[test]
    fn test_pack_job_cold_io_bit_and_lanes_clamping() {
        // C5: Verify 47-bit `seq` + 1-bit `cold_io_pass1` + 8-bit `job_lanes` + 8-bit `kind` roundtrip
        for &cold_io in &[false, true] {
            for &lanes in &[1usize, 8, 16, 64, MAX_LANES_PER_NODE] {
                for &seq in &[1u64, 42, (1u64 << 46) - 1] {
                    let p = pack_job(seq, lanes, TaskKind::MoeForward, cold_io);
                    let (u_seq, u_lanes, u_kind, u_cold_io) = unpack_job(p);
                    assert_eq!(u_seq, seq);
                    assert_eq!(u_lanes, lanes);
                    assert_eq!(u_kind, TaskKind::MoeForward as u32);
                    assert_eq!(u_cold_io, cold_io);
                }
            }
        }

        // C3: Verify `lanes_per_node > 128` clamping and `compute_max_lanes_per_node` never exceeds `MAX_LANES_PER_NODE` (128)
        assert_eq!(clamp_lanes_per_node(0), 1);
        assert_eq!(clamp_lanes_per_node(16), 16);
        assert_eq!(clamp_lanes_per_node(128), 128);
        assert_eq!(clamp_lanes_per_node(256), MAX_LANES_PER_NODE);
        assert_eq!(compute_max_lanes_per_node(200, 300, 256), MAX_LANES_PER_NODE);
        assert_eq!(compute_max_lanes_per_node(200, 0, 256), MAX_LANES_PER_NODE);
        assert_eq!(compute_max_lanes_per_node(16, 32, 24), 24);
        assert_eq!(compute_max_lanes_per_node(16, 32, 8), 16);

        // Verify `HostExpertEngine::from_shards` clamps `lanes_per_node > 128` and `set_active_lanes_per_node` clamps cleanly
        let geom = MoeGeometry {
            hidden: 256,
            inter: 256,
            num_experts: 4,
            act: GatedAct::SwiGlu,
        };
        let mut eng = HostExpertEngine::new_synthetic(geom, 4, 300, false, false).unwrap();
        assert_eq!(eng.lanes_per_node(), MAX_LANES_PER_NODE);
        assert!(eng.max_lanes_per_node() <= MAX_LANES_PER_NODE);
        assert_eq!(eng.set_active_lanes_per_node(0), 1);
        assert_eq!(eng.active_lanes_per_node(), 1);
        assert_eq!(eng.set_active_lanes_per_node(999), eng.max_lanes_per_node());
        assert_eq!(eng.set_active_lanes_per_node(4), 4);
        eng.empty_ping();
        drop(eng);
    }

    #[test]
    fn test_physical_numa_mask_mapping_socket1_isolated() {
        // H7: Socket-1 isolated runs (`XFLARE_NUMA_NODE=4-7`) MUST bind to Socket 1 (`0xE0` / `0xF0`), never Socket 0!
        assert_eq!(build_phys_numa_mask(&[4, 5, 6, 7], false), 0xF0);
        assert_eq!(build_phys_numa_mask(&[4, 5, 6, 7], true), 0xE0);
        assert_eq!(build_phys_numa_mask(&[0, 1, 2, 3], false), 0x0F);
        assert_eq!(build_phys_numa_mask(&[0, 1, 2, 3], true), 0x0E);
        assert_eq!(build_phys_numa_mask(&[0, 1, 2, 3, 4, 5, 6, 7], true), 0xFE);
        assert_eq!(build_phys_numa_mask(&[4, 5], true), 0x30);
        assert_eq!(build_phys_numa_mask(&[4], true), 0x10);

        // Primary spill masks on Socket 1 `[4, 5, 6, 7]` (primary = node 4 -> spill = `0xE0`)
        let (spill_s1, s_loc_s1, sib_s1, rem_s1) =
            compute_primary_numa_spill_masks(4, &[4, 5, 6, 7]).unwrap();
        assert_eq!(spill_s1, 0xE0);
        assert_eq!(s_loc_s1, 0);
        assert_eq!(sib_s1, None);
        assert_eq!(rem_s1, 0xE0);
        assert!(compute_primary_numa_spill_masks(0, &[4, 5, 6, 7]).is_none());

        // Primary spill masks on full 8-NUMA `[0..=7]` (primary = node 0 -> same-socket `0x0E`, remote `0xF0`)
        let (spill_all, s_loc_all, sib_all, rem_all) =
            compute_primary_numa_spill_masks(0, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(spill_all, 0xFE);
        assert_eq!(s_loc_all, 0x0E);
        assert_eq!(sib_all, Some(1));
        assert_eq!(rem_all, 0xF0);
    }

    #[test]
    fn test_w11_mxfp4_inlane_zmm_0ulp_parity() {
        if !std::arch::is_x86_feature_detected!("avx512vbmi")
            || !std::arch::is_x86_feature_detected!("avx512bf16")
        {
            return;
        }
        unsafe {
            let shift_tbl = _mm512_set1_epi64(0x0b0b_0707_0303_3f3f_i64);
            let sel_tbl = _mm512_set1_epi16(0x0100);
            let mask1e = _mm512_set1_epi8(0x1E);

            let legacy_qperm = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
            let legacy_shift = _mm512_load_si512(VBMI_SHIFT.0.as_ptr() as *const __m512i);
            let legacy_sel = _mm512_load_si512(VBMI_SELECT.0.as_ptr() as *const __m512i);
            let legacy_m1e = _mm512_set1_epi8(0x1E);

            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            for scale in 0u8..=255u8 {
                let mut blk = [0u8; 16];
                for b in &mut blk {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    *b = (state & 0xFF) as u8;
                }
                let got = unpack_mxfp4_32_vbmi(blk.as_ptr(), scale, shift_tbl, sel_tbl, mask1e);
                let raw = _mm512_castsi128_si512(_mm_loadu_si128(blk.as_ptr() as *const __m128i));
                let v = _mm512_permutexvar_epi64(legacy_qperm, raw);
                let sh = _mm512_multishift_epi64_epi8(legacy_shift, v);
                let idx = _mm512_ternarylogic_epi32(sh, legacy_m1e, legacy_sel, 0xEA);
                let lut = _mm512_castsi256_si512(
                    _mm256_load_si256(MXFP4_LUT.tbl[scale as usize].as_ptr() as *const __m256i),
                );
                let exp = _mm512_permutexvar_epi8(idx, lut);

                let mut got_u16 = [0u16; 32];
                let mut exp_u16 = [0u16; 32];
                _mm512_storeu_si512(
                    got_u16.as_mut_ptr() as *mut __m512i,
                    std::mem::transmute::<__m512bh, __m512i>(got),
                );
                _mm512_storeu_si512(exp_u16.as_mut_ptr() as *mut __m512i, exp);
                assert_eq!(got_u16, exp_u16, "0-ULP mismatch at scale={scale}");
            }
        }
    }

    #[test]
    fn test_w12_mxfp4_s2b_0ulp_escape_00_ff_and_repack_roundtrip() {
        if !std::arch::is_x86_feature_detected!("avx512vbmi")
            || !std::arch::is_x86_feature_detected!("avx512bf16")
        {
            return;
        }
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 2,
            act: GatedAct::ClampedSwiGlu { limit: 10.0 },
        };
        let mut sh_raw =
            NodeWeightShard::alloc_synthetic_with_formats(geom, 1, 0, &[ExpertFormat::Mxfp4Block32], 2, false)
                .unwrap();
        let mut sh_s2b =
            NodeWeightShard::alloc_synthetic_with_formats(geom, 1, 0, &[ExpertFormat::Mxfp4Scale2b], 2, false)
                .unwrap();

        let h_blks = geom.hidden / 32; // 16
        let i_blks = geom.inter / 32; // 8
        let gu_rb_raw = ExpertFormat::Mxfp4Block32.gate_up_row_bytes(geom.hidden);
        let dn_rb_raw = ExpertFormat::Mxfp4Block32.down_row_bytes(geom.inter);
        let gu_rb_s2b = ExpertFormat::Mxfp4Scale2b.gate_up_row_bytes(geom.hidden);
        let dn_rb_s2b = ExpertFormat::Mxfp4Scale2b.down_row_bytes(geom.inter);
        let s2b_gu_vec = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_blks);
        let s2b_dn_vec = ExpertFormat::mxfp4_s2b_scale_vec_bytes(i_blks);
        let gu_w_off_s2b = ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(geom.hidden);
        let dn_w_off_s2b = ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(geom.inter);

        let mut static_esc: Vec<u8> = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        unsafe {
            // Populate sh_raw with normal span<=3 rows PLUS explicit 0x00, 0xFF, and span>3 escape rows!
            let gu0 = sh_raw.gate_up_ptr(0) as *mut u8;
            let dn0 = sh_raw.down_ptr(0) as *mut u8;
            for r in 0..geom.inter {
                let rp = gu0.add(r * gu_rb_raw);
                let base_exp = 118u8 + ((r % 6) as u8);
                for b in 0..(2 * h_blks) {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let mut sc = base_exp + ((rng >> 62) as u8); // span <= 3
                    if r == 3 && b == 2 {
                        sc = 0x00; // Guardrail 3: 0x00 MUST escape via tag=0xFF!
                    } else if r == 7 && b == h_blks + 5 {
                        sc = 0xFF; // Guardrail 3: 0xFF MUST escape via tag=0xFF!
                    } else if r == 11 && b == 4 {
                        sc = base_exp + 9; // span > 3 MUST escape via tag=0xFF!
                    }
                    *rp.add(b) = sc;
                }
                for k in (2 * h_blks)..gu_rb_raw {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *rp.add(k) = (rng >> 56) as u8;
                }
            }
            for r in 0..geom.hidden {
                let rp = dn0.add(r * dn_rb_raw);
                let base_exp = 120u8;
                for b in 0..i_blks {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let mut sc = base_exp + ((rng >> 62) as u8);
                    if r == 5 && b == 1 {
                        sc = 0x00;
                    } else if r == 9 && b == 3 {
                        sc = 0xFE;
                    }
                    *rp.add(b) = sc;
                }
                for k in i_blks..dn_rb_raw {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *rp.add(k) = (rng >> 56) as u8;
                }
            }

            // Encode expert 0 into sh_s2b using static escape sidecar
            let gu_s2b = sh_s2b.gate_up_ptr(0) as *mut u8;
            let dn_s2b = sh_s2b.down_ptr(0) as *mut u8;
            for r in 0..geom.inter {
                let src_r = std::slice::from_raw_parts(gu0.add(r * gu_rb_raw), gu_rb_raw);
                let dst_r = std::slice::from_raw_parts_mut(gu_s2b.add(r * gu_rb_s2b), gu_rb_s2b);
                dst_r.fill(0);
                encode_ue8m0_s2b_vec(&src_r[..h_blks], &mut dst_r[..s2b_gu_vec], |esc| {
                    let off = static_esc.len() as u32;
                    static_esc.extend_from_slice(esc);
                    off
                });
                encode_ue8m0_s2b_vec(&src_r[h_blks..2 * h_blks], &mut dst_r[s2b_gu_vec..2 * s2b_gu_vec], |esc| {
                    let off = static_esc.len() as u32;
                    static_esc.extend_from_slice(esc);
                    off
                });
                dst_r[gu_w_off_s2b..].copy_from_slice(&src_r[2 * h_blks..]);
                if r == 3 {
                    assert_eq!(dst_r[0], 0xFF, "0x00 scale must trigger tag=0xFF");
                }
                if r == 7 {
                    assert_eq!(dst_r[s2b_gu_vec], 0xFF, "0xFF scale must trigger tag=0xFF");
                }
            }
            for r in 0..geom.hidden {
                let src_r = std::slice::from_raw_parts(dn0.add(r * dn_rb_raw), dn_rb_raw);
                let dst_r = std::slice::from_raw_parts_mut(dn_s2b.add(r * dn_rb_s2b), dn_rb_s2b);
                dst_r.fill(0);
                encode_ue8m0_s2b_vec(&src_r[..i_blks], &mut dst_r[..s2b_dn_vec], |esc| {
                    let off = static_esc.len() as u32;
                    static_esc.extend_from_slice(esc);
                    off
                });
                dst_r[dn_w_off_s2b..].copy_from_slice(&src_r[i_blks..]);
            }
            sh_s2b.escape_static = static_esc.into_boxed_slice();
            let _ = &mut sh_raw;

            // 1. Verify b12x repack (standard + TP1 TpRepackPool slice) is 100% 0-byte identical!
            let layout = stage::StageSlabLayout::for_format(geom, ExpertFormat::Mxfp4Block32, 1);
            let mut slab_raw = vec![0u8; layout.slab_bytes];
            let mut slab_s2b = vec![0u8; layout.slab_bytes];
            let mut slab_tp = vec![0u8; layout.slab_bytes];
            stage::repack_expert_node_to_b12x(&sh_raw, geom, &layout, 0, 0, 0, slab_raw.as_mut_ptr());
            stage::repack_expert_node_to_b12x(&sh_s2b, geom, &layout, 0, 0, 0, slab_s2b.as_mut_ptr());
            stage::repack_expert_tp_slice_shard_range_mxfp4_b12x(
                &sh_s2b,
                geom,
                &layout,
                0,
                0,
                slab_tp.as_mut_ptr(),
                0,
                1,
                0,
                geom.inter,
                0,
                geom.hidden,
            );
            assert_eq!(slab_s2b, slab_raw, "Mxfp4Scale2b b12x repack must be 0-ULP bit-exact");
            assert_eq!(slab_tp, slab_raw, "Mxfp4Scale2b TpRepackPool TP1 repack must be 0-ULP bit-exact");

            // 2. Verify D2H unpack_expert_node_range_from_slab into expert slot 1 (dynamic escape arena!)
            //    and re-repack back to b12x is 100% 0-ULP bit-exact!
            let dst_off1 = sh_s2b.slot_offset_for(0, 1);
            stage::unpack_expert_node_range_from_slab(
                &sh_s2b,
                geom,
                ExpertFormat::Mxfp4Block32,
                1,
                0,
                slab_raw.as_ptr(),
                dst_off1,
                0,
                geom.inter,
                0,
                geom.hidden,
            );
            let mut slab_d2h_roundtrip = vec![0u8; layout.slab_bytes];
            stage::repack_expert_node_to_b12x(&sh_s2b, geom, &layout, 0, 1, 0, slab_d2h_roundtrip.as_mut_ptr());
            assert_eq!(slab_d2h_roundtrip, slab_raw, "D2H dynamic escape roundtrip must be 0-ULP bit-exact");

            // Verify 2,500 repeated D2H unpack cycles plateau `escape_dyn_cursor` via content dedup
            // (zero unbounded bump growth and zero silent wraparound!).
            let cur_after_1 = sh_s2b.escape_dyn_cursor.load(Ordering::Relaxed);
            assert!(cur_after_1 > 0, "expected >=1 escape vector in synthetic outlier test");
            for _ in 0..2500 {
                stage::unpack_expert_node_range_from_slab(
                    &sh_s2b,
                    geom,
                    ExpertFormat::Mxfp4Block32,
                    1,
                    0,
                    slab_raw.as_ptr(),
                    dst_off1,
                    0,
                    geom.inter,
                    0,
                    geom.hidden,
                );
            }
            let cur_after_2500 = sh_s2b.escape_dyn_cursor.load(Ordering::Relaxed);
            assert_eq!(
                cur_after_2500, cur_after_1,
                "escape_dyn_cursor must plateau across repeated D2H swaps of immutable experts"
            );
            let mut slab_d2h_after_2500 = vec![0u8; layout.slab_bytes];
            stage::repack_expert_node_to_b12x(&sh_s2b, geom, &layout, 0, 1, 0, slab_d2h_after_2500.as_mut_ptr());
            assert_eq!(slab_d2h_after_2500, slab_raw, "D2H roundtrip after 2,500 swaps must stay 0-ULP");
        }

        // 3. Verify CPU MoE execution across M=1, 2, 4, 9 is 100% 0-ULP bit-exact vs Mxfp4Block32!
        let mut eng_raw = HostExpertEngine::from_shards(geom, vec![sh_raw], 1, false).unwrap();
        let mut eng_s2b = HostExpertEngine::from_shards(geom, vec![sh_s2b], 1, false).unwrap();
        let mut act = vec![0x3C00u16; 12 * geom.hidden];
        for (idx, v) in act.iter_mut().enumerate() {
            *v = 0x3800u16.wrapping_add(((idx * 17) & 0x03FF) as u16);
        }
        for &m in &[1usize, 2, 4, 9] {
            let routes: Vec<CpuRoute> = (0..m)
                .map(|t| CpuRoute {
                    expert_id: 0,
                    token_id: t as u8,
                    flags: 0,
                    weight: 0.25 + (t as f32) * 0.1,
                })
                .collect();
            let mut out_raw = vec![0.0f32; m * geom.hidden];
            let mut out_s2b = vec![0.0f32; m * geom.hidden];
            eng_raw.forward_bf16(m, &act[..m * geom.hidden], &routes, &mut out_raw);
            eng_s2b.forward_bf16(m, &act[..m * geom.hidden], &routes, &mut out_s2b);
            for i in 0..out_raw.len() {
                assert_eq!(
                    out_raw[i].to_bits(),
                    out_s2b[i].to_bits(),
                    "CPU MoE 0-ULP mismatch at M={m}, col={i}: {} vs {}",
                    out_raw[i],
                    out_s2b[i]
                );
            }
        }
    }

    #[test]
    fn batch_prefill_expert_waves_match_scalar_ref_across_multi_wave_and_multi_group() {
        // Exercises T = 512, 1024, 1536, 2048 with top_k = 4 across 8 experts (up to 8,192 routes ->
        // 2 expert waves, >256 tokens testing u16 token_id, and M > 12 multi-group experts!).
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        let mut state: u64 = 0xDEAD_BEEF_CAFE_1234;
        let mut next_u32 = || -> u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };

        let layer_fmts = [ExpertFormat::Mxfp4Block32, ExpertFormat::Mxfp4Block32];
        let mut eng = HostExpertEngine::new_synthetic_with_formats(
            geom,
            &layer_fmts,
            geom.num_experts,
            2,
            false,
            false,
        )
        .unwrap();

        for &n_tok in &[512usize, 1024, 1536, 2048] {
            let top_k = 4usize;
            let layer_id = if n_tok >= 1536 { 1 } else { 0 };
            let mut x_bf16 = vec![0u16; n_tok * geom.hidden];
            for v in x_bf16.iter_mut() {
                let f = ((next_u32() % 200) as f32 - 100.0) * 0.005;
                *v = (f.to_bits() >> 16) as u16;
            }
            let mut miss_ids = vec![-1i32; n_tok * top_k];
            let mut weights = vec![0.0f32; n_tok * top_k];
            for t in 0..n_tok {
                // Leave every 17th token completely hot (0 misses) to verify zeroing of untouched rows!
                if t % 17 == 0 {
                    continue;
                }
                for k in 0..top_k {
                    let eid = ((t * 3 + k * 2) % geom.num_experts) as i32;
                    // Mask out expert 0 as "hot" (-1)
                    if eid == 0 {
                        miss_ids[t * top_k + k] = -1;
                        weights[t * top_k + k] = 0.0;
                    } else {
                        miss_ids[t * top_k + k] = eid;
                        weights[t * top_k + k] = 0.15 + 0.05 * (k as f32);
                    }
                }
            }

            // Fill outputs with sentinel garbage before call to verify parallel zeroing
            let mut out_f32 = vec![999.0f32; n_tok * geom.hidden];
            let mut out_bf16 = vec![0x7F80u16; n_tok * geom.hidden];
            let (tot_r, n_waves) = eng.forward_bf16_batch_prefill(
                layer_id,
                n_tok,
                top_k,
                &x_bf16,
                &miss_ids,
                &weights,
                &mut out_f32,
                &mut out_bf16,
            );
            assert!(tot_r > 0);
            if n_tok == 2048 {
                assert!(n_waves >= 2, "expected >=2 expert waves at T=2048 (tot_r={tot_r}), got {n_waves}");
            }

            // Reference check against chunked `forward_bf16` (128 tokens at a time)
            let mut ref_f32 = vec![0.0f32; n_tok * geom.hidden];
            for t0 in (0..n_tok).step_by(128) {
                let ct = (n_tok - t0).min(128);
                let mut rts = Vec::new();
                for dt in 0..ct {
                    let t = t0 + dt;
                    for k in 0..top_k {
                        let eid = miss_ids[t * top_k + k];
                        let w = weights[t * top_k + k];
                        if eid >= 0 && w != 0.0 {
                            rts.push(CpuRoute {
                                expert_id: (layer_id * geom.num_experts + eid as usize) as u16,
                                token_id: dt as u8,
                                flags: 0,
                                weight: w,
                            });
                        }
                    }
                }
                if !rts.is_empty() {
                    eng.forward_bf16(
                        ct,
                        &x_bf16[t0 * geom.hidden..(t0 + ct) * geom.hidden],
                        &rts,
                        &mut ref_f32[t0 * geom.hidden..(t0 + ct) * geom.hidden],
                    );
                }
            }

            // Verify BF16 output matches chunked reference (P1-1 skips dead FP32 writeback on final
            // wave when `out_bf16` is non-null, so check `out_bf16` directly against `ref_f32`!).
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for i in 0..(n_tok * geom.hidden) {
                let got_f32 = f32::from_bits((out_bf16[i] as u32) << 16);
                let ref_bf16 = f32_to_bf16(ref_f32[i]);
                let ref_q = f32::from_bits((ref_bf16 as u32) << 16);
                let d = (got_f32 - ref_q) as f64;
                err_sq += d * d;
                ref_sq += (ref_q as f64) * (ref_q as f64);
                if (i / geom.hidden) % 17 == 0 {
                    assert_eq!(out_bf16[i], 0, "untouched hot-only token must be exact 0 BF16");
                }
            }
            let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
            assert!(
                ref_sq.sqrt() > 1.0,
                "T={n_tok} layer={layer_id}: ref norm unexpectedly tiny: {}",
                ref_sq.sqrt()
            );
            assert!(
                rel_l2 < 1e-4,
                "T={n_tok} layer={layer_id}: BF16 rel_l2={rel_l2:.3e} >= 1e-4"
            );
        }
    }

    #[test]
    fn test_p1_1_t256_multiwave_fits_l1d_nan_guard_0ulp() {
        // P1-1: T=256 multi-wave batch prefill hits `fits_l1d` (`256 * 16 = 4096 <= 6144`):
        // - Poison `out_f32` with `f32::NAN` and `out_bf16` with `0x7FC0` (BF16 NaN) before call.
        // - Force >=2 waves (`> MAX_ROUTES = 4096` total routes? Wait: `256 * 16 = 4096`; use top_k=16
        //   plus repeated spans or 256 tokens * 17 routes via top_k=17 -> 4352 > 4096 -> 2 waves!).
        // - Verify Wave 0 zeroes local L1D (0 NaN propagation!) & writes `out_f32`, Wave 1 reads
        //   Wave 0's `out_f32`, accumulates, and packs directly to `out_bf16` with 0-ULP vs exact
        //   two-wave FP32 reference!
        let geom = MoeGeometry {
            hidden: 256,
            inter: 128,
            num_experts: 8,
            act: GatedAct::SwiGlu,
        };
        let mut eng = HostExpertEngine::new_synthetic(geom, 8, 2, false, false).unwrap();
        let n_tok = 256usize;
        let top_k = 17usize; // 256 * 17 = 4352 > MAX_ROUTES(4096) => guaranteed >= 2 waves!
        let mut x_bf16 = vec![0u16; n_tok * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 19 + 7) % 41) as f32 - 20.0) * 0.03);
        }
        let mut miss_ids = vec![-1i32; n_tok * top_k];
        let mut weights = vec![0.0f32; n_tok * top_k];
        let mut all_routes: Vec<CpuRoute> = Vec::new();
        for t in 0..n_tok {
            for k in 0..top_k {
                let eid = ((t * 3 + k) % geom.num_experts) as i32;
                let wt = 0.05 + 0.01 * (k as f32);
                miss_ids[t * top_k + k] = eid;
                weights[t * top_k + k] = wt;
                all_routes.push(CpuRoute {
                    expert_id: eid as u16,
                    token_id: t as u8,
                    flags: 0,
                    weight: wt,
                });
            }
        }
        let mut out_f32 = vec![f32::NAN; n_tok * geom.hidden];
        let mut out_bf16 = vec![0x7FC0u16; n_tok * geom.hidden];
        let (tot_r, n_waves) = eng.forward_bf16_batch_prefill(
            0, n_tok, top_k, &x_bf16, &miss_ids, &weights, &mut out_f32, &mut out_bf16,
        );
        assert_eq!(tot_r, n_tok * top_k);
        assert!(n_waves >= 2, "expected >=2 waves at T=256 top_k=17, got {n_waves}");
        assert!(out_bf16.iter().all(|&b| (b & 0x7FFF) < 0x7F80), "T=256 multi-wave produced NaN/Inf!");

        // Compare against exact chunked FP32 reference (also verifying single-wave NaN guard!)
        let mut ref_f32 = vec![0.0f32; n_tok * geom.hidden];
        eng.forward_bf16(n_tok, &x_bf16, &all_routes[..2048], &mut ref_f32);
        let mut ref_f32_b = vec![0.0f32; n_tok * geom.hidden];
        eng.forward_bf16(n_tok, &x_bf16, &all_routes[2048..], &mut ref_f32_b);
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for i in 0..ref_f32.len() {
            let rv = ref_f32[i] + ref_f32_b[i];
            let got = f32::from_bits((out_bf16[i] as u32) << 16);
            let rq = f32::from_bits((f32_to_bf16(rv) as u32) << 16);
            let d = (got - rq) as f64;
            err_sq += d * d;
            ref_sq += (rq as f64) * (rq as f64);
        }
        let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
        assert!(rel_l2 < 1e-4, "T=256 multi-wave L1D rel_l2={rel_l2:.3e} >= 1e-4 (lost wave?)");

        // Also test single-wave T=256 fits_l1d with dead `out_f32` untouched (0 dead FP32 writeback!)
        let mut miss_1w = vec![-1i32; n_tok * 4];
        let mut wts_1w = vec![0.0f32; n_tok * 4];
        let mut rts_1w = Vec::new();
        for t in 0..n_tok {
            let eid = (t % geom.num_experts) as i32;
            miss_1w[t * 4] = eid;
            wts_1w[t * 4] = 0.5;
            rts_1w.push(CpuRoute { expert_id: eid as u16, token_id: t as u8, flags: 0, weight: 0.5 });
        }
        let sentinel = 12345.5f32;
        let mut dead_f32 = vec![sentinel; n_tok * geom.hidden];
        let mut out_1w_bf16 = vec![0x7FC0u16; n_tok * geom.hidden];
        let (r1, w1) = eng.forward_bf16_batch_prefill(
            0, n_tok, 4, &x_bf16, &miss_1w, &wts_1w, &mut dead_f32, &mut out_1w_bf16,
        );
        assert_eq!(r1, n_tok);
        assert_eq!(w1, 1);
        assert!(
            dead_f32.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
            "single-wave with non-null out_bf16 must NOT write back dead out_f32!"
        );
        let mut ref_1w = vec![0.0f32; n_tok * geom.hidden];
        eng.forward_bf16(n_tok, &x_bf16, &rts_1w, &mut ref_1w);
        for i in 0..ref_1w.len() {
            assert_eq!(out_1w_bf16[i], f32_to_bf16(ref_1w[i]), "single-wave T=256 L1D 0-ULP mismatch at {i}");
        }
    }

    #[test]
    fn test_p1_1_sparse_active_mask_c8_to_c24_l2_0ulp() {
        // P1-1: c=8..24 multi-concurrency decode (`n_tok in [96, 160, 224]`) with sparse `active_tok_mask`
        // (`all_active == false`) hitting `fits_l2` (`BATCH_PHASE_B_BUF`) across wide slices (`width <= 96`):
        // verify 0-ULP exact match on active tokens, exact 0 on inactive tokens when `!skip_inactive_zero`,
        // AND dead `out_f32` untouched when `!out_bf16.is_null()`!
        let geom = MoeGeometry {
            hidden: 4096, // 4096 / 8 nodes = 512/node -> guided width up to 96 => 160*96 = 15,360 > 6144 -> fits_l2!
            inter: 128,
            num_experts: 8,
            act: GatedAct::SwiGlu,
        };
        let mut eng = HostExpertEngine::new_synthetic(geom, 8, 2, false, false).unwrap();
        for &n_tok in &[96usize, 160usize, 224usize] {
            let mut x_bf16 = vec![0u16; n_tok * geom.hidden];
            for (i, w) in x_bf16.iter_mut().enumerate() {
                *w = f32_to_bf16((((i * 13 + 5) % 29) as f32 - 14.0) * 0.04);
            }
            let mut active_mask = [0u64; 4];
            let mut routes: Vec<CpuRoute> = Vec::new();
            for t in 0..n_tok {
                if (t % 3) != 0 {
                    active_mask[t >> 6] |= 1u64 << (t & 63);
                    for k in 0..2usize {
                        routes.push(CpuRoute {
                            expert_id: ((t + k * 3) % geom.num_experts) as u16,
                            token_id: t as u8,
                            flags: 0,
                            weight: 0.3 + 0.2 * (k as f32),
                        });
                    }
                }
            }
            let sentinel = -777.25f32;
            let mut out_f32 = vec![sentinel; n_tok * geom.hidden];
            let mut out_bf16 = vec![0xBEEFu16; n_tok * geom.hidden];
            eng.exec.skip_inactive_zero.store(false, Ordering::Relaxed);
            eng.forward_bf16_tiered_direct(
                n_tok,
                active_mask,
                &x_bf16,
                &routes,
                &[0u64; cold_tier::EXPERT_PIN_MASK_WORDS],
                &mut out_f32,
                out_bf16.as_mut_ptr(),
            );
            assert!(
                out_f32.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
                "n_tok={n_tok}: sparse L2 direct BF16 must not write dead out_f32!"
            );
            let mut ref_f32 = vec![0.0f32; n_tok * geom.hidden];
            eng.forward_bf16(n_tok, &x_bf16, &routes, &mut ref_f32);
            for t in 0..n_tok {
                let active = (t % 3) != 0;
                for c in 0..geom.hidden {
                    let idx = t * geom.hidden + c;
                    if active {
                        assert_eq!(
                            out_bf16[idx],
                            f32_to_bf16(ref_f32[idx]),
                            "n_tok={n_tok} t={t} c={c}: sparse L2 active 0-ULP mismatch"
                        );
                    } else {
                        assert_eq!(
                            out_bf16[idx], 0u16,
                            "n_tok={n_tok} t={t} c={c}: sparse L2 inactive token must be zeroed in BF16"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_p1_4_pick_engram_spare_cpus_cross_topology() {
        // 1. 2x EPYC 9334 (8 NUMA x 16 CPUs = 128T), lanes=14 -> spare SMT [70,71,78,79,...,126,127]
        let mut node_cpus_128 = Vec::new();
        for n in 0..8usize {
            let mut v = Vec::with_capacity(16);
            for p in 0..8usize {
                v.push(n * 8 + p);
            }
            for s in 0..8usize {
                v.push(64 + n * 8 + s);
            }
            node_cpus_128.push(v);
        }
        let topo_128 = NumaTopology {
            num_nodes: 8,
            node_cpus: node_cpus_128.clone(),
            phys_node_ids: (0..8).collect(),
        };
        let picked = pick_engram_spare_cpus(&topo_128, 14, 8);
        assert_eq!(picked, vec![70, 71, 78, 79, 86, 87, 94, 95]);
        assert!(!picked.contains(&126), "must exclude sam_pin");
        assert!(!picked.contains(&127), "must exclude r0_ded");
        for cpus in &node_cpus_128 {
            for &active in &cpus[..14] {
                assert!(!picked.contains(&active), "must exclude active lane CPU {active}");
            }
        }

        // 2. 2-NUMA 256T host (2 x 128 CPUs), lanes=14 -> must avoid active lanes, CPU 0, r0_ded, sam_pin
        let topo_256 = NumaTopology {
            num_nodes: 2,
            node_cpus: vec![(0..128).collect(), (128..256).collect()],
            phys_node_ids: vec![0, 1],
        };
        let picked_256 = pick_engram_spare_cpus(&topo_256, 14, 8);
        assert_eq!(picked_256.len(), 8);
        for &c in &picked_256 {
            assert!(c >= 14 && c != 127 && c != 45, "unexpected collision on 256T: {c}");
        }
    }

    #[test]
    fn test_p3_topology_adaptive_19_10_weights() {
        let mut w_cum = [0usize; MAX_LANES_PER_NODE + 1];

        // Case 1: 8-core Zen4 CCD (EPYC 9334), LANES=14 => 6 SMT pairs (12 lanes @ 10) + 2 solo (2 lanes @ 19)
        let epyc9334 = [0u32, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];
        let tot14 = compute_topology_lane_weights(&epyc9334, 14, &mut w_cum);
        assert_eq!(tot14, 12 * 10 + 2 * 19);
        assert_eq!(w_cum[6] - w_cum[5], 10);
        assert_eq!(w_cum[7] - w_cum[6], 19);
        assert_eq!(w_cum[8] - w_cum[7], 19);
        assert_eq!(w_cum[9] - w_cum[8], 10);

        // Case 2: All solo physical cores (lanes=8) => exact uniform 1:1
        let tot8 = compute_topology_lane_weights(&epyc9334, 8, &mut w_cum);
        assert_eq!(tot8, 8 * 19);
        for l in 0..8 {
            assert_eq!(w_cum[l + 1] - w_cum[l], 19);
        }

        // Case 3: All SMT-paired (lanes=16) => exact uniform 1:1
        let tot16 = compute_topology_lane_weights(&epyc9334, 16, &mut w_cum);
        assert_eq!(tot16, 16 * 10);
        for l in 0..16 {
            assert_eq!(w_cum[l + 1] - w_cum[l], 10);
        }

        // Case 4: Arbitrary interleaved sibling ordering (e.g. 9K65 / non-contiguous layout)
        let interleaved = [10u32, 10, 20, 30, 20, 40];
        let tot_i = compute_topology_lane_weights(&interleaved, 6, &mut w_cum);
        assert_eq!(tot_i, 4 * 10 + 2 * 19);
        assert_eq!(w_cum[1] - w_cum[0], 10); // core 10 paired
        assert_eq!(w_cum[2] - w_cum[1], 10); // core 10 paired
        assert_eq!(w_cum[3] - w_cum[2], 10); // core 20 paired
        assert_eq!(w_cum[4] - w_cum[3], 19); // core 30 solo
        assert_eq!(w_cum[5] - w_cum[4], 10); // core 20 paired
        assert_eq!(w_cum[6] - w_cum[5], 19); // core 40 solo
    }

    #[test]
    fn test_p3_s2b_decode_tail8_and_interleaved_4k_alloc() {
        let geom = MoeGeometry { hidden: 512, inter: 256, num_experts: 2, act: GatedAct::SwiGlu };
        let shard = NodeWeightShard::alloc_synthetic_with_formats(
            geom,
            1,
            0,
            &[ExpertFormat::Mxfp4Scale2b],
            2,
            false,
        )
        .expect("alloc s2b shard");

        // Test 72 (64+8 DS4.1 Down), 80 (64+16 DS4.1 Gate/Up), 8, 16, and 73 (odd tail)
        for &n_blocks in &[8usize, 16, 72, 73, 80] {
            let mut raw = vec![0u8; n_blocks];
            for (i, v) in raw.iter_mut().enumerate() {
                *v = 120u8.wrapping_add(((i * 3 + 1) % 4) as u8);
            }
            let enc_len = ExpertFormat::mxfp4_s2b_scale_vec_bytes(n_blocks);
            let mut hdr = vec![0u8; enc_len];
            encode_ue8m0_s2b_vec(&raw, &mut hdr, |_| panic!("unexpected escape for span<=3"));
            let mut dec = vec![0xAAu8; n_blocks];
            unsafe {
                decode_ue8m0_s2b_vec_avx512(hdr.as_ptr(), n_blocks, &shard, dec.as_mut_ptr());
            }
            assert_eq!(dec, raw, "s2b AVX-512 decode mismatch for n_blocks={n_blocks}");
        }

        // Verify 4 KiB MPOL_INTERLEAVE allocation & munmap
        unsafe {
            let (ptr, map_len) = alloc_interleaved_4k_zeroed(256 * 5120 * 2, &[0, 1]);
            assert!(!ptr.is_null());
            assert!(map_len >= 256 * 5120 * 2);
            assert_eq!(map_len % 4096, 0);
            assert_eq!(*ptr, 0);
            assert_eq!(*ptr.add(map_len - 1), 0);
            *ptr.add(4096) = 0x5A;
            assert_eq!(*ptr.add(4096), 0x5A);
            libc::munmap(ptr as *mut c_void, map_len);
        }
    }

    #[test]
    fn test_b12x_nvfp4_g1_cols_1_vs_2_repack_unpack() {
        let geom = MoeGeometry { hidden: 256, inter: 128, num_experts: 4, act: GatedAct::SwiGlu };
        let shard = NodeWeightShard::alloc_synthetic_with_formats(
            geom,
            1,
            0,
            &[ExpertFormat::Nvfp4B12xBlock16],
            4,
            false,
        )
        .expect("alloc nvfp4 b12x shard");

        // Assign distinct known global scales per expert (up == gate for a4_token)
        let s_up = [0.25f32, 0.50, 0.75, 1.25];
        let s_dn = [1.50f32, 2.50, 3.50, 4.50];
        for eid in 0..4usize {
            let off = shard.slot_byte_off[eid].load(Ordering::Relaxed);
            unsafe {
                let meta = shard.buf.ptr.add(off) as *mut Nvfp4ExpertMeta;
                (*meta).scale_gu = s_up[eid];
                (*meta).scale_up = s_up[eid];
                (*meta).scale_dn = s_dn[eid];
            }
        }

        // 1) g1_cols == 1 (`a4_token` 1D [S]): contiguous 4 B/expert (128 B for S=32)
        let lay1 = stage::StageSlabLayout::for_format_ex(geom, ExpertFormat::Nvfp4B12xBlock16, 32, 1);
        assert_eq!(lay1.g1_cols, 1);
        assert_eq!(lay1.g1_bytes, 32 * 4);
        assert_eq!(lay1.g2_bytes, 32 * 4);
        let mut slab1 = vec![0xCCu8; lay1.slab_bytes];
        for slot in 0..4usize {
            unsafe {
                stage::repack_expert_node_to_b12x(&shard, geom, &lay1, 0, slot, slot, slab1.as_mut_ptr());
            }
        }
        unsafe {
            let g1 = slab1.as_ptr().add(lay1.g1_off) as *const f32;
            let g2 = slab1.as_ptr().add(lay1.g2_off) as *const f32;
            for slot in 0..4usize {
                assert_eq!(*g1.add(slot), s_up[slot], "1D g1 mismatch at slot {slot}");
                assert_eq!(*g2.add(slot), s_dn[slot], "g2 mismatch at slot {slot}");
            }
        }

        // 2) g1_cols == 2 (`a16` 2D [S, 2]): interleaved 8 B/expert (256 B for S=32)
        let lay2 = stage::StageSlabLayout::for_format_ex(geom, ExpertFormat::Nvfp4B12xBlock16, 32, 2);
        assert_eq!(lay2.g1_cols, 2);
        assert_eq!(lay2.g1_bytes, 32 * 8);
        assert_eq!(lay2.g2_bytes, 32 * 4);
        let mut slab2 = vec![0xCCu8; lay2.slab_bytes];
        for slot in 0..4usize {
            unsafe {
                stage::repack_expert_node_to_b12x(&shard, geom, &lay2, 0, slot, slot, slab2.as_mut_ptr());
            }
        }
        unsafe {
            let g1 = slab2.as_ptr().add(lay2.g1_off) as *const f32;
            let g2 = slab2.as_ptr().add(lay2.g2_off) as *const f32;
            for slot in 0..4usize {
                assert_eq!(*g1.add(slot * 2), s_up[slot]);
                assert_eq!(*g1.add(slot * 2 + 1), s_up[slot]);
                assert_eq!(*g2.add(slot), s_dn[slot]);
            }
        }

        // 3) Single-expert g1_cols == 1 repack -> unpack round-trip preserves scale_gu == scale_up
        let lay_s1 = stage::StageSlabLayout::for_format_ex(geom, ExpertFormat::Nvfp4B12xBlock16, 1, 1);
        assert_eq!(lay_s1.g1_bytes, 4);
        let mut single_slab = vec![0u8; lay_s1.slab_bytes];
        unsafe {
            stage::repack_expert_node_to_b12x(&shard, geom, &lay_s1, 0, 2, 0, single_slab.as_mut_ptr());
            let dst_off = shard.slot_byte_off[3].load(Ordering::Relaxed);
            stage::unpack_expert_node_range_from_slab_ex(
                &shard,
                geom,
                ExpertFormat::Nvfp4B12xBlock16,
                1,
                1,
                0,
                single_slab.as_ptr(),
                dst_off,
                0,
                shard.inter_per_node,
                0,
                shard.hidden_per_node,
            );
            let dst_meta = *(shard.buf.ptr.add(dst_off) as *const Nvfp4ExpertMeta);
            assert_eq!(dst_meta.scale_up, s_up[2]);
            assert_eq!(dst_meta.scale_gu, s_up[2]);
            assert_eq!(dst_meta.scale_dn, s_dn[2]);
        }
    }

    #[test]
    fn test_b12x_nvfp4_128tile_zero_rfo_repack_matches_unpack() {
        // Exercise the exact 128-row aligned fast path (`inter_per_node = 256`, `hidden_per_node = 256`)
        let geom = MoeGeometry { hidden: 256, inter: 256, num_experts: 2, act: GatedAct::SwiGlu };
        let fmts = vec![ExpertFormat::Nvfp4B12xBlock16; 2];
        let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 1, 1, false, false).unwrap();
        let lay = stage::StageSlabLayout::for_format_ex(geom, ExpertFormat::Nvfp4B12xBlock16, 1, 1);
        let mut slab = vec![0u8; lay.slab_bytes + 64];
        let align_off = (64 - (slab.as_ptr() as usize & 63)) & 63;
        let slab_ptr = unsafe { slab.as_mut_ptr().add(align_off) };
        let sh = &eng.exec.shards[0];
        let orig_gu = unsafe { std::slice::from_raw_parts(sh.gate_up_ptr(0), sh.inter_per_node * ExpertFormat::Nvfp4B12xBlock16.gate_up_row_bytes(geom.hidden)).to_vec() };
        let orig_dn = unsafe { std::slice::from_raw_parts(sh.down_ptr(0), sh.hidden_per_node * ExpertFormat::Nvfp4B12xBlock16.down_row_bytes(geom.inter)).to_vec() };
        let orig_meta = unsafe { sh.nvfp4_meta(0) };
        unsafe {
            stage::repack_expert_node_to_b12x(sh, geom, &lay, 0, 0, 0, slab_ptr);
        }
        // Unpack into expert slot 1 and compare byte-for-byte with original expert 0!
        eng.unpack_and_bind_expert_ex(0, 1, 1, slab_ptr, 1);
        let sh2 = &eng.exec.shards[0];
        let rt_gu = unsafe { std::slice::from_raw_parts(sh2.gate_up_ptr(1), orig_gu.len()) };
        let rt_dn = unsafe { std::slice::from_raw_parts(sh2.down_ptr(1), orig_dn.len()) };
        let rt_meta = unsafe { sh2.nvfp4_meta(1) };
        assert_eq!(orig_gu, rt_gu, "128-row zero-RFO gate_up repack/unpack mismatch");
        assert_eq!(orig_dn, rt_dn, "128-row zero-RFO down repack/unpack mismatch");
        assert_eq!(orig_meta.effective_scale_up().to_bits(), rt_meta.effective_scale_up().to_bits());
        assert_eq!(orig_meta.scale_dn.to_bits(), rt_meta.scale_dn.to_bits());
    }

    #[test]
    fn test_nvfp4_wide_batch_prefill_matches_scalar_ref() {
        // Verify M=5..12 L1D 4x6 ZMM NVFP4 kernel AND wide-M (M=37) single-pass BatchExpertSpan
        // match `forward_scalar_ref` to BF16 precision (<= 0.025 rel err / 0.0005 cos delta).
        let geom = MoeGeometry {
            hidden: 256,
            inter: 128,
            num_experts: 8,
            act: GatedAct::SwiGlu,
        };
        let fmts = [ExpertFormat::Nvfp4B12xBlock16];
        let mut eng = HostExpertEngine::new_synthetic_with_formats(geom, &fmts, 8, 2, false, false).unwrap();
        let t = 64usize;
        let top_k = 4usize;
        let mut x_bf16 = vec![0u16; t * geom.hidden];
        for (i, w) in x_bf16.iter_mut().enumerate() {
            *w = f32_to_bf16((((i * 23 + 11) % 37) as f32 - 18.0) * 0.025);
        }
        // Expert 0 gets 37 tokens (>12 -> wide-M path), Expert 1 gets 9 tokens (5..=12 ZMM path),
        // Expert 2 gets 4 tokens (M<=4 YMM path), rest spread across 3..7.
        let mut miss_ids = vec![-1i32; t * top_k];
        let mut weights = vec![0.0f32; t * top_k];
        let mut routes: Vec<CpuRoute> = Vec::new();
        for tok in 0..t {
            let e0 = if tok < 37 { 0 } else if tok < 46 { 1 } else if tok < 50 { 2 } else { 3 + (tok % 5) };
            let e1 = (tok % 7) + 1;
            for (slot, eid) in [(0, e0), (1, e1)] {
                let wt = 0.25 + 0.05 * (slot as f32);
                miss_ids[tok * top_k + slot] = eid as i32;
                weights[tok * top_k + slot] = wt;
                routes.push(CpuRoute {
                    expert_id: eid as u16,
                    token_id: tok as u8,
                    flags: 0,
                    weight: wt,
                });
            }
        }
        let mut out_f32 = vec![0.0f32; t * geom.hidden];
        let mut out_bf16 = vec![0u16; t * geom.hidden];
        let (nr, nw) = eng.forward_bf16_batch_prefill(0, t, top_k, &x_bf16, &miss_ids, &weights, &mut out_f32, &mut out_bf16);
        assert_eq!(nr, routes.len());
        assert!(nw >= 1);

        let ref_f32 = eng.forward_bf16_scalar_ref(&x_bf16, &routes, t);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_abs = 0.0f32;
        for i in 0..ref_f32.len() {
            let a = f32::from_bits((out_bf16[i] as u32) << 16);
            let b = ref_f32[i];
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.9999, "NVFP4 wide-M batch_prefill cos={cos:.6} max_abs={max_abs:.5}");
    }

    #[test]
    fn test_stage_dma_cross_cycle_flag_decode() {
        // Verify 0x80 | target_layer works for BOTH even (26, 54) and odd (3) layer IDs
        let decode = |flag: u8, cur_layer: usize, first_layer: usize, num_layers: usize| -> (bool, Option<usize>) {
            if flag == 0 {
                (false, None)
            } else {
                let nl = match flag {
                    f if (f & 0x80) != 0 => Some(((f & 0x7F) as usize).min(num_layers - 1)),
                    3 => Some((cur_layer + 1).min(num_layers - 1)),
                    5 => Some(if first_layer < num_layers { first_layer } else { 0 }),
                    _ => None,
                };
                (true, nl)
            }
        };
        assert_eq!(decode(0, 53, 3, 79), (false, None));
        assert_eq!(decode(1, 53, 3, 79), (true, None));
        assert_eq!(decode(3, 25, 3, 79), (true, Some(26)));
        assert_eq!(decode(5, 77, 3, 79), (true, Some(3)));
        // GLM-5.4 cross-cycle transitions: Cycle-0 L53 -> L26 (even!), Cycle-1 L53 -> L54 (even!), Coda L77 -> L3 (odd!)
        assert_eq!(decode(0x80 | 26, 53, 3, 79), (true, Some(26)));
        assert_eq!(decode(0x80 | 54, 53, 3, 79), (true, Some(54)));
        assert_eq!(decode(0x80 | 3, 77, 3, 79), (true, Some(3)));
    }
    #[test]
    fn test_t3_4_tp2_batch_prefill_rank0_full_vs_rank1_zero_routes() {
        // T3-4 Integration Test 1: TP2 BatchPrefillDma symmetry:
        // Rank 0 computes full-width MXFP4 (H=5120, I=2304) and NVFP4 (H=6144, I=2048) routes
        // matching scalar reference, while Rank 1 with 0 routes returns (0, 0) immediately with
        // zero mutation to its output buffer.
        for &(fmt, h, inter) in &[
            (ExpertFormat::Mxfp4Block32, 512usize, 256usize),
            (ExpertFormat::Nvfp4B12xBlock16, 512usize, 256usize),
        ] {
            let geom = MoeGeometry {
                hidden: h,
                inter,
                num_experts: 8,
                act: GatedAct::SwiGlu,
            };
            let mut eng_r0 =
                HostExpertEngine::new_synthetic_with_formats(geom, &[fmt], 8, 2, false, false)
                    .expect("r0 engine");
            let mut eng_r1 =
                HostExpertEngine::new_synthetic_with_formats(geom, &[fmt], 8, 2, false, false)
                    .expect("r1 engine");

            let num_tokens = 12usize;
            let top_k = 2usize;
            let mut x_bf16 = vec![0u16; num_tokens * h];
            for (i, v) in x_bf16.iter_mut().enumerate() {
                let f = (((i * 37 + 13) % 29) as f32 - 14.0) * 0.03;
                *v = f32_to_bf16(f);
            }
            let mut miss_ids_r0 = vec![-1i32; num_tokens * top_k];
            let mut weights_r0 = vec![0.0f32; num_tokens * top_k];
            for t in 0..num_tokens {
                miss_ids_r0[t * top_k] = (t % 8) as i32;
                miss_ids_r0[t * top_k + 1] = ((t * 3 + 1) % 8) as i32;
                weights_r0[t * top_k] = 0.6;
                weights_r0[t * top_k + 1] = 0.4;
            }
            let mut out_f32_r0 = vec![0.0f32; num_tokens * h];
            let mut out_bf16_r0 = vec![0u16; num_tokens * h];
            let (routes_r0, waves_r0) = eng_r0.forward_bf16_batch_prefill(
                0,
                num_tokens,
                top_k,
                &x_bf16,
                &miss_ids_r0,
                &weights_r0,
                &mut out_f32_r0,
                &mut out_bf16_r0,
            );
            assert_eq!(routes_r0, num_tokens * top_k);
            assert!(waves_r0 >= 1);

            // Compare Rank 0 full-width output against scalar reference
            let mut routes_ref = Vec::with_capacity(num_tokens * top_k);
            for t in 0..num_tokens {
                for k in 0..top_k {
                    routes_ref.push(CpuRoute {
                        expert_id: miss_ids_r0[t * top_k + k] as u16,
                        token_id: t as u8,
                        flags: 0,
                        weight: weights_r0[t * top_k + k],
                    });
                }
            }
            let out_ref = eng_r0.forward_bf16_scalar_ref(&x_bf16, &routes_ref, num_tokens);
            let (mut dot, mut na, mut nb, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for i in 0..out_ref.len() {
                let a = f32::from_bits((out_bf16_r0[i] as u32) << 16);
                let b = out_ref[i];
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
                max_diff = max_diff.max((a - b).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(
                cos > 0.9999,
                "TP2 Rank0 BatchPrefillDma {fmt:?} cos={cos:.6} max_diff={max_diff}"
            );

            // Rank 1 receives all -1 routes (0 cold routes on Rank 1): must return (0, 0) instantly
            // and leave its sentinel output buffer completely untouched!
            let miss_ids_r1 = vec![-1i32; num_tokens * top_k];
            let weights_r1 = vec![0.0f32; num_tokens * top_k];
            let sentinel_bf16 = 0x4242u16;
            let mut out_f32_r1 = vec![123.456f32; num_tokens * h];
            let mut out_bf16_r1 = vec![sentinel_bf16; num_tokens * h];
            let (routes_r1, waves_r1) = eng_r1.forward_bf16_batch_prefill(
                0,
                num_tokens,
                top_k,
                &x_bf16,
                &miss_ids_r1,
                &weights_r1,
                &mut out_f32_r1,
                &mut out_bf16_r1,
            );
            assert_eq!((routes_r1, waves_r1), (0, 0));
            assert!(out_bf16_r1.iter().all(|&v| v == 0), "TP2 Rank 1 0-route output must be exact zero for AllReduce");
        }
    }


    #[test]
    fn test_t3_3_tp_repack_pool_numa_mismatch_no_deadlock() {
        // Regression test for T3-3 real-hardware discovery: when a caller thread is pinned to
        // fewer NUMA nodes than `shards.len()` (e.g., 1 NUMA node vs 8-shard pool),
        // `TpRepackPool::new_numa_local_reversed` MUST iterate all shards cleanly without
        // falling through into `numa_local_mode=false` (which deadlocked worker threads),
        // and produce 0-ULP bit-identical b12x slabs vs direct single-threaded repacking.
        let geom = MoeGeometry {
            hidden: 512,
            inter: 256,
            num_experts: 8,
            act: GatedAct::SwiGlu,
        };
        let eng = HostExpertEngine::new_synthetic_with_formats(
            geom,
            &[ExpertFormat::Mxfp4Block32],
            8,
            2,
            false,
            false,
        )
        .expect("eng");
        assert!(eng.exec.topo.num_nodes >= 1);
        let single_node_topo = NumaTopology {
            num_nodes: 1,
            node_cpus: vec![eng.exec.topo.node_cpus[0].clone()],
            phys_node_ids: vec![eng.exec.topo.phys_node_ids[0]],
        };
        let mut pool = TpRepackPool::new_numa_local_reversed(&single_node_topo, eng.exec.shards.len(), 2);
        let layout = stage::StageSlabLayout::for_format_ex(
            geom,
            ExpertFormat::Mxfp4Block32,
            stage::STAGE_TILE_EXPERTS,
            2,
        );
        let mut ids = [u16::MAX; stage::STAGE_TILE_EXPERTS];
        for i in 0..6 {
            ids[i] = i as u16;
        }
        let mut slab_pool = vec![0u8; layout.slab_bytes];
        let mut slab_ref = vec![0u8; layout.slab_bytes];
        pool.repack_tile_range_capped(
            &eng.exec.shards,
            geom,
            0,
            1,
            &ids,
            0,
            6,
            slab_pool.as_mut_ptr(),
            2,
            2,
        );
        for slot in 0..6 {
            for (n_idx, shard) in eng.exec.shards.iter().enumerate() {
                unsafe {
                    stage::repack_expert_node_to_b12x(
                        shard,
                        geom,
                        &layout,
                        n_idx,
                        slot,
                        slot,
                        slab_ref.as_mut_ptr(),
                    );
                }
            }
        }
        assert_eq!(slab_pool, slab_ref, "mismatch-NUMA TpRepackPool output must be 0-ULP identical");
    }


    #[test]
    fn test_t4_1_pregate_ram_filter_and_single_cold_lookahead() {
        // Case 1: Mix of RAM-resident and NVMe cold-tail experts with duplicates and out-of-range IDs.
        // adaptive_k = 3:
        //   raw dedup = [10 (cold), 20 (ram), 30 (cold), 40 (ram), 50 (ram), 60 (ram)]
        //   - allow_cold_lookahead = true => picks ONLY 1st cold miss (10) within top adaptive_k=3
        //     (strictly <= 1, never picks 30!), pins ALL 6 valid raw candidates, and fills L3 prestash
        //     with 3 true RAM experts [20, 40, 50] backfilled past the cold misses!
        let ram_set = [20usize, 40, 50, 60];
        let raw = [10u16, 20, 10, 30, 999, 40, 50, 60];
        let mut pin = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let (cold, ram, ram_cnt) = plan_pregate_targets(
            &raw,
            256,
            3,
            true,
            |e| ram_set.contains(&e),
            &mut pin,
        );
        assert_eq!(cold, Some(10));
        assert_eq!(ram_cnt, 3);
        assert_eq!(&ram[..ram_cnt], &[20, 40, 50]);
        for e in [10usize, 20, 30, 40, 50, 60] {
            assert!(cold_tier::is_expert_pinned(&pin, e), "raw candidate {e} must be pinned");
        }

        // Case 2: Cold miss ONLY beyond adaptive_k (idx >= 3) must NOT be prefetched (Guardrail 4-1C).
        let raw2 = [20u16, 40, 50, 10, 30];
        let mut pin2 = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let (cold2, ram2, ram_cnt2) = plan_pregate_targets(
            &raw2,
            256,
            3,
            true,
            |e| ram_set.contains(&e),
            &mut pin2,
        );
        assert_eq!(cold2, None);
        assert_eq!(ram_cnt2, 3);
        assert_eq!(&ram2[..ram_cnt2], &[20, 40, 50]);

        // Case 3: allow_cold_lookahead = false (Mode B) skips cold lookahead while still filtering RAM!
        let mut pin3 = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let (cold3, ram3, ram_cnt3) = plan_pregate_targets(
            &raw,
            256,
            3,
            false,
            |e| ram_set.contains(&e),
            &mut pin3,
        );
        assert_eq!(cold3, None);
        assert_eq!(ram_cnt3, 3);
        assert_eq!(&ram3[..ram_cnt3], &[20, 40, 50]);

        // Case 4: All top candidates are cold misses (Guardrail 4-1B: ram_cnt == 0, cold == Some(10)).
        let raw4 = [10u16, 30, 70];
        let mut pin4 = [0u64; cold_tier::EXPERT_PIN_MASK_WORDS];
        let (cold4, _ram4, ram_cnt4) = plan_pregate_targets(
            &raw4,
            256,
            3,
            true,
            |e| ram_set.contains(&e),
            &mut pin4,
        );
        assert_eq!(cold4, Some(10));
        assert_eq!(ram_cnt4, 0);
    }


    #[test]
    fn test_t6_numa_node_avail_counts_clean_file_cache_excludes_dirty_and_shmem() {
        let sample = "\
Node 1 MemTotal:       49166608 kB
Node 1 MemFree:        10485760 kB
Node 1 Active(file):    1048576 kB
Node 1 Inactive(file):  9437184 kB
Node 1 Dirty:            524288 kB
Node 1 Writeback:        262144 kB
Node 1 Shmem:            262144 kB
";
        // MemFree = 10 GiB; file = 1+9 = 10 GiB; non-reclaimable = 0.5+0.25+0.25 = 1 GiB
        // -> clean_file = 9 GiB -> 90% = 8.1 GiB -> total = 18.1 GiB
        let avail = parse_numa_node_avail_bytes(sample).unwrap();
        let gib = 1024usize * 1024 * 1024;
        let expected = 10 * gib + (9 * gib / 10) * 9;
        assert_eq!(avail, expected);
        assert!(parse_numa_node_avail_bytes("Node 1 Active(file): 100 kB\n").is_none());
    }

    #[test]
    fn test_t5_3_bp_repack_core_split_disjoint_and_cold_tier_guard() {
        // Guardrail 5-3A: has_cold_tier=true (GLM-5.4) MUST stay 5/3 even at T=4096
        assert_eq!(compute_bp_repack_core_split(8, 4096, true, 4), (5, 3));
        assert_eq!(compute_bp_repack_core_split(8, 4096, true, 5), (5, 3));
        // Guardrail 5-3A: T <= 2048 MUST stay 5/3 even when !has_cold_tier
        assert_eq!(compute_bp_repack_core_split(8, 2048, false, 4), (5, 3));
        assert_eq!(compute_bp_repack_core_split(8, 1024, false, 5), (5, 3));
        // DS4.1 T=4096 (!has_cold_tier && bp_tokens > 2048): exact disjoint splits 5/3, 4/4, 3/5
        for &r in &[3usize, 4, 5] {
            let (bp_c, rep_c) = compute_bp_repack_core_split(8, 4096, false, r);
            assert_eq!(rep_c, r);
            assert_eq!(bp_c + rep_c, 8, "cores must sum to phys_lanes with 0 overlap");
            assert!(bp_c >= 1 && rep_c >= 1);
        }
    }
}
