//! Phase 3 / Stage 1.3 Multi-Format Double-Buffered PCIe 5.0 H2D & D2H Staging Slab Repacker/Unpacker.
//!
//! Supports all 3 `ExpertFormat`s (100% model-agnostic, compatible with uniform and non-uniform 32-row NUMA splits):
//! 1. `ExpertFormat::Mxfp4Block32` (`EXPERT_FMT_B12X_MXFP4`):
//!    Swizzled `b12x` W4A8 layout (`w1_fp4: [S, 2*I/256, H/128, 4, 8, 32, 4]`, `w1_bs`, `w2_fp4`, `w2_bs`),
//!    with `up` in `[0..I)` and `gate` in `[I..2*I)`.
//! 2. `ExpertFormat::Nvfp4Block16` (`EXPERT_FMT_ROW_NVFP4`):
//!    Row-major `MiniExperts` layout for SM120 `PreparedSiTUExperts`:
//!    - `w1`: `[S, 2*I, H/2]` u8 (`gate[r] -> row 2*r`, `up[r] -> row 2*r+1`)
//!    - `s1`: `[S, 2*I, H/16]` u8 (`E4M3FN` block-16 scales)
//!    - `g1`: `[2, S]` f32 (`row 0 = w13_amax[0..S]`, `row 1 = w13_denom[0..S]`)
//!    - `w2`: `[S, H, I/2]` u8
//!    - `s2`: `[S, H, I/16]` u8
//!    - `g2`: `[2, S]` f32 (`row 0 = w2_amax[0..S]`, `row 1 = w2_denom[0..S]`)
//! 3. `ExpertFormat::Mxfp8Block32` (`EXPERT_FMT_ROW_MXFP8`):
//!    Row-major `MiniExperts` layout:
//!    - `w1`: `[S, 2*I, H]` u8 (`gate[r] -> row 2*r`, `up[r] -> row 2*r+1`)
//!    - `s1`: `[S, 2*I, H/32]` u8 (`UE8M0` block-32 scales)
//!    - `w2`: `[S, H, I]` u8
//!    - `s2`: `[S, H, I/32]` u8
//!
//! Also provides the exact inverse `unpack_expert_node_range_from_slab` across all 3 formats for
//! Stage 1.4 Scheme A VRAM-exclusive bidirectional D2H eviction -> 8-NUMA RAM slot scatter!

use crate::{
    ExpertFormat, MAX_MXFP4_SCALE_BLOCKS, MoeGeometry, NodeWeightShard, Nvfp4ExpertMeta,
    decode_ue8m0_s2b_vec_avx512, encode_ue8m0_s2b_vec,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const STAGE_TILE_EXPERTS: usize = 32;
pub const STAGE_NUM_SLABS: usize = 2;

/// Byte offsets of up to 6 planes (`w1, s1, g1, w2, s2, g2`) inside a single staging slab for `tile_experts` experts.
#[derive(Clone, Copy, Debug)]
pub struct StageSlabLayout {
    pub fmt: ExpertFormat,
    pub tile_experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub g1_cols: usize,
    pub w1_fp4_off: usize,
    pub w1_fp4_bytes: usize,
    pub w1_bs_off: usize,
    pub w1_bs_bytes: usize,
    pub g1_off: usize,
    pub g1_bytes: usize,
    pub w2_fp4_off: usize,
    pub w2_fp4_bytes: usize,
    pub w2_bs_off: usize,
    pub w2_bs_bytes: usize,
    pub g2_off: usize,
    pub g2_bytes: usize,
    pub slab_bytes: usize,
    pub total_bytes: usize,
}

impl StageSlabLayout {
    pub const fn for_geometry(geom: MoeGeometry, tile_experts: usize) -> Self {
        Self::for_format(geom, ExpertFormat::Mxfp4Block32, tile_experts)
    }

    pub const fn for_format(geom: MoeGeometry, fmt: ExpertFormat, tile_experts: usize) -> Self {
        Self::for_format_ex(geom, fmt, tile_experts, 2)
    }

    pub const fn for_format_ex(geom: MoeGeometry, fmt: ExpertFormat, tile_experts: usize, g1_cols: usize) -> Self {
        let h = geom.hidden;
        let inter = geom.inter;
        let eff_g1_cols = if g1_cols == 1 { 1 } else { 2 };
        let (w1_fp4_bytes, w1_bs_bytes, g1_bytes, w2_fp4_bytes, w2_bs_bytes, g2_bytes) = match fmt {
            ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => (
                tile_experts * (2 * inter) * (h / 2),
                tile_experts * (2 * inter) * (h / 32),
                0,
                tile_experts * h * (inter / 2),
                tile_experts * h * (inter / 32),
                0,
            ),
            ExpertFormat::Nvfp4Block16 => (
                tile_experts * (2 * inter) * (h / 2),
                tile_experts * (2 * inter) * (h / 16),
                2 * tile_experts * 4,
                tile_experts * h * (inter / 2),
                tile_experts * h * (inter / 16),
                2 * tile_experts * 4,
            ),
            ExpertFormat::Mxfp8Block32 => (
                tile_experts * (2 * inter) * h,
                tile_experts * (2 * inter) * (h / 32),
                0,
                tile_experts * h * inter,
                tile_experts * h * (inter / 32),
                0,
            ),
            ExpertFormat::Nvfp4B12xBlock16 => (
                tile_experts * (2 * inter) * (h / 2),
                tile_experts * (2 * inter) * (h / 16),
                tile_experts * eff_g1_cols * 4,
                tile_experts * h * (inter / 2),
                tile_experts * h * (inter / 16),
                tile_experts * 4,
            ),
        };

        let w1_fp4_off = 0;
        let w1_bs_off = (w1_fp4_off + w1_fp4_bytes + 63) & !63;
        let w2_fp4_off = (w1_bs_off + w1_bs_bytes + 63) & !63;
        let w2_bs_off = (w2_fp4_off + w2_fp4_bytes + 63) & !63;
        let g1_off = (w2_bs_off + w2_bs_bytes + 63) & !63;
        let g2_off = (g1_off + g1_bytes + 63) & !63;
        let slab_bytes = (g2_off + g2_bytes + 4095) & !4095;
        let total_bytes = slab_bytes * STAGE_NUM_SLABS;
        Self {
            fmt,
            tile_experts,
            hidden: h,
            inter,
            g1_cols: eff_g1_cols,
            w1_fp4_off,
            w1_fp4_bytes,
            w1_bs_off,
            w1_bs_bytes,
            g1_off,
            g1_bytes,
            w2_fp4_off,
            w2_fp4_bytes,
            w2_bs_off,
            w2_bs_bytes,
            g2_off,
            g2_bytes,
            slab_bytes,
            total_bytes,
        }
    }

    /// Exact unpadded `b12x` W4A8 MXFP4 slab layout for a TP-sharded slice (`inter_shard = inter / tp_world`).
    /// Works identically for standard `256x128` (`inter_shard % 128 == 0`, e.g. TP1 `2304`, TP2 `1152`)
    /// AND compact `n64_repack` (`inter_shard % 128 == 64`, e.g. TP4 `576`).
    pub fn for_mxfp4_b12x_slice(hidden: usize, inter_shard: usize, tile_experts: usize) -> Self {
        assert!(hidden % 128 == 0, "hidden ({hidden}) must be multiple of 128");
        assert!(inter_shard % 64 == 0, "inter_shard ({inter_shard}) must be multiple of 64");
        let w1_fp4_bytes = tile_experts * (2 * inter_shard) * (hidden / 2);
        let w1_bs_bytes = tile_experts * (2 * inter_shard) * (hidden / 32);
        let w2_fp4_bytes = tile_experts * hidden * (inter_shard / 2);
        let w2_bs_bytes = tile_experts * hidden * (inter_shard / 32);
        let w1_fp4_off = 0;
        let w1_bs_off = (w1_fp4_off + w1_fp4_bytes + 63) & !63;
        let w2_fp4_off = (w1_bs_off + w1_bs_bytes + 63) & !63;
        let w2_bs_off = (w2_fp4_off + w2_fp4_bytes + 63) & !63;
        let g1_off = (w2_bs_off + w2_bs_bytes + 63) & !63;
        let g2_off = g1_off;
        let slab_bytes = (g2_off + 4095) & !4095;
        let total_bytes = slab_bytes * STAGE_NUM_SLABS;
        Self {
            fmt: ExpertFormat::Mxfp4Block32,
            tile_experts,
            hidden,
            inter: inter_shard,
            g1_cols: 2,
            w1_fp4_off,
            w1_fp4_bytes,
            w1_bs_off,
            w1_bs_bytes,
            g1_off,
            g1_bytes: 0,
            w2_fp4_off,
            w2_fp4_bytes,
            w2_bs_off,
            w2_bs_bytes,
            g2_off,
            g2_bytes: 0,
            slab_bytes,
            total_bytes,
        }
    }

    /// Multi-format TP-sliced `b12x` slab layout (`Mxfp4Block32`/`Mxfp4Scale2b` AND `Nvfp4B12xBlock16`
    /// with `g1_cols = 1` or `2`). `Nvfp4B12xBlock16` block scales (`H/16`, `I_shard/16`) + `g1`/`g2`
    /// are ~3.8% larger than `Mxfp4Block32`; callers MUST size pinned slabs via this method.
    pub fn for_tp_slice_ex(
        fmt: ExpertFormat,
        slice_geom: MoeGeometry,
        tile_experts: usize,
        g1_cols: usize,
    ) -> Self {
        assert!(slice_geom.hidden % 128 == 0, "hidden ({}) must be multiple of 128", slice_geom.hidden);
        assert!(slice_geom.inter % 64 == 0, "inter_shard ({}) must be multiple of 64", slice_geom.inter);
        Self::for_format_ex(slice_geom, fmt.gpu_wire_format(), tile_experts, g1_cols)
    }
}

/// Write a 64-byte SIMD vector non-temporally when 64B-aligned, falling back safely to unaligned store.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn stream_or_storeu_si512(dst: *mut __m512i, v: __m512i) {
    unsafe {
        if ((dst as usize) & 63) == 0 {
            _mm512_stream_si512(dst, v);
        } else {
            _mm512_storeu_si512(dst, v);
        }
    }
}

/// Write a 64-byte cache line non-temporally when 64B-aligned (`_mm512_stream_si512` -> zero RFO, zero cache snoop).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn stream_u32x16(dst: *mut u32, line: &[u32; 16]) {
    unsafe {
        let v = _mm512_loadu_si512(line.as_ptr() as *const __m512i);
        stream_or_storeu_si512(dst as *mut __m512i, v);
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn stream_copy_bytes(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    unsafe {
        if ((dst as usize) & 63) == 0 {
            while len >= 64 {
                let v = _mm512_loadu_si512(src as *const __m512i);
                _mm512_stream_si512(dst as *mut __m512i, v);
                src = src.add(64);
                dst = dst.add(64);
                len -= 64;
            }
        } else {
            while len >= 64 {
                let v = _mm512_loadu_si512(src as *const __m512i);
                _mm512_storeu_si512(dst as *mut __m512i, v);
                src = src.add(64);
                dst = dst.add(64);
                len -= 64;
            }
        }
        if len > 0 {
            std::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

/// Repack one expert's local NUMA shard (`node`, `global_eid`) directly into the format-appropriate
/// GPU layout (`b12x` MXFP4 or row-major `MiniExperts` NVFP4/MXFP8) at slot `slot` inside `slab_base`.
#[inline(never)]
pub unsafe fn repack_expert_node_to_b12x(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    node: usize,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
) {
    unsafe {
        repack_expert_node_range_to_b12x(
            shard,
            geom,
            layout,
            node,
            global_eid,
            slot,
            slab_base,
            0,
            shard.inter_per_node,
            0,
            shard.hidden_per_node,
        );
    }
}

/// Zero-RFO AVX-512 non-temporal `b12x` MXFP4 repacker operating on 32-row aligned blocks `[gu_r0..gu_r1)`
/// and `[dn_r0..dn_r1)`. Uses `shard.inter_col_offset` and `shard.hidden_col_offset` for Scheme B compatibility.
#[inline(never)]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn repack_expert_node_range_mxfp4_b12x_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter = geom.inter;
    let h_blks = h / 32;
    let i_blks = inter / 32;
    let host_fmt = shard.expert_format(global_eid);
    let is_s2b = host_fmt == ExpertFormat::Mxfp4Scale2b;
    let s2b_gu_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_blks);
    let gu_w_off = if is_s2b {
        ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h)
    } else {
        2 * h_blks
    };
    let dn_w_off = if is_s2b {
        ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(inter)
    } else {
        i_blks
    };
    let gu_rb = host_fmt.gate_up_row_bytes(h);
    let dn_rb = host_fmt.down_row_bytes(inter);

    let nt1 = (2 * inter) / 256;
    let kt1 = h / 128;
    let nt2 = h / 256;
    let kt2 = inter / 128;

    let w1_expert_words = nt1 * kt1 * 4096;
    let s1_expert_words = nt1 * kt1 * 256;
    let w2_expert_words = nt2 * kt2 * 4096;
    let s2_expert_words = nt2 * kt2 * 256;

    unsafe {
        let w1_dst = (slab_base.add(layout.w1_fp4_off) as *mut u32).add(slot * w1_expert_words);
        let s1_dst = (slab_base.add(layout.w1_bs_off) as *mut u32).add(slot * s1_expert_words);
        let w2_dst = (slab_base.add(layout.w2_fp4_off) as *mut u32).add(slot * w2_expert_words);
        let s2_dst = (slab_base.add(layout.w2_bs_off) as *mut u32).add(slot * s2_expert_words);

        let gu_base = shard.gate_up_ptr(global_eid);
        let up_row_base = shard.inter_col_offset;
        let gate_row_base = inter + up_row_base;
        let gu_end = gu_r1.min(shard.inter_per_node);

        let repack_gu_single_row = |r: usize| {
            let r_u = up_row_base + r;
            let nt_u = r_u >> 8;
            let n8c_u = (r_u & 255) >> 5;
            let n8_u = (r_u & 31) >> 3;
            let r8_u = r_u & 7;

            let r_g = gate_row_base + r;
            let nt_g = r_g >> 8;
            let n8c_g = (r_g & 255) >> 5;
            let n8_g = (r_g & 31) >> 3;
            let r8_g = r_g & 7;

            let rp = gu_base.add(r * gu_rb);
            let mut sg_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
            let mut su_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
            let (sg_p, su_p) = if is_s2b {
                decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_tmp.as_mut_ptr());
                decode_ue8m0_s2b_vec_avx512(rp.add(s2b_gu_vec_b), h_blks, shard, su_tmp.as_mut_ptr());
                (sg_tmp.as_ptr(), su_tmp.as_ptr())
            } else {
                (rp, rp.add(h_blks))
            };
            for kt in 0..kt1 {
                let sg = std::ptr::read_unaligned(sg_p.add(kt * 4) as *const u32);
                let su = std::ptr::read_unaligned(su_p.add(kt * 4) as *const u32);
                std::ptr::write_unaligned(s1_dst.add((nt_u * kt1 + kt) * 256 + (r_u & 255)), su);
                std::ptr::write_unaligned(s1_dst.add((nt_g * kt1 + kt) * 256 + (r_g & 255)), sg);

                let tile_u_kt = w1_dst.add((nt_u * kt1 + kt) * 4096 + (n8c_u << 7));
                let tile_g_kt = w1_dst.add((nt_g * kt1 + kt) * 4096 + (n8c_g << 7));
                let wp = rp.add(gu_w_off + kt * 128);
                for k32 in 0..4usize {
                    let bo = k32 * 32;
                    let base_u = (k32 << 10) + (r8_u << 4) + n8_u;
                    let base_g = (k32 << 10) + (r8_g << 4) + n8_g;
                    for cgrp in 0..4usize {
                        let wg = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                        let wu = std::ptr::read_unaligned(wp.add(bo + 16 + cgrp * 4) as *const u32);
                        std::ptr::write_unaligned(tile_g_kt.add(base_g + (cgrp << 2)), wg);
                        std::ptr::write_unaligned(tile_u_kt.add(base_u + (cgrp << 2)), wu);
                    }
                }
            }
        };

        let mut rb = gu_r0.min(gu_end);
        while rb < gu_end && (((up_row_base + rb) & 31) != 0 || ((gate_row_base + rb) & 31) != 0) {
            repack_gu_single_row(rb);
            rb += 1;
        }
        let mut sg_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];
        let mut su_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];
        while rb + 32 <= gu_end {
            let r_u0 = up_row_base + rb;
            let nt_u = r_u0 >> 8;
            let n8c_u = (r_u0 & 255) >> 5;
            let w_blk_u = n8c_u << 7;
            let s_blk_u = n8c_u << 5;

            let r_g0 = gate_row_base + rb;
            let nt_g = r_g0 >> 8;
            let n8c_g = (r_g0 & 255) >> 5;
            let w_blk_g = n8c_g << 7;
            let s_blk_g = n8c_g << 5;

            if is_s2b {
                for j in 0..32 {
                    let rp = gu_base.add((rb + j) * gu_rb);
                    decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_blk[j].as_mut_ptr());
                    decode_ue8m0_s2b_vec_avx512(rp.add(s2b_gu_vec_b), h_blks, shard, su_blk[j].as_mut_ptr());
                }
            }

            for kt in 0..kt1 {
                let mut su_lo = [0u32; 16];
                let mut su_hi = [0u32; 16];
                let mut sg_lo = [0u32; 16];
                let mut sg_hi = [0u32; 16];
                let s_off_g = kt * 4;
                let s_off_u = h_blks + kt * 4;
                if is_s2b {
                    for j in 0..16 {
                        sg_lo[j] = std::ptr::read_unaligned(sg_blk[j].as_ptr().add(s_off_g) as *const u32);
                        su_lo[j] = std::ptr::read_unaligned(su_blk[j].as_ptr().add(s_off_g) as *const u32);
                        sg_hi[j] = std::ptr::read_unaligned(sg_blk[16 + j].as_ptr().add(s_off_g) as *const u32);
                        su_hi[j] = std::ptr::read_unaligned(su_blk[16 + j].as_ptr().add(s_off_g) as *const u32);
                    }
                } else {
                    for j in 0..16 {
                        let rp0 = gu_base.add((rb + j) * gu_rb);
                        let rp1 = gu_base.add((rb + 16 + j) * gu_rb);
                        sg_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_g) as *const u32);
                        su_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_u) as *const u32);
                        sg_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_g) as *const u32);
                        su_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_u) as *const u32);
                    }
                }
                let s_dst_u = s1_dst.add((nt_u * kt1 + kt) * 256 + s_blk_u);
                let s_dst_g = s1_dst.add((nt_g * kt1 + kt) * 256 + s_blk_g);
                stream_u32x16(s_dst_u, &su_lo);
                stream_u32x16(s_dst_u.add(16), &su_hi);
                stream_u32x16(s_dst_g, &sg_lo);
                stream_u32x16(s_dst_g.add(16), &sg_hi);

                let tile_u_kt = w1_dst.add((nt_u * kt1 + kt) * 4096 + w_blk_u);
                let tile_g_kt = w1_dst.add((nt_g * kt1 + kt) * 4096 + w_blk_g);
                for k32 in 0..4usize {
                    let bo = k32 * 32;
                    let k_base = k32 << 10;
                    for r8 in 0..8usize {
                        let p0 = gu_base.add((rb + r8) * gu_rb + gu_w_off + kt * 128 + bo);
                        let p1 = gu_base.add((rb + r8 + 8) * gu_rb + gu_w_off + kt * 128 + bo);
                        let p2 = gu_base.add((rb + r8 + 16) * gu_rb + gu_w_off + kt * 128 + bo);
                        let p3 = gu_base.add((rb + r8 + 24) * gu_rb + gu_w_off + kt * 128 + bo);
                        let k_off = k_base + (r8 << 4);
                        let v0 = _mm256_loadu_si256(p0 as *const __m256i);
                        let v1 = _mm256_loadu_si256(p1 as *const __m256i);
                        let v2 = _mm256_loadu_si256(p2 as *const __m256i);
                        let v3 = _mm256_loadu_si256(p3 as *const __m256i);
                        let t0 = _mm256_unpacklo_epi32(v0, v1);
                        let t1 = _mm256_unpacklo_epi32(v2, v3);
                        let t2 = _mm256_unpackhi_epi32(v0, v1);
                        let t3 = _mm256_unpackhi_epi32(v2, v3);
                        let r0 = _mm256_unpacklo_epi64(t0, t1);
                        let r1 = _mm256_unpackhi_epi64(t0, t1);
                        let r2 = _mm256_unpacklo_epi64(t2, t3);
                        let r3 = _mm256_unpackhi_epi64(t2, t3);
                        let g01 = _mm256_permute2x128_si256::<0x20>(r0, r1);
                        let g23 = _mm256_permute2x128_si256::<0x20>(r2, r3);
                        let g_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g01), g23);
                        stream_or_storeu_si512(tile_g_kt.add(k_off) as *mut __m512i, g_z);
                        let u01 = _mm256_permute2x128_si256::<0x31>(r0, r1);
                        let u23 = _mm256_permute2x128_si256::<0x31>(r2, r3);
                        let u_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u01), u23);
                        stream_or_storeu_si512(tile_u_kt.add(k_off) as *mut __m512i, u_z);
                    }
                }
            }
            rb += 32;
        }
        while rb < gu_end {
            repack_gu_single_row(rb);
            rb += 1;
        }

        let dn_base = shard.down_ptr(global_eid);
        let dn_row_base = shard.hidden_col_offset;
        let dn_end = dn_r1.min(shard.hidden_per_node);

        let repack_dn_single_row = |r: usize| {
            let row = dn_row_base + r;
            let nt = row >> 8;
            let n8c = (row & 255) >> 5;
            let n8 = (row & 31) >> 3;
            let r8 = row & 7;
            let rp = dn_base.add(r * dn_rb);
            let mut sd_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
            let sd_p = if is_s2b {
                decode_ue8m0_s2b_vec_avx512(rp, i_blks, shard, sd_tmp.as_mut_ptr());
                sd_tmp.as_ptr()
            } else {
                rp
            };
            for kt in 0..kt2 {
                let sd = std::ptr::read_unaligned(sd_p.add(kt * 4) as *const u32);
                std::ptr::write_unaligned(s2_dst.add((nt * kt2 + kt) * 256 + (row & 255)), sd);
                let tile_kt = w2_dst.add((nt * kt2 + kt) * 4096 + (n8c << 7));
                let wp = rp.add(dn_w_off + kt * 64);
                for k32 in 0..4usize {
                    let bo = k32 * 16;
                    let base_d = (k32 << 10) + (r8 << 4) + n8;
                    for cgrp in 0..4usize {
                        let wd = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                        std::ptr::write_unaligned(tile_kt.add(base_d + (cgrp << 2)), wd);
                    }
                }
            }
        };

        let mut rb = dn_r0.min(dn_end);
        while rb < dn_end && ((dn_row_base + rb) & 31) != 0 {
            repack_dn_single_row(rb);
            rb += 1;
        }
        while rb + 32 <= dn_end {
            let row0 = dn_row_base + rb;
            let nt = row0 >> 8;
            let n8c = (row0 & 255) >> 5;
            let w_blk = n8c << 7;
            let s_blk = n8c << 5;

            if is_s2b {
                for j in 0..32 {
                    let rp = dn_base.add((rb + j) * dn_rb);
                    decode_ue8m0_s2b_vec_avx512(rp, i_blks, shard, sg_blk[j].as_mut_ptr());
                }
            }

            for kt in 0..kt2 {
                let mut sd_lo = [0u32; 16];
                let mut sd_hi = [0u32; 16];
                let s_off = kt * 4;
                if is_s2b {
                    for j in 0..16 {
                        sd_lo[j] = std::ptr::read_unaligned(sg_blk[j].as_ptr().add(s_off) as *const u32);
                        sd_hi[j] = std::ptr::read_unaligned(sg_blk[16 + j].as_ptr().add(s_off) as *const u32);
                    }
                } else {
                    for j in 0..16 {
                        let rp0 = dn_base.add((rb + j) * dn_rb);
                        let rp1 = dn_base.add((rb + 16 + j) * dn_rb);
                        sd_lo[j] = std::ptr::read_unaligned(rp0.add(s_off) as *const u32);
                        sd_hi[j] = std::ptr::read_unaligned(rp1.add(s_off) as *const u32);
                    }
                }
                let s_dst = s2_dst.add((nt * kt2 + kt) * 256 + s_blk);
                stream_u32x16(s_dst, &sd_lo);
                stream_u32x16(s_dst.add(16), &sd_hi);

                let tile_kt = w2_dst.add((nt * kt2 + kt) * 4096 + w_blk);
                for k32 in 0..4usize {
                    let bo = k32 * 16;
                    let k_base = k32 << 10;
                    for r8 in 0..8usize {
                        let p0 = dn_base.add((rb + r8) * dn_rb + dn_w_off + kt * 64 + bo);
                        let p1 = dn_base.add((rb + r8 + 8) * dn_rb + dn_w_off + kt * 64 + bo);
                        let p2 = dn_base.add((rb + r8 + 16) * dn_rb + dn_w_off + kt * 64 + bo);
                        let p3 = dn_base.add((rb + r8 + 24) * dn_rb + dn_w_off + kt * 64 + bo);
                        let k_off = k_base + (r8 << 4);
                        let v0 = _mm_loadu_si128(p0 as *const __m128i);
                        let v1 = _mm_loadu_si128(p1 as *const __m128i);
                        let v2 = _mm_loadu_si128(p2 as *const __m128i);
                        let v3 = _mm_loadu_si128(p3 as *const __m128i);
                        let t0 = _mm_unpacklo_epi32(v0, v1);
                        let t1 = _mm_unpacklo_epi32(v2, v3);
                        let t2 = _mm_unpackhi_epi32(v0, v1);
                        let t3 = _mm_unpackhi_epi32(v2, v3);
                        let r0 = _mm_unpacklo_epi64(t0, t1);
                        let r1 = _mm_unpackhi_epi64(t0, t1);
                        let r2 = _mm_unpacklo_epi64(t2, t3);
                        let r3 = _mm_unpackhi_epi64(t2, t3);
                        let d01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1);
                        let d23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r2), r3);
                        let d_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(d01), d23);
                        stream_or_storeu_si512(tile_kt.add(k_off) as *mut __m512i, d_z);
                    }
                }
            }
            rb += 32;
        }
        while rb < dn_end {
            repack_dn_single_row(rb);
            rb += 1;
        }
        _mm_sfence();
    }
}

/// Zero-RFO AVX-512 row-major `MiniExperts` repacker for `Nvfp4Block16` and `Mxfp8Block32`
/// (`gate[r] -> row 2*r`, `up[r] -> row 2*r+1`).
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn repack_expert_node_range_row_mini_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    fmt: ExpertFormat,
    layout: &StageSlabLayout,
    node: usize,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter = geom.inter;
    let h_b32 = h / 32;
    let gu_rb = fmt.gate_up_row_bytes(h);
    let dn_rb = fmt.down_row_bytes(inter);

    let (w1_row_bytes, s1_row_bytes, w2_row_bytes, s2_row_bytes, chunk_bytes) = match fmt {
        ExpertFormat::Nvfp4Block16 => (h / 2, h / 16, inter / 2, inter / 16, 16usize),
        ExpertFormat::Mxfp8Block32 => (h, h / 32, inter, inter / 32, 32usize),
        ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b | ExpertFormat::Nvfp4B12xBlock16 => unreachable!(),
    };

    let w1_exp_bytes = (2 * inter) * w1_row_bytes;
    let s1_exp_bytes = (2 * inter) * s1_row_bytes;
    let w2_exp_bytes = inter.max(1) * 0 + h * w2_row_bytes;
    let s2_exp_bytes = h * s2_row_bytes;

    unsafe {
        if fmt == ExpertFormat::Nvfp4Block16 && node == 0 && gu_r0 == 0 && dn_r0 == 0 {
            let meta = shard.nvfp4_meta(global_eid);
            let te = layout.tile_experts;
            let g1_p = slab_base.add(layout.g1_off) as *mut f32;
            let g2_p = slab_base.add(layout.g2_off) as *mut f32;
            *g1_p.add(slot) = meta.w13_amax;
            *g1_p.add(te + slot) = meta.w13_denom;
            *g2_p.add(slot) = meta.w2_amax;
            *g2_p.add(te + slot) = meta.w2_denom;
        }

        let w1_base = slab_base.add(layout.w1_fp4_off + slot * w1_exp_bytes);
        let s1_base = slab_base.add(layout.w1_bs_off + slot * s1_exp_bytes);
        let w2_base = slab_base.add(layout.w2_fp4_off + slot * w2_exp_bytes);
        let s2_base = slab_base.add(layout.w2_bs_off + slot * s2_exp_bytes);

        let gu_src_base = shard.gate_up_ptr(global_eid);
        let i_col_off = shard.inter_col_offset;

        for r in gu_r0..gu_r1 {
            let gr = i_col_off + r;
            let src_row = gu_src_base.add(r * gu_rb);
            let dst_sg = s1_base.add((2 * gr) * s1_row_bytes);
            let dst_su = s1_base.add((2 * gr + 1) * s1_row_bytes);
            stream_copy_bytes(dst_sg, src_row, s1_row_bytes);
            stream_copy_bytes(dst_su, src_row.add(s1_row_bytes), s1_row_bytes);

            let src_w = src_row.add(2 * s1_row_bytes);
            let dst_wg = w1_base.add((2 * gr) * w1_row_bytes);
            let dst_wu = w1_base.add((2 * gr + 1) * w1_row_bytes);
            if chunk_bytes == 16 {
                // Group 4 blocks of 16B -> 64B streaming stores for both gate and up!
                let mut b = 0usize;
                while b + 4 <= h_b32 {
                    let g0 = _mm_loadu_si128(src_w.add((b + 0) * 32) as *const __m128i);
                    let u0 = _mm_loadu_si128(src_w.add((b + 0) * 32 + 16) as *const __m128i);
                    let g1 = _mm_loadu_si128(src_w.add((b + 1) * 32) as *const __m128i);
                    let u1 = _mm_loadu_si128(src_w.add((b + 1) * 32 + 16) as *const __m128i);
                    let g2 = _mm_loadu_si128(src_w.add((b + 2) * 32) as *const __m128i);
                    let u2 = _mm_loadu_si128(src_w.add((b + 2) * 32 + 16) as *const __m128i);
                    let g3 = _mm_loadu_si128(src_w.add((b + 3) * 32) as *const __m128i);
                    let u3 = _mm_loadu_si128(src_w.add((b + 3) * 32 + 16) as *const __m128i);

                    let g512 = _mm512_inserti32x4::<3>(
                        _mm512_inserti32x4::<2>(
                            _mm512_inserti32x4::<1>(_mm512_castsi128_si512(g0), g1),
                            g2,
                        ),
                        g3,
                    );
                    let u512 = _mm512_inserti32x4::<3>(
                        _mm512_inserti32x4::<2>(
                            _mm512_inserti32x4::<1>(_mm512_castsi128_si512(u0), u1),
                            u2,
                        ),
                        u3,
                    );
                    let dg = dst_wg.add(b * 16);
                    let du = dst_wu.add(b * 16);
                    if ((dg as usize) & 63) == 0 {
                        _mm512_stream_si512(dg as *mut __m512i, g512);
                    } else {
                        _mm512_storeu_si512(dg as *mut __m512i, g512);
                    }
                    if ((du as usize) & 63) == 0 {
                        _mm512_stream_si512(du as *mut __m512i, u512);
                    } else {
                        _mm512_storeu_si512(du as *mut __m512i, u512);
                    }
                    b += 4;
                }
                while b < h_b32 {
                    std::ptr::copy_nonoverlapping(src_w.add(b * 32), dst_wg.add(b * 16), 16);
                    std::ptr::copy_nonoverlapping(src_w.add(b * 32 + 16), dst_wu.add(b * 16), 16);
                    b += 1;
                }
            } else {
                // chunk_bytes == 32 (MXFP8): group 2 blocks of 32B -> 64B streaming stores!
                let mut b = 0usize;
                while b + 2 <= h_b32 {
                    let g0 = _mm256_loadu_si256(src_w.add((b + 0) * 64) as *const __m256i);
                    let u0 = _mm256_loadu_si256(src_w.add((b + 0) * 64 + 32) as *const __m256i);
                    let g1 = _mm256_loadu_si256(src_w.add((b + 1) * 64) as *const __m256i);
                    let u1 = _mm256_loadu_si256(src_w.add((b + 1) * 64 + 32) as *const __m256i);
                    let g512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g0), g1);
                    let u512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u0), u1);
                    let dg = dst_wg.add(b * 32);
                    let du = dst_wu.add(b * 32);
                    if ((dg as usize) & 63) == 0 {
                        _mm512_stream_si512(dg as *mut __m512i, g512);
                    } else {
                        _mm512_storeu_si512(dg as *mut __m512i, g512);
                    }
                    if ((du as usize) & 63) == 0 {
                        _mm512_stream_si512(du as *mut __m512i, u512);
                    } else {
                        _mm512_storeu_si512(du as *mut __m512i, u512);
                    }
                    b += 2;
                }
                while b < h_b32 {
                    std::ptr::copy_nonoverlapping(src_w.add(b * 64), dst_wg.add(b * 32), 32);
                    std::ptr::copy_nonoverlapping(src_w.add(b * 64 + 32), dst_wu.add(b * 32), 32);
                    b += 1;
                }
            }
        }

        let dn_src_base = shard.down_ptr(global_eid);
        let h_col_off = shard.hidden_col_offset;
        for r in dn_r0..dn_r1 {
            let gr = h_col_off + r;
            let src_row = dn_src_base.add(r * dn_rb);
            stream_copy_bytes(s2_base.add(gr * s2_row_bytes), src_row, s2_row_bytes);
            stream_copy_bytes(w2_base.add(gr * w2_row_bytes), src_row.add(s2_row_bytes), w2_row_bytes);
        }
        _mm_sfence();
    }
}

/// Zero-RFO AVX-512 repacker for `ExpertFormat::Nvfp4B12xBlock16` (`b12x` `modelopt_nvfp4`, `w13_layout="w13"`):
/// - `w1_fp4`: `[S, 2*I, H/2]` u8 plain row-major (`[up_0..I-1, gate_0..I-1]`)
/// - `w1_blockscale`: `[S, 2*I, H/16]` E4M3FN CUTLASS 128x4 swizzled (`(tile_r, cg, r32, q, c4)`)
/// - `w1_alphas` (`g1`): `[S, 2]` f32 (`[up_weight_scale_2, gate_weight_scale_2]`)
/// - `w2_fp4`: `[S, H, I/2]` u8 plain row-major
/// - `w2_blockscale`: `[S, H, I/16]` E4M3FN CUTLASS 128x4 swizzled
/// - `w2_alphas` (`g2`): `[S]` f32 (`[down_weight_scale_2]`)
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn repack_expert_node_range_b12x_nvfp4_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    node: usize,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter = geom.inter;
    let h_b32 = h / 32;
    let gu_rb = ExpertFormat::Nvfp4B12xBlock16.gate_up_row_bytes(h);
    let dn_rb = ExpertFormat::Nvfp4B12xBlock16.down_row_bytes(inter);

    let w1_row_bytes = h / 2;
    let s1_row_bytes = h / 16;
    let w2_row_bytes = inter / 2;
    let s2_row_bytes = inter / 16;
    let cg_cnt1 = s1_row_bytes / 4;
    let cg_cnt2 = s2_row_bytes / 4;

    let w1_exp_bytes = (2 * inter) * w1_row_bytes;
    let s1_exp_words = ((2 * inter) * s1_row_bytes) / 4;
    let w2_exp_bytes = h * w2_row_bytes;
    let s2_exp_words = (h * s2_row_bytes) / 4;

    unsafe {
        if node == 0 && gu_r0 == 0 && dn_r0 == 0 {
            let meta = shard.nvfp4_meta(global_eid);
            let g1_p = slab_base.add(layout.g1_off) as *mut f32;
            let g2_p = slab_base.add(layout.g2_off) as *mut f32;
            if layout.g1_cols == 1 {
                *g1_p.add(slot) = meta.effective_scale_up();
            } else {
                *g1_p.add(slot * 2) = meta.effective_scale_up();
                *g1_p.add(slot * 2 + 1) = meta.scale_gu;
            }
            *g2_p.add(slot) = meta.scale_dn;
        }

        let w1_base = slab_base.add(layout.w1_fp4_off + slot * w1_exp_bytes);
        let s1_u32 = (slab_base.add(layout.w1_bs_off) as *mut u32).add(slot * s1_exp_words);
        let w2_base = slab_base.add(layout.w2_fp4_off + slot * w2_exp_bytes);
        let s2_u32 = (slab_base.add(layout.w2_bs_off) as *mut u32).add(slot * s2_exp_words);

        let gu_src_base = shard.gate_up_ptr(global_eid);
        let i_col_off = shard.inter_col_offset;

        // Zero-RFO AVX-512 128-row-tile CUTLASS 128x4 swizzle emitter:
        // Writes contiguous 64-byte `_mm512_stream_si512` cache lines (eliminating 32x cross-NUMA RFO traffic!).
        #[inline(always)]
        unsafe fn stream_swizzle_128_tile(
            src_tile_base: *const u8,
            row_stride: usize,
            cg_cnt: usize,
            dst_tile_u32: *mut u32,
        ) {
            unsafe {
                let mut cg = 0usize;
                while cg + 4 <= cg_cnt {
                    let off = cg * 4;
                    let d0 = dst_tile_u32.add((cg + 0) * 128);
                    let d1 = dst_tile_u32.add((cg + 1) * 128);
                    let d2 = dst_tile_u32.add((cg + 2) * 128);
                    let d3 = dst_tile_u32.add((cg + 3) * 128);
                    let mut r32 = 0usize;
                    while r32 < 32 {
                        let mut c0 = [std::mem::zeroed::<__m128i>(); 4];
                        let mut c1 = [std::mem::zeroed::<__m128i>(); 4];
                        let mut c2 = [std::mem::zeroed::<__m128i>(); 4];
                        let mut c3 = [std::mem::zeroed::<__m128i>(); 4];
                        for k in 0..4 {
                            let rr = r32 + k;
                            let v0 = _mm_loadu_si128(src_tile_base.add(rr * row_stride + off) as *const __m128i);
                            let v1 = _mm_loadu_si128(src_tile_base.add((rr + 32) * row_stride + off) as *const __m128i);
                            let v2 = _mm_loadu_si128(src_tile_base.add((rr + 64) * row_stride + off) as *const __m128i);
                            let v3 = _mm_loadu_si128(src_tile_base.add((rr + 96) * row_stride + off) as *const __m128i);
                            let t0 = _mm_unpacklo_epi32(v0, v1);
                            let t1 = _mm_unpacklo_epi32(v2, v3);
                            let t2 = _mm_unpackhi_epi32(v0, v1);
                            let t3 = _mm_unpackhi_epi32(v2, v3);
                            c0[k] = _mm_unpacklo_epi64(t0, t1);
                            c1[k] = _mm_unpackhi_epi64(t0, t1);
                            c2[k] = _mm_unpacklo_epi64(t2, t3);
                            c3[k] = _mm_unpackhi_epi64(t2, t3);
                        }
                        let pack512 = |arr: [__m128i; 4]| -> __m512i {
                            _mm512_inserti32x4::<3>(
                                _mm512_inserti32x4::<2>(
                                    _mm512_inserti32x4::<1>(_mm512_castsi128_si512(arr[0]), arr[1]),
                                    arr[2],
                                ),
                                arr[3],
                            )
                        };
                        let z0 = pack512(c0);
                        let z1 = pack512(c1);
                        let z2 = pack512(c2);
                        let z3 = pack512(c3);
                        let p0 = d0.add(r32 * 4);
                        let p1 = d1.add(r32 * 4);
                        let p2 = d2.add(r32 * 4);
                        let p3 = d3.add(r32 * 4);
                        if ((p0 as usize) & 63) == 0 {
                            _mm512_stream_si512(p0 as *mut __m512i, z0);
                            _mm512_stream_si512(p1 as *mut __m512i, z1);
                            _mm512_stream_si512(p2 as *mut __m512i, z2);
                            _mm512_stream_si512(p3 as *mut __m512i, z3);
                        } else {
                            _mm512_storeu_si512(p0 as *mut __m512i, z0);
                            _mm512_storeu_si512(p1 as *mut __m512i, z1);
                            _mm512_storeu_si512(p2 as *mut __m512i, z2);
                            _mm512_storeu_si512(p3 as *mut __m512i, z3);
                        }
                        r32 += 4;
                    }
                    cg += 4;
                }
                while cg < cg_cnt {
                    let off = cg * 4;
                    let d = dst_tile_u32.add(cg * 128);
                    let mut r32 = 0usize;
                    while r32 < 32 {
                        let mut buf = [0u32; 16];
                        for k in 0..4 {
                            let rr = r32 + k;
                            buf[k * 4 + 0] = std::ptr::read_unaligned(src_tile_base.add(rr * row_stride + off) as *const u32);
                            buf[k * 4 + 1] = std::ptr::read_unaligned(src_tile_base.add((rr + 32) * row_stride + off) as *const u32);
                            buf[k * 4 + 2] = std::ptr::read_unaligned(src_tile_base.add((rr + 64) * row_stride + off) as *const u32);
                            buf[k * 4 + 3] = std::ptr::read_unaligned(src_tile_base.add((rr + 96) * row_stride + off) as *const u32);
                        }
                        let z = _mm512_loadu_si512(buf.as_ptr() as *const __m512i);
                        let p = d.add(r32 * 4);
                        if ((p as usize) & 63) == 0 {
                            _mm512_stream_si512(p as *mut __m512i, z);
                        } else {
                            _mm512_storeu_si512(p as *mut __m512i, z);
                        }
                        r32 += 4;
                    }
                    cg += 1;
                }
            }
        }

        let idx_g512 = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        let idx_u512 = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);

        // 1. Gate/Up weights (`w1`: zero-RFO `_mm512_permutex2var_epi64` + `_mm512_stream_si512`)
        //    and scales (`s1`: zero-RFO 128-row-tile streaming swizzle when 128-row aligned).
        let gu_fast_tiles = ((i_col_off + gu_r0) & 127) == 0 && ((gu_r1 - gu_r0) & 127) == 0 && (inter & 127) == 0;
        if gu_fast_tiles {
            let mut r_tile = gu_r0;
            while r_tile < gu_r1 {
                let up_row0 = i_col_off + r_tile;
                let gate_row0 = inter + up_row0;
                let src_tile = gu_src_base.add(r_tile * gu_rb);
                let tile_u = up_row0 >> 7;
                let tile_g = gate_row0 >> 7;
                stream_swizzle_128_tile(src_tile, gu_rb, cg_cnt1, s1_u32.add((tile_g * cg_cnt1) * 128));
                stream_swizzle_128_tile(src_tile.add(s1_row_bytes), gu_rb, cg_cnt1, s1_u32.add((tile_u * cg_cnt1) * 128));
                for dr in 0..128 {
                    let up_row = up_row0 + dr;
                    let gate_row = gate_row0 + dr;
                    let src_w = src_tile.add(dr * gu_rb + 2 * s1_row_bytes);
                    let dst_wu = w1_base.add(up_row * w1_row_bytes);
                    let dst_wg = w1_base.add(gate_row * w1_row_bytes);
                    let mut b = 0usize;
                    while b + 4 <= h_b32 {
                        let lo = _mm512_loadu_si512(src_w.add(b * 32) as *const __m512i);
                        let hi = _mm512_loadu_si512(src_w.add(b * 32 + 64) as *const __m512i);
                        let g512 = _mm512_permutex2var_epi64(lo, idx_g512, hi);
                        let u512 = _mm512_permutex2var_epi64(lo, idx_u512, hi);
                        let dg = dst_wg.add(b * 16);
                        let du = dst_wu.add(b * 16);
                        if ((dg as usize) & 63) == 0 {
                            _mm512_stream_si512(dg as *mut __m512i, g512);
                        } else {
                            _mm512_storeu_si512(dg as *mut __m512i, g512);
                        }
                        if ((du as usize) & 63) == 0 {
                            _mm512_stream_si512(du as *mut __m512i, u512);
                        } else {
                            _mm512_storeu_si512(du as *mut __m512i, u512);
                        }
                        b += 4;
                    }
                    while b < h_b32 {
                        std::ptr::copy_nonoverlapping(src_w.add(b * 32), dst_wg.add(b * 16), 16);
                        std::ptr::copy_nonoverlapping(src_w.add(b * 32 + 16), dst_wu.add(b * 16), 16);
                        b += 1;
                    }
                }
                r_tile += 128;
            }
        } else {
            for r in gu_r0..gu_r1 {
                let up_row = i_col_off + r;
                let gate_row = inter + up_row;
                let src_row = gu_src_base.add(r * gu_rb);
                let src_sg = src_row;
                let src_su = src_row.add(s1_row_bytes);

                let tile_u = up_row >> 7;
                let q_u = (up_row >> 5) & 3;
                let r32_u = up_row & 31;
                let base_u = (tile_u * cg_cnt1) * 128 + r32_u * 4 + q_u;

                let tile_g = gate_row >> 7;
                let q_g = (gate_row >> 5) & 3;
                let r32_g = gate_row & 31;
                let base_g = (tile_g * cg_cnt1) * 128 + r32_g * 4 + q_g;

                for cg in 0..cg_cnt1 {
                    let wg = std::ptr::read_unaligned(src_sg.add(cg * 4) as *const u32);
                    let wu = std::ptr::read_unaligned(src_su.add(cg * 4) as *const u32);
                    *s1_u32.add(base_g + cg * 128) = wg;
                    *s1_u32.add(base_u + cg * 128) = wu;
                }

                let src_w = src_row.add(2 * s1_row_bytes);
                let dst_wu = w1_base.add(up_row * w1_row_bytes);
                let dst_wg = w1_base.add(gate_row * w1_row_bytes);
                let mut b = 0usize;
                while b + 4 <= h_b32 {
                    let lo = _mm512_loadu_si512(src_w.add(b * 32) as *const __m512i);
                    let hi = _mm512_loadu_si512(src_w.add(b * 32 + 64) as *const __m512i);
                    let g512 = _mm512_permutex2var_epi64(lo, idx_g512, hi);
                    let u512 = _mm512_permutex2var_epi64(lo, idx_u512, hi);
                    let dg = dst_wg.add(b * 16);
                    let du = dst_wu.add(b * 16);
                    if ((dg as usize) & 63) == 0 {
                        _mm512_stream_si512(dg as *mut __m512i, g512);
                    } else {
                        _mm512_storeu_si512(dg as *mut __m512i, g512);
                    }
                    if ((du as usize) & 63) == 0 {
                        _mm512_stream_si512(du as *mut __m512i, u512);
                    } else {
                        _mm512_storeu_si512(du as *mut __m512i, u512);
                    }
                    b += 4;
                }
                while b < h_b32 {
                    std::ptr::copy_nonoverlapping(src_w.add(b * 32), dst_wg.add(b * 16), 16);
                    std::ptr::copy_nonoverlapping(src_w.add(b * 32 + 16), dst_wu.add(b * 16), 16);
                    b += 1;
                }
            }
        }

        let dn_src_base = shard.down_ptr(global_eid);
        let h_col_off = shard.hidden_col_offset;
        let dn_fast_tiles = ((h_col_off + dn_r0) & 127) == 0 && ((dn_r1 - dn_r0) & 127) == 0;
        if dn_fast_tiles {
            let mut r_tile = dn_r0;
            while r_tile < dn_r1 {
                let gr0 = h_col_off + r_tile;
                let src_tile = dn_src_base.add(r_tile * dn_rb);
                let tile_d = gr0 >> 7;
                stream_swizzle_128_tile(src_tile, dn_rb, cg_cnt2, s2_u32.add((tile_d * cg_cnt2) * 128));
                for dr in 0..128 {
                    let gr = gr0 + dr;
                    let src_row = src_tile.add(dr * dn_rb);
                    stream_copy_bytes(w2_base.add(gr * w2_row_bytes), src_row.add(s2_row_bytes), w2_row_bytes);
                }
                r_tile += 128;
            }
        } else {
            for r in dn_r0..dn_r1 {
                let gr = h_col_off + r;
                let src_row = dn_src_base.add(r * dn_rb);
                let tile_d = gr >> 7;
                let q_d = (gr >> 5) & 3;
                let r32_d = gr & 31;
                let base_d = (tile_d * cg_cnt2) * 128 + r32_d * 4 + q_d;
                for cg in 0..cg_cnt2 {
                    let wd = std::ptr::read_unaligned(src_row.add(cg * 4) as *const u32);
                    *s2_u32.add(base_d + cg * 128) = wd;
                }
                stream_copy_bytes(w2_base.add(gr * w2_row_bytes), src_row.add(s2_row_bytes), w2_row_bytes);
            }
        }
        _mm_sfence();
    }
}

/// Unified multi-format 32-row-aligned repacker (`Mxfp4Block32`, `Nvfp4Block16`, `Mxfp8Block32`, `Nvfp4B12xBlock16`).
#[inline(never)]
pub unsafe fn repack_expert_node_range_to_b12x(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    node: usize,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let fmt = shard.expert_format(global_eid);
    let wire_fmt = fmt.gpu_wire_format();
    let eff_layout = if layout.fmt.gpu_wire_format() == wire_fmt {
        *layout
    } else {
        StageSlabLayout::for_format_ex(geom, wire_fmt, layout.tile_experts, layout.g1_cols)
    };
    unsafe {
        match fmt {
            ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => repack_expert_node_range_mxfp4_b12x_avx512(
                shard, geom, &eff_layout, global_eid, slot, slab_base, gu_r0, gu_r1, dn_r0, dn_r1,
            ),
            ExpertFormat::Nvfp4Block16 | ExpertFormat::Mxfp8Block32 => {
                repack_expert_node_range_row_mini_avx512(
                    shard, geom, fmt, &eff_layout, node, global_eid, slot, slab_base, gu_r0, gu_r1, dn_r0, dn_r1,
                )
            }
            ExpertFormat::Nvfp4B12xBlock16 => repack_expert_node_range_b12x_nvfp4_avx512(
                shard, geom, &eff_layout, node, global_eid, slot, slab_base, gu_r0, gu_r1, dn_r0, dn_r1,
            ),
        }
    }
}

/// Vectorized AVX-512 inverse of `repack_expert_node_range_b12x_nvfp4_avx512`:
/// Unswizzles CUTLASS 128x4 scales and interleaves 16B gate + 16B up weights directly into 8-NUMA RAM.
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_expert_node_range_b12x_nvfp4_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    slot: usize,
    slab_base: *const u8,
    dst_ram_off: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter = geom.inter;
    let h_b32 = h / 32;
    let meta_bytes = ExpertFormat::Nvfp4B12xBlock16.meta_bytes();
    let gu_rb = ExpertFormat::Nvfp4B12xBlock16.gate_up_row_bytes(h);
    let dn_rb = ExpertFormat::Nvfp4B12xBlock16.down_row_bytes(inter);
    let gu_total_this_node = shard.inter_per_node * gu_rb;
    let w1_rb = h / 2;
    let s1_rb = h / 16;
    let w2_rb = inter / 2;
    let s2_rb = inter / 16;
    let cg_cnt1 = s1_rb / 4;
    let cg_cnt2 = s2_rb / 4;

    unsafe {
        let slot_dst = shard.buf.ptr.add(dst_ram_off);
        let gu_dst_base = slot_dst.add(meta_bytes);
        let dn_dst_base = gu_dst_base.add(gu_total_this_node);

        if gu_r0 == 0 && dn_r0 == 0 {
            let g1_p = slab_base.add(layout.g1_off) as *const f32;
            let g2_p = slab_base.add(layout.g2_off) as *const f32;
            let (scale_up, scale_gu) = if layout.g1_cols == 1 {
                let s = *g1_p.add(slot);
                (s, s)
            } else {
                (*g1_p.add(slot * 2), *g1_p.add(slot * 2 + 1))
            };
            let scale_dn = *g2_p.add(slot);
            *(slot_dst as *mut Nvfp4ExpertMeta) = Nvfp4ExpertMeta {
                w13_amax: 0.0,
                w13_denom: 0.0,
                w2_amax: 0.0,
                w2_denom: 0.0,
                scale_gu,
                scale_dn,
                scale_up,
                _pad: [0; 9],
            };
        }

        let w1_base = slab_base.add(layout.w1_fp4_off + slot * (2 * inter) * w1_rb);
        let s1_u32 = (slab_base.add(layout.w1_bs_off) as *const u32)
            .add(slot * (((2 * inter) * s1_rb) / 4));
        let w2_base = slab_base.add(layout.w2_fp4_off + slot * h * w2_rb);
        let s2_u32 = (slab_base.add(layout.w2_bs_off) as *const u32)
            .add(slot * ((h * s2_rb) / 4));

        let i_col_off = shard.inter_col_offset;
        for r in gu_r0..gu_r1 {
            let up_row = i_col_off + r;
            let gate_row = inter + up_row;
            let dst_row = gu_dst_base.add(r * gu_rb);
            let dst_sg = dst_row;
            let dst_su = dst_row.add(s1_rb);

            let tile_u = up_row >> 7;
            let q_u = (up_row >> 5) & 3;
            let r32_u = up_row & 31;
            let base_u = (tile_u * cg_cnt1) * 128 + r32_u * 4 + q_u;

            let tile_g = gate_row >> 7;
            let q_g = (gate_row >> 5) & 3;
            let r32_g = gate_row & 31;
            let base_g = (tile_g * cg_cnt1) * 128 + r32_g * 4 + q_g;

            for cg in 0..cg_cnt1 {
                std::ptr::write_unaligned(
                    dst_sg.add(cg * 4) as *mut u32,
                    *s1_u32.add(base_g + cg * 128),
                );
                std::ptr::write_unaligned(
                    dst_su.add(cg * 4) as *mut u32,
                    *s1_u32.add(base_u + cg * 128),
                );
            }

            let dst_w = dst_row.add(2 * s1_rb);
            let src_wu = w1_base.add(up_row * w1_rb);
            let src_wg = w1_base.add(gate_row * w1_rb);
            let mut b = 0usize;
            while b + 4 <= h_b32 {
                let g0 = _mm_loadu_si128(src_wg.add((b + 0) * 16) as *const __m128i);
                let u0 = _mm_loadu_si128(src_wu.add((b + 0) * 16) as *const __m128i);
                let g1 = _mm_loadu_si128(src_wg.add((b + 1) * 16) as *const __m128i);
                let u1 = _mm_loadu_si128(src_wu.add((b + 1) * 16) as *const __m128i);
                let g2 = _mm_loadu_si128(src_wg.add((b + 2) * 16) as *const __m128i);
                let u2 = _mm_loadu_si128(src_wu.add((b + 2) * 16) as *const __m128i);
                let g3 = _mm_loadu_si128(src_wg.add((b + 3) * 16) as *const __m128i);
                let u3 = _mm_loadu_si128(src_wu.add((b + 3) * 16) as *const __m128i);
                let out0 = _mm512_inserti32x4::<3>(
                    _mm512_inserti32x4::<2>(
                        _mm512_inserti32x4::<1>(_mm512_castsi128_si512(g0), u0),
                        g1,
                    ),
                    u1,
                );
                let out1 = _mm512_inserti32x4::<3>(
                    _mm512_inserti32x4::<2>(
                        _mm512_inserti32x4::<1>(_mm512_castsi128_si512(g2), u2),
                        g3,
                    ),
                    u3,
                );
                _mm512_storeu_si512(dst_w.add(b * 32) as *mut __m512i, out0);
                _mm512_storeu_si512(dst_w.add(b * 32 + 64) as *mut __m512i, out1);
                b += 4;
            }
            while b < h_b32 {
                std::ptr::copy_nonoverlapping(src_wg.add(b * 16), dst_w.add(b * 32), 16);
                std::ptr::copy_nonoverlapping(src_wu.add(b * 16), dst_w.add(b * 32 + 16), 16);
                b += 1;
            }
        }

        let h_col_off = shard.hidden_col_offset;
        for r in dn_r0..dn_r1 {
            let gr = h_col_off + r;
            let dst_row = dn_dst_base.add(r * dn_rb);
            let tile_d = gr >> 7;
            let q_d = (gr >> 5) & 3;
            let r32_d = gr & 31;
            let base_d = (tile_d * cg_cnt2) * 128 + r32_d * 4 + q_d;
            for cg in 0..cg_cnt2 {
                std::ptr::write_unaligned(
                    dst_row.add(cg * 4) as *mut u32,
                    *s2_u32.add(base_d + cg * 128),
                );
            }
            let mut src_p = w2_base.add(gr * w2_rb);
            let mut dst_p = dst_row.add(s2_rb);
            let mut rem = w2_rb;
            while rem >= 64 {
                let v = _mm512_loadu_si512(src_p as *const __m512i);
                _mm512_storeu_si512(dst_p as *mut __m512i, v);
                src_p = src_p.add(64);
                dst_p = dst_p.add(64);
                rem -= 64;
            }
            if rem > 0 {
                std::ptr::copy_nonoverlapping(src_p, dst_p, rem);
            }
        }
    }
}

/// Exact inverse of `repack_expert_node_range_to_b12x`: scatters a GPU-layout expert from `slab_base`
/// (`slot`) back into `shard.buf` at byte offset `dst_ram_off` across all 3 `ExpertFormat`s
/// (used by Stage 1.4 Scheme A VRAM-exclusive bidirectional D2H eviction -> 8-NUMA RAM!).
#[inline(never)]
pub unsafe fn unpack_expert_node_range_from_slab(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    fmt: ExpertFormat,
    tile_experts: usize,
    slot: usize,
    slab_base: *const u8,
    dst_ram_off: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    unsafe {
        unpack_expert_node_range_from_slab_ex(
            shard, geom, fmt, tile_experts, 2, slot, slab_base, dst_ram_off, gu_r0, gu_r1, dn_r0, dn_r1,
        );
    }
}

#[inline(never)]
pub unsafe fn unpack_expert_node_range_from_slab_ex(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    fmt: ExpertFormat,
    tile_experts: usize,
    g1_cols: usize,
    slot: usize,
    slab_base: *const u8,
    dst_ram_off: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let wire_fmt = fmt.gpu_wire_format();
    let host_fmt = if fmt == ExpertFormat::Mxfp4Block32 && !shard.escape_dyn.is_empty() {
        let nl = shard.layer_ram_base.len().max(1);
        let e_per_l = (shard.expert_fmt.len() / nl).max(1);
        let mut l_match = 0usize;
        for l in 0..nl {
            if shard.layer_ram_slots[l] > 0 && shard.layer_ram_base[l] <= dst_ram_off {
                l_match = l;
            }
        }
        shard.expert_fmt[(l_match * e_per_l).min(shard.expert_fmt.len() - 1)]
    } else {
        fmt
    };
    let layout = StageSlabLayout::for_format_ex(geom, wire_fmt, tile_experts, g1_cols);
    let h = geom.hidden;
    let inter = geom.inter;
    let meta_bytes = host_fmt.meta_bytes();
    let gu_rb = host_fmt.gate_up_row_bytes(h);
    let dn_rb = host_fmt.down_row_bytes(inter);
    let gu_total_this_node = shard.inter_per_node * gu_rb;

    unsafe {
        let slot_dst = shard.buf.ptr.add(dst_ram_off);
        let gu_dst_base = slot_dst.add(meta_bytes);
        let dn_dst_base = gu_dst_base.add(gu_total_this_node);

        match host_fmt {
            ExpertFormat::Nvfp4Block16 | ExpertFormat::Mxfp8Block32 => {
                let h_b32 = h / 32;
                let (w1_rb, s1_rb, w2_rb, s2_rb, chunk_b) = if fmt == ExpertFormat::Nvfp4Block16 {
                    (h / 2, h / 16, inter / 2, inter / 16, 16usize)
                } else {
                    (h, h / 32, inter, inter / 32, 32usize)
                };
                if fmt == ExpertFormat::Nvfp4Block16 && gu_r0 == 0 && dn_r0 == 0 {
                    let te = layout.tile_experts;
                    let g1_p = slab_base.add(layout.g1_off) as *const f32;
                    let g2_p = slab_base.add(layout.g2_off) as *const f32;
                    let a13 = *g1_p.add(slot);
                    let d13 = *g1_p.add(te + slot);
                    let a2 = *g2_p.add(slot);
                    let d2 = *g2_p.add(te + slot);
                    *(slot_dst as *mut Nvfp4ExpertMeta) = Nvfp4ExpertMeta {
                        w13_amax: a13,
                        w13_denom: d13,
                        w2_amax: a2,
                        w2_denom: d2,
                        scale_gu: a13 / d13,
                        scale_dn: a2 / d2,
                        scale_up: 0.0,
                        _pad: [0; 9],
                    };
                }

                let w1_base = slab_base.add(layout.w1_fp4_off + slot * (2 * inter) * w1_rb);
                let s1_base = slab_base.add(layout.w1_bs_off + slot * (2 * inter) * s1_rb);
                let w2_base = slab_base.add(layout.w2_fp4_off + slot * h * w2_rb);
                let s2_base = slab_base.add(layout.w2_bs_off + slot * h * s2_rb);

                let i_col_off = shard.inter_col_offset;
                for r in gu_r0..gu_r1 {
                    let gr = i_col_off + r;
                    let dst_row = gu_dst_base.add(r * gu_rb);
                    std::ptr::copy_nonoverlapping(s1_base.add((2 * gr) * s1_rb), dst_row, s1_rb);
                    std::ptr::copy_nonoverlapping(s1_base.add((2 * gr + 1) * s1_rb), dst_row.add(s1_rb), s1_rb);
                    let dst_w = dst_row.add(2 * s1_rb);
                    let src_wg = w1_base.add((2 * gr) * w1_rb);
                    let src_wu = w1_base.add((2 * gr + 1) * w1_rb);
                    for b in 0..h_b32 {
                        std::ptr::copy_nonoverlapping(src_wg.add(b * chunk_b), dst_w.add(b * 2 * chunk_b), chunk_b);
                        std::ptr::copy_nonoverlapping(
                            src_wu.add(b * chunk_b),
                            dst_w.add(b * 2 * chunk_b + chunk_b),
                            chunk_b,
                        );
                    }
                }

                let h_col_off = shard.hidden_col_offset;
                for r in dn_r0..dn_r1 {
                    let gr = h_col_off + r;
                    let dst_row = dn_dst_base.add(r * dn_rb);
                    std::ptr::copy_nonoverlapping(s2_base.add(gr * s2_rb), dst_row, s2_rb);
                    std::ptr::copy_nonoverlapping(w2_base.add(gr * w2_rb), dst_row.add(s2_rb), w2_rb);
                }
            }
            ExpertFormat::Nvfp4B12xBlock16 => {
                unpack_expert_node_range_b12x_nvfp4_avx512(
                    shard, geom, &layout, slot, slab_base, dst_ram_off, gu_r0, gu_r1, dn_r0, dn_r1,
                );
            }
            ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                let is_s2b = host_fmt == ExpertFormat::Mxfp4Scale2b;
                let h_blks = h / 32;
                let i_blks = inter / 32;
                let s2b_gu_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_blks);
                let s2b_dn_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(i_blks);
                let gu_w_off = if is_s2b {
                    ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h)
                } else {
                    2 * h_blks
                };
                let dn_w_off = if is_s2b {
                    ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(inter)
                } else {
                    i_blks
                };
                let nt1 = (2 * inter) / 256;
                let kt1 = h / 128;
                let nt2 = h / 256;
                let kt2 = inter / 128;

                let w1_src = (slab_base.add(layout.w1_fp4_off) as *const u32).add(slot * nt1 * kt1 * 4096);
                let s1_src = (slab_base.add(layout.w1_bs_off) as *const u32).add(slot * nt1 * kt1 * 256);
                let w2_src = (slab_base.add(layout.w2_fp4_off) as *const u32).add(slot * nt2 * kt2 * 4096);
                let s2_src = (slab_base.add(layout.w2_bs_off) as *const u32).add(slot * nt2 * kt2 * 256);

                let up_row_base = shard.inter_col_offset;
                let gate_row_base = inter + up_row_base;
                let gu_end = gu_r1.min(shard.inter_per_node);
                let unpack_gu_single_row = |r: usize| {
                    let r_u = up_row_base + r;
                    let nt_u = r_u >> 8;
                    let n8c_u = (r_u & 255) >> 5;
                    let n8_u = (r_u & 31) >> 3;
                    let r8_u = r_u & 7;

                    let r_g = gate_row_base + r;
                    let nt_g = r_g >> 8;
                    let n8c_g = (r_g & 255) >> 5;
                    let n8_g = (r_g & 31) >> 3;
                    let r8_g = r_g & 7;

                    let rp = gu_dst_base.add(r * gu_rb);
                    let mut sg_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    let mut su_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    for kt in 0..kt1 {
                        let sg_w = *s1_src.add((nt_g * kt1 + kt) * 256 + (r_g & 255));
                        let su_w = *s1_src.add((nt_u * kt1 + kt) * 256 + (r_u & 255));
                        if is_s2b {
                            std::ptr::write_unaligned(sg_tmp.as_mut_ptr().add(kt * 4) as *mut u32, sg_w);
                            std::ptr::write_unaligned(su_tmp.as_mut_ptr().add(kt * 4) as *mut u32, su_w);
                        } else {
                            std::ptr::write_unaligned(rp.add(kt * 4) as *mut u32, sg_w);
                            std::ptr::write_unaligned(rp.add(h_blks + kt * 4) as *mut u32, su_w);
                        }
                        let tile_u_kt = w1_src.add((nt_u * kt1 + kt) * 4096 + (n8c_u << 7));
                        let tile_g_kt = w1_src.add((nt_g * kt1 + kt) * 4096 + (n8c_g << 7));
                        let wp = rp.add(gu_w_off + kt * 128);
                        for k32 in 0..4usize {
                            let bo = k32 * 32;
                            let base_u = (k32 << 10) + (r8_u << 4) + n8_u;
                            let base_g = (k32 << 10) + (r8_g << 4) + n8_g;
                            for w4 in 0..4usize {
                                std::ptr::write_unaligned(
                                    wp.add(bo + w4 * 4) as *mut u32,
                                    *tile_g_kt.add(base_g + w4 * 4),
                                );
                                std::ptr::write_unaligned(
                                    wp.add(bo + 16 + w4 * 4) as *mut u32,
                                    *tile_u_kt.add(base_u + w4 * 4),
                                );
                            }
                        }
                    }
                    if is_s2b {
                        let hdr_slice = std::slice::from_raw_parts_mut(rp, gu_w_off);
                        hdr_slice.fill(0);
                        encode_ue8m0_s2b_vec(&sg_tmp[..h_blks], &mut hdr_slice[..s2b_gu_vec_b], |esc| {
                            shard.alloc_escape_dyn(esc)
                        });
                        encode_ue8m0_s2b_vec(
                            &su_tmp[..h_blks],
                            &mut hdr_slice[s2b_gu_vec_b..2 * s2b_gu_vec_b],
                            |esc| shard.alloc_escape_dyn(esc),
                        );
                    }
                };

                if is_s2b {
                    for r in gu_r0.min(gu_end)..gu_end {
                        unpack_gu_single_row(r);
                    }
                } else {
                    let mut rb = gu_r0.min(gu_end);
                    while rb < gu_end && (((up_row_base + rb) & 31) != 0 || ((gate_row_base + rb) & 31) != 0) {
                        unpack_gu_single_row(rb);
                        rb += 1;
                    }
                    while rb + 32 <= gu_end {
                        let r_u0 = up_row_base + rb;
                        let nt_u = r_u0 >> 8;
                        let n8c_u = (r_u0 & 255) >> 5;
                        let w_blk_u = n8c_u << 7;
                        let s_blk_u = n8c_u << 5;

                        let r_g0 = gate_row_base + rb;
                        let nt_g = r_g0 >> 8;
                        let n8c_g = (r_g0 & 255) >> 5;
                        let w_blk_g = n8c_g << 7;
                        let s_blk_g = n8c_g << 5;

                        for kt in 0..kt1 {
                            let s_src_u = s1_src.add((nt_u * kt1 + kt) * 256 + s_blk_u);
                            let s_src_g = s1_src.add((nt_g * kt1 + kt) * 256 + s_blk_g);
                            let s_off_g = kt * 4;
                            let s_off_u = h_blks + kt * 4;
                            for j in 0..32 {
                                let rp = gu_dst_base.add((rb + j) * gu_rb);
                                std::ptr::write_unaligned(rp.add(s_off_g) as *mut u32, *s_src_g.add(j));
                                std::ptr::write_unaligned(rp.add(s_off_u) as *mut u32, *s_src_u.add(j));
                            }
                            let tile_u_kt = w1_src.add((nt_u * kt1 + kt) * 4096 + w_blk_u);
                            let tile_g_kt = w1_src.add((nt_g * kt1 + kt) * 4096 + w_blk_g);
                            for r8 in 0..8usize {
                                let p0 = gu_dst_base.add((rb + r8) * gu_rb + 2 * h_blks + kt * 128);
                                let p1 = gu_dst_base.add((rb + r8 + 8) * gu_rb + 2 * h_blks + kt * 128);
                                let p2 = gu_dst_base.add((rb + r8 + 16) * gu_rb + 2 * h_blks + kt * 128);
                                let p3 = gu_dst_base.add((rb + r8 + 24) * dn_rb.min(0) + (rb + r8 + 24) * gu_rb - (rb + r8 + 24) * dn_rb.min(0) + 2 * h_blks + kt * 128);
                                let row_off = r8 << 4;
                                for k32 in 0..4usize {
                                    let bo = k32 * 32;
                                    let k_off = (k32 << 10) + row_off;
                                    let gs = tile_g_kt.add(k_off);
                                    let us = tile_u_kt.add(k_off);
                                    let rows = [p0.add(bo), p1.add(bo), p2.add(bo), p3.add(bo)];
                                    for w4 in 0..4usize {
                                        for r_i in 0..4usize {
                                            std::ptr::write_unaligned(rows[r_i].add(w4 * 4) as *mut u32, *gs.add(w4 * 4 + r_i));
                                            std::ptr::write_unaligned(
                                                rows[r_i].add(16 + w4 * 4) as *mut u32,
                                                *us.add(w4 * 4 + r_i),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        rb += 32;
                    }
                    while rb < gu_end {
                        unpack_gu_single_row(rb);
                        rb += 1;
                    }
                }

                let dn_row_base = shard.hidden_col_offset;
                let dn_end = dn_r1.min(shard.hidden_per_node);
                let unpack_dn_single_row = |r: usize| {
                    let row = dn_row_base + r;
                    let nt = row >> 8;
                    let n8c = (row & 255) >> 5;
                    let n8 = (row & 31) >> 3;
                    let r8 = row & 7;
                    let rp = dn_dst_base.add(r * dn_rb);
                    let mut sd_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    for kt in 0..kt2 {
                        let sd_w = *s2_src.add((nt * kt2 + kt) * 256 + (row & 255));
                        if is_s2b {
                            std::ptr::write_unaligned(sd_tmp.as_mut_ptr().add(kt * 4) as *mut u32, sd_w);
                        } else {
                            std::ptr::write_unaligned(rp.add(kt * 4) as *mut u32, sd_w);
                        }
                        let tile_kt = w2_src.add((nt * kt2 + kt) * 4096 + (n8c << 7));
                        let wp = rp.add(dn_w_off + kt * 64);
                        for k32 in 0..4usize {
                            let bo = k32 * 16;
                            let base_d = (k32 << 10) + (r8 << 4) + n8;
                            for w4 in 0..4usize {
                                std::ptr::write_unaligned(
                                    wp.add(bo + w4 * 4) as *mut u32,
                                    *tile_kt.add(base_d + w4 * 4),
                                );
                            }
                        }
                    }
                    if is_s2b {
                        let hdr_slice = std::slice::from_raw_parts_mut(rp, dn_w_off);
                        hdr_slice.fill(0);
                        encode_ue8m0_s2b_vec(&sd_tmp[..i_blks], &mut hdr_slice[..s2b_dn_vec_b], |esc| {
                            shard.alloc_escape_dyn(esc)
                        });
                    }
                };

                if is_s2b {
                    for r in dn_r0.min(dn_end)..dn_end {
                        unpack_dn_single_row(r);
                    }
                } else {
                    let mut rb = dn_r0.min(dn_end);
                    while rb < dn_end && ((dn_row_base + rb) & 31) != 0 {
                        unpack_dn_single_row(rb);
                        rb += 1;
                    }
                    while rb + 32 <= dn_end {
                        let row0 = dn_row_base + rb;
                        let nt = row0 >> 8;
                        let n8c = (row0 & 255) >> 5;
                        let w_blk = n8c << 7;
                        let s_blk = n8c << 5;
                        for kt in 0..kt2 {
                            let s_src = s2_src.add((nt * kt2 + kt) * 256 + s_blk);
                            let s_off = kt * 4;
                            for j in 0..32 {
                                let rp = dn_dst_base.add((rb + j) * dn_rb);
                                std::ptr::write_unaligned(rp.add(s_off) as *mut u32, *s_src.add(j));
                            }
                            let tile_kt = w2_src.add((nt * kt2 + kt) * 4096 + w_blk);
                            for r8 in 0..8usize {
                                let p0 = dn_dst_base.add((rb + r8) * dn_rb + i_blks + kt * 64);
                                let p1 = dn_dst_base.add((rb + r8 + 8) * dn_rb + i_blks + kt * 64);
                                let p2 = dn_dst_base.add((rb + r8 + 16) * dn_rb + i_blks + kt * 64);
                                let p3 = dn_dst_base.add((rb + r8 + 24) * dn_rb + i_blks + kt * 64);
                                let row_off = r8 << 4;
                                for k32 in 0..4usize {
                                    let bo = k32 * 16;
                                    let k_off = (k32 << 10) + row_off;
                                    let ds = tile_kt.add(k_off);
                                    let rows = [p0.add(bo), p1.add(bo), p2.add(bo), p3.add(bo)];
                                    for w4 in 0..4usize {
                                        for r_i in 0..4usize {
                                            std::ptr::write_unaligned(rows[r_i].add(w4 * 4) as *mut u32, *ds.add(w4 * 4 + r_i));
                                        }
                                    }
                                }
                            }
                        }
                        rb += 32;
                    }
                    while rb < dn_end {
                        unpack_dn_single_row(rb);
                        rb += 1;
                    }
                }
            }
        }
    }
}


/// Repack one expert's TP-sharded MXFP4 `b12x` W4A8 slice (`tp_rank` of `tp_world`) from all
/// NUMA `shards` directly into `slab_base` at `slot`.
///
/// Supports BOTH:
/// - Standard `256x128` swizzle (`inter_shard % 128 == 0`: TP1 `2304`, TP2 `1152`)
/// - Compact `n64_repack` (`inter_shard % 128 == 64`: TP4 `576`)
/// Works with ANY host NUMA sharding (1-NUMA, 2-NUMA, 4-NUMA, 8-NUMA) using the existing XFW1 pool!
/// Parallel-safe per-shard, per-row-range TP-sharded MXFP4 `b12x` repacker (`gu_r0..gu_r1`, `dn_r0..dn_r1`
/// must be multiples of 32 within `shard.inter_per_node` / `shard.hidden_per_node`).
/// Every 32-row block writes to strictly disjoint 64B-aligned output cache lines in both `256x128` and `n64_repack`.
#[inline(never)]
pub unsafe fn repack_expert_tp_slice_shard_range_mxfp4_b12x(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    tp_world: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    debug_assert!(tp_world >= 1 && tp_rank < tp_world);
    let inter_shard = geom.inter / tp_world;
    debug_assert_eq!(inter_shard * tp_world, geom.inter);
    debug_assert_eq!(layout.inter, inter_shard);
    debug_assert_eq!(layout.hidden, geom.hidden);
    unsafe {
        if inter_shard % 128 == 0 {
            repack_expert_tp_slice_mxfp4_b12x_256_avx512(
                shard, geom, layout, global_eid, slot, slab_base, tp_rank, inter_shard, gu_r0, gu_r1, dn_r0, dn_r1,
            );
        } else {
            repack_expert_tp_slice_mxfp4_b12x_n64_avx512(
                shard, geom, layout, global_eid, slot, slab_base, tp_rank, inter_shard, gu_r0, gu_r1, dn_r0, dn_r1,
            );
        }
    }
}

pub unsafe fn repack_expert_tp_slice_mxfp4_b12x(
    shards: &[NodeWeightShard],
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    tp_world: usize,
) {
    for shard in shards {
        unsafe {
            repack_expert_tp_slice_shard_range_mxfp4_b12x(
                shard, geom, layout, global_eid, slot, slab_base, tp_rank, tp_world,
                0, shard.inter_per_node, 0, shard.hidden_per_node,
            );
        }
    }
}

/// Multi-format TP-sharded `b12x` single-shard range repacker (`Mxfp4Block32`/`Mxfp4Scale2b` & `Nvfp4B12xBlock16`).
pub unsafe fn repack_expert_tp_slice_shard_range_b12x_ex(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    tp_world: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    debug_assert!(tp_world >= 1 && tp_rank < tp_world);
    let inter_shard = geom.inter / tp_world;
    debug_assert_eq!(inter_shard * tp_world, geom.inter);
    let fmt = shard.expert_format(global_eid);
    let wire_fmt = fmt.gpu_wire_format();
    let slice_geom = MoeGeometry { inter: inter_shard, ..geom };
    let eff_layout = if layout.fmt.gpu_wire_format() == wire_fmt && layout.inter == inter_shard {
        *layout
    } else {
        StageSlabLayout::for_tp_slice_ex(fmt, slice_geom, layout.tile_experts, layout.g1_cols)
    };
    unsafe {
        match fmt {
            ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                repack_expert_tp_slice_shard_range_mxfp4_b12x(
                    shard, geom, &eff_layout, global_eid, slot, slab_base,
                    tp_rank, tp_world, gu_r0, gu_r1, dn_r0, dn_r1,
                );
            }
            ExpertFormat::Nvfp4B12xBlock16 | ExpertFormat::Nvfp4Block16 => {
                repack_expert_tp_slice_shard_range_nvfp4_b12x_avx512(
                    shard, geom, &eff_layout, global_eid, slot, slab_base,
                    tp_rank, inter_shard, gu_r0, gu_r1, dn_r0, dn_r1,
                );
            }
            ExpertFormat::Mxfp8Block32 => {
                assert_eq!(tp_world, 1, "TP > 1 slicing is not implemented for Mxfp8Block32");
                repack_expert_node_range_to_b12x(
                    shard, geom, &eff_layout,
                    if shard.inter_col_offset == 0 { 0 } else { 1 },
                    global_eid, slot, slab_base, gu_r0, gu_r1, dn_r0, dn_r1,
                );
            }
        }
    }
}

/// Multi-format TP-sharded `b12x` full-expert repacker across all NUMA `shards`.
pub unsafe fn repack_expert_tp_slice_b12x_ex(
    shards: &[NodeWeightShard],
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    tp_world: usize,
) {
    for shard in shards {
        unsafe {
            repack_expert_tp_slice_shard_range_b12x_ex(
                shard, geom, layout, global_eid, slot, slab_base, tp_rank, tp_world,
                0, shard.inter_per_node, 0, shard.hidden_per_node,
            );
        }
    }
}

/// AVX-512 zero-RFO TP-sliced `Nvfp4B12xBlock16` repacker (`I_shard = I / tp_world`, `H` unsharded).
/// Global expert outer scales `g1`/`g2` are written **verbatim** (NEVER divided by `tp_world`).
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn repack_expert_tp_slice_shard_range_nvfp4_b12x_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    inter_shard: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter_full = geom.inter;
    let h_b32 = h / 32;
    let gu_rb = ExpertFormat::Nvfp4B12xBlock16.gate_up_row_bytes(h);
    let dn_rb = ExpertFormat::Nvfp4B12xBlock16.down_row_bytes(inter_full);

    let i_start = tp_rank * inter_shard;
    let i_end = i_start + inter_shard;

    let w1_row_bytes = h / 2;
    let s1_row_bytes = h / 16;
    let w2_row_bytes = inter_shard / 2;
    let s2_row_bytes = inter_shard / 16;
    let s2_full_bytes = inter_full / 16;
    let s2_col_off = i_start / 16;
    let w2_col_off = i_start / 2;

    let cg_cnt1 = s1_row_bytes / 4;
    let cg_cnt2 = s2_row_bytes / 4;

    let w1_exp_bytes = (2 * inter_shard) * w1_row_bytes;
    let s1_exp_words = ((2 * inter_shard) * s1_row_bytes) / 4;
    let w2_exp_bytes = h * w2_row_bytes;
    let s2_exp_words = (h * s2_row_bytes) / 4;

    unsafe {
        if shard.inter_col_offset == 0 && gu_r0 == 0 && dn_r0 == 0 {
            let meta = shard.nvfp4_meta(global_eid);
            let g1_p = slab_base.add(layout.g1_off) as *mut f32;
            let g2_p = slab_base.add(layout.g2_off) as *mut f32;
            if layout.g1_cols == 1 {
                *g1_p.add(slot) = meta.effective_scale_up();
            } else {
                *g1_p.add(slot * 2) = meta.effective_scale_up();
                *g1_p.add(slot * 2 + 1) = meta.scale_gu;
            }
            *g2_p.add(slot) = meta.scale_dn;
        }

        let w1_base = slab_base.add(layout.w1_fp4_off + slot * w1_exp_bytes);
        let s1_u32 = (slab_base.add(layout.w1_bs_off) as *mut u32).add(slot * s1_exp_words);
        let w2_base = slab_base.add(layout.w2_fp4_off + slot * w2_exp_bytes);
        let s2_u32 = (slab_base.add(layout.w2_bs_off) as *mut u32).add(slot * s2_exp_words);

        #[inline(always)]
        unsafe fn stream_swizzle_128_tile_tp(
            src_tile_base: *const u8, row_stride: usize, cg_cnt: usize, dst_tile_u32: *mut u32,
        ) {
            unsafe {
                let mut cg = 0usize;
                while cg + 4 <= cg_cnt {
                    let off = cg * 4;
                    let d0 = dst_tile_u32.add((cg + 0) * 128);
                    let d1 = dst_tile_u32.add((cg + 1) * 128);
                    let d2 = dst_tile_u32.add((cg + 2) * 128);
                    let d3 = dst_tile_u32.add((cg + 3) * 128);
                    let mut r32 = 0usize;
                    while r32 < 32 {
                        let mut c0 = [std::mem::zeroed::<__m128i>(); 4];
                        let mut c1 = [std::mem::zeroed::<__m128i>(); 4];
                        let mut c2 = [std::mem::zeroed::<__m128i>(); 4];
                        let mut c3 = [std::mem::zeroed::<__m128i>(); 4];
                        for k in 0..4 {
                            let rr = r32 + k;
                            let v0 = _mm_loadu_si128(src_tile_base.add(rr * row_stride + off) as *const __m128i);
                            let v1 = _mm_loadu_si128(src_tile_base.add((rr + 32) * row_stride + off) as *const __m128i);
                            let v2 = _mm_loadu_si128(src_tile_base.add((rr + 64) * row_stride + off) as *const __m128i);
                            let v3 = _mm_loadu_si128(src_tile_base.add((rr + 96) * row_stride + off) as *const __m128i);
                            let t0 = _mm_unpacklo_epi32(v0, v1);
                            let t1 = _mm_unpacklo_epi32(v2, v3);
                            let t2 = _mm_unpackhi_epi32(v0, v1);
                            let t3 = _mm_unpackhi_epi32(v2, v3);
                            c0[k] = _mm_unpacklo_epi64(t0, t1);
                            c1[k] = _mm_unpackhi_epi64(t0, t1);
                            c2[k] = _mm_unpacklo_epi64(t2, t3);
                            c3[k] = _mm_unpackhi_epi64(t2, t3);
                        }
                        let pack512 = |arr: [__m128i; 4]| -> __m512i {
                            _mm512_inserti32x4::<3>(
                                _mm512_inserti32x4::<2>(
                                    _mm512_inserti32x4::<1>(_mm512_castsi128_si512(arr[0]), arr[1]),
                                    arr[2],
                                ),
                                arr[3],
                            )
                        };
                        let (z0, z1, z2, z3) = (pack512(c0), pack512(c1), pack512(c2), pack512(c3));
                        let (p0, p1, p2, p3) = (d0.add(r32 * 4), d1.add(r32 * 4), d2.add(r32 * 4), d3.add(r32 * 4));
                        if ((p0 as usize) & 63) == 0 {
                            _mm512_stream_si512(p0 as *mut __m512i, z0);
                            _mm512_stream_si512(p1 as *mut __m512i, z1);
                            _mm512_stream_si512(p2 as *mut __m512i, z2);
                            _mm512_stream_si512(p3 as *mut __m512i, z3);
                        } else {
                            _mm512_storeu_si512(p0 as *mut __m512i, z0);
                            _mm512_storeu_si512(p1 as *mut __m512i, z1);
                            _mm512_storeu_si512(p2 as *mut __m512i, z2);
                            _mm512_storeu_si512(p3 as *mut __m512i, z3);
                        }
                        r32 += 4;
                    }
                    cg += 4;
                }
                while cg < cg_cnt {
                    let off = cg * 4;
                    let d = dst_tile_u32.add(cg * 128);
                    let mut r32 = 0usize;
                    while r32 < 32 {
                        let mut buf = [0u32; 16];
                        for k in 0..4 {
                            let rr = r32 + k;
                            buf[k * 4 + 0] = std::ptr::read_unaligned(src_tile_base.add(rr * row_stride + off) as *const u32);
                            buf[k * 4 + 1] = std::ptr::read_unaligned(src_tile_base.add((rr + 32) * row_stride + off) as *const u32);
                            buf[k * 4 + 2] = std::ptr::read_unaligned(src_tile_base.add((rr + 64) * row_stride + off) as *const u32);
                            buf[k * 4 + 3] = std::ptr::read_unaligned(src_tile_base.add((rr + 96) * row_stride + off) as *const u32);
                        }
                        let z = _mm512_loadu_si512(buf.as_ptr() as *const __m512i);
                        let p = d.add(r32 * 4);
                        if ((p as usize) & 63) == 0 {
                            _mm512_stream_si512(p as *mut __m512i, z);
                        } else {
                            _mm512_storeu_si512(p as *mut __m512i, z);
                        }
                        r32 += 4;
                    }
                    cg += 1;
                }
            }
        }

        let idx_g512 = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        let idx_u512 = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);

        let sh_lo = shard.inter_col_offset;
        let ov_lo = (sh_lo + gu_r0.min(shard.inter_per_node)).max(i_start);
        let ov_hi = (sh_lo + gu_r1.min(shard.inter_per_node)).min(i_end);
        if ov_lo < ov_hi {
            let gu_src_base = shard.gate_up_ptr(global_eid);
            let gu_fast_tiles = ((ov_lo - i_start) & 127) == 0 && ((ov_hi - ov_lo) & 127) == 0 && (inter_shard & 127) == 0;
            if gu_fast_tiles {
                let mut rg_tile = ov_lo;
                while rg_tile < ov_hi {
                    let rb0 = rg_tile - sh_lo;
                    let up_row0 = rg_tile - i_start;
                    let gate_row0 = inter_shard + up_row0;
                    let src_tile = gu_src_base.add(rb0 * gu_rb);
                    stream_swizzle_128_tile_tp(src_tile, gu_rb, cg_cnt1, s1_u32.add(((gate_row0 >> 7) * cg_cnt1) * 128));
                    stream_swizzle_128_tile_tp(src_tile.add(s1_row_bytes), gu_rb, cg_cnt1, s1_u32.add(((up_row0 >> 7) * cg_cnt1) * 128));
                    for dr in 0..128 {
                        let src_w = src_tile.add(dr * gu_rb + 2 * s1_row_bytes);
                        let dst_wu = w1_base.add((up_row0 + dr) * w1_row_bytes);
                        let dst_wg = w1_base.add((gate_row0 + dr) * w1_row_bytes);
                        let mut b = 0usize;
                        while b + 4 <= h_b32 {
                            let lo = _mm512_loadu_si512(src_w.add(b * 32) as *const __m512i);
                            let hi = _mm512_loadu_si512(src_w.add(b * 32 + 64) as *const __m512i);
                            let g512 = _mm512_permutex2var_epi64(lo, idx_g512, hi);
                            let u512 = _mm512_permutex2var_epi64(lo, idx_u512, hi);
                            let (dg, du) = (dst_wg.add(b * 16), dst_wu.add(b * 16));
                            if ((dg as usize) & 63) == 0 { _mm512_stream_si512(dg as *mut __m512i, g512); } else { _mm512_storeu_si512(dg as *mut __m512i, g512); }
                            if ((du as usize) & 63) == 0 { _mm512_stream_si512(du as *mut __m512i, u512); } else { _mm512_storeu_si512(du as *mut __m512i, u512); }
                            b += 4;
                        }
                        while b < h_b32 {
                            std::ptr::copy_nonoverlapping(src_w.add(b * 32), dst_wg.add(b * 16), 16);
                            std::ptr::copy_nonoverlapping(src_w.add(b * 32 + 16), dst_wu.add(b * 16), 16);
                            b += 1;
                        }
                    }
                    rg_tile += 128;
                }
            } else {
                for rg in ov_lo..ov_hi {
                    let rb = rg - sh_lo;
                    let up_row = rg - i_start;
                    let gate_row = inter_shard + up_row;
                    let src_row = gu_src_base.add(rb * gu_rb);
                    let (src_sg, src_su) = (src_row, src_row.add(s1_row_bytes));
                    let base_u = ((up_row >> 7) * cg_cnt1) * 128 + (up_row & 31) * 4 + ((up_row >> 5) & 3);
                    let base_g = ((gate_row >> 7) * cg_cnt1) * 128 + (gate_row & 31) * 4 + ((gate_row >> 5) & 3);
                    for cg in 0..cg_cnt1 {
                        *s1_u32.add(base_g + cg * 128) = std::ptr::read_unaligned(src_sg.add(cg * 4) as *const u32);
                        *s1_u32.add(base_u + cg * 128) = std::ptr::read_unaligned(src_su.add(cg * 4) as *const u32);
                    }
                    let src_w = src_row.add(2 * s1_row_bytes);
                    let dst_wu = w1_base.add(up_row * w1_row_bytes);
                    let dst_wg = w1_base.add(gate_row * w1_row_bytes);
                    let mut b = 0usize;
                    while b + 4 <= h_b32 {
                        let lo = _mm512_loadu_si512(src_w.add(b * 32) as *const __m512i);
                        let hi = _mm512_loadu_si512(src_w.add(b * 32 + 64) as *const __m512i);
                        let g512 = _mm512_permutex2var_epi64(lo, idx_g512, hi);
                        let u512 = _mm512_permutex2var_epi64(lo, idx_u512, hi);
                        let (dg, du) = (dst_wg.add(b * 16), dst_wu.add(b * 16));
                        if ((dg as usize) & 63) == 0 { _mm512_stream_si512(dg as *mut __m512i, g512); } else { _mm512_storeu_si512(dg as *mut __m512i, g512); }
                        if ((du as usize) & 63) == 0 { _mm512_stream_si512(du as *mut __m512i, u512); } else { _mm512_storeu_si512(du as *mut __m512i, u512); }
                        b += 4;
                    }
                    while b < h_b32 {
                        std::ptr::copy_nonoverlapping(src_w.add(b * 32), dst_wg.add(b * 16), 16);
                        std::ptr::copy_nonoverlapping(src_w.add(b * 32 + 16), dst_wu.add(b * 16), 16);
                        b += 1;
                    }
                }
            }
        }

        let dn_lo = dn_r0.min(shard.hidden_per_node);
        let dn_hi = dn_r1.min(shard.hidden_per_node);
        if dn_lo < dn_hi {
            let dn_src_base = shard.down_ptr(global_eid);
            let h_col_off = shard.hidden_col_offset;
            let dn_fast_tiles = ((h_col_off + dn_lo) & 127) == 0 && ((dn_hi - dn_lo) & 127) == 0;
            if dn_fast_tiles {
                let mut r_tile = dn_lo;
                while r_tile < dn_hi {
                    let gr0 = h_col_off + r_tile;
                    let src_tile = dn_src_base.add(r_tile * dn_rb);
                    stream_swizzle_128_tile_tp(src_tile.add(s2_col_off), dn_rb, cg_cnt2, s2_u32.add(((gr0 >> 7) * cg_cnt2) * 128));
                    for dr in 0..128 {
                        let src_row = src_tile.add(dr * dn_rb);
                        stream_copy_bytes(w2_base.add((gr0 + dr) * w2_row_bytes), src_row.add(s2_full_bytes + w2_col_off), w2_row_bytes);
                    }
                    r_tile += 128;
                }
            } else {
                for r in dn_lo..dn_hi {
                    let gr = h_col_off + r;
                    let src_row = dn_src_base.add(r * dn_rb);
                    let base_d = ((gr >> 7) * cg_cnt2) * 128 + (gr & 31) * 4 + ((gr >> 5) & 3);
                    for cg in 0..cg_cnt2 {
                        *s2_u32.add(base_d + cg * 128) = std::ptr::read_unaligned(src_row.add(s2_col_off + cg * 4) as *const u32);
                    }
                    stream_copy_bytes(w2_base.add(gr * w2_row_bytes), src_row.add(s2_full_bytes + w2_col_off), w2_row_bytes);
                }
            }
        }
        _mm_sfence();
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn repack_expert_tp_slice_mxfp4_b12x_256_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    inter_shard: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter_full = geom.inter;
    let h_blks = h / 32;
    let i_blks_full = inter_full / 32;
    let host_fmt = shard.expert_format(global_eid);
    let is_s2b = host_fmt == ExpertFormat::Mxfp4Scale2b;
    let s2b_gu_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_blks);
    let gu_w_off = if is_s2b {
        ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h)
    } else {
        2 * h_blks
    };
    let dn_w_off = if is_s2b {
        ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(inter_full)
    } else {
        i_blks_full
    };
    let gu_rb = host_fmt.gate_up_row_bytes(h);
    let dn_rb = host_fmt.down_row_bytes(inter_full);

    let i_start = tp_rank * inter_shard;
    let i_end = i_start + inter_shard;
    let i_col_blk_off = i_start / 32;
    let i_col_byte_off = i_start / 2;

    let nt1 = (2 * inter_shard) / 256;
    let kt1 = h / 128;
    let nt2 = h / 256;
    let kt2 = inter_shard / 128;

    let w1_expert_words = nt1 * kt1 * 4096;
    let s1_expert_words = nt1 * kt1 * 256;
    let w2_expert_words = nt2 * kt2 * 4096;
    let s2_expert_words = nt2 * kt2 * 256;

    unsafe {
        let w1_dst = (slab_base.add(layout.w1_fp4_off) as *mut u32).add(slot * w1_expert_words);
        let s1_dst = (slab_base.add(layout.w1_bs_off) as *mut u32).add(slot * s1_expert_words);
        let w2_dst = (slab_base.add(layout.w2_fp4_off) as *mut u32).add(slot * w2_expert_words);
        let s2_dst = (slab_base.add(layout.w2_bs_off) as *mut u32).add(slot * s2_expert_words);
        let mut sg_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];
        let mut su_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];

        {
            let sh_lo = shard.inter_col_offset;
            let ov_lo = (sh_lo + gu_r0.min(shard.inter_per_node)).max(i_start);
            let ov_hi = (sh_lo + gu_r1.min(shard.inter_per_node)).min(i_end);
            if ov_lo < ov_hi {
                let gu_base = shard.gate_up_ptr(global_eid);
                let repack_gu256_row = |rg: usize| {
                    let rb = rg - sh_lo;
                    let r_u = rg - i_start;
                    let nt_u = r_u >> 8;
                    let n8c_u = (r_u & 255) >> 5;
                    let n8_u = (r_u & 31) >> 3;
                    let r8_u = r_u & 7;

                    let r_g = inter_shard + r_u;
                    let nt_g = r_g >> 8;
                    let n8c_g = (r_g & 255) >> 5;
                    let n8_g = (r_g & 31) >> 3;
                    let r8_g = r_g & 7;

                    let rp = gu_base.add(rb * gu_rb);
                    let mut sg_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    let mut su_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    let (sg_p, su_p) = if is_s2b {
                        decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_tmp.as_mut_ptr());
                        decode_ue8m0_s2b_vec_avx512(rp.add(s2b_gu_vec_b), h_blks, shard, su_tmp.as_mut_ptr());
                        (sg_tmp.as_ptr(), su_tmp.as_ptr())
                    } else {
                        (rp, rp.add(h_blks))
                    };
                    for kt in 0..kt1 {
                        let sg = std::ptr::read_unaligned(sg_p.add(kt * 4) as *const u32);
                        let su = std::ptr::read_unaligned(su_p.add(kt * 4) as *const u32);
                        std::ptr::write_unaligned(s1_dst.add((nt_u * kt1 + kt) * 256 + (r_u & 255)), su);
                        std::ptr::write_unaligned(s1_dst.add((nt_g * kt1 + kt) * 256 + (r_g & 255)), sg);

                        let tile_u_kt = w1_dst.add((nt_u * kt1 + kt) * 4096 + (n8c_u << 7));
                        let tile_g_kt = w1_dst.add((nt_g * kt1 + kt) * 4096 + (n8c_g << 7));
                        let wp = rp.add(gu_w_off + kt * 128);
                        for k32 in 0..4usize {
                            let bo = k32 * 32;
                            let base_u = (k32 << 10) + (r8_u << 4) + n8_u;
                            let base_g = (k32 << 10) + (r8_g << 4) + n8_g;
                            for cgrp in 0..4usize {
                                let wg = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                                let wu = std::ptr::read_unaligned(wp.add(bo + 16 + cgrp * 4) as *const u32);
                                std::ptr::write_unaligned(tile_g_kt.add(base_g + (cgrp << 2)), wg);
                                std::ptr::write_unaligned(tile_u_kt.add(base_u + (cgrp << 2)), wu);
                            }
                        }
                    }
                };

                let mut rb_g = ov_lo;
                while rb_g < ov_hi && (((rb_g - i_start) & 31) != 0 || ((inter_shard + (rb_g - i_start)) & 31) != 0) {
                    repack_gu256_row(rb_g);
                    rb_g += 1;
                }
                while rb_g + 32 <= ov_hi {
                    let rb = rb_g - sh_lo;
                    let r_u0 = rb_g - i_start;
                    let nt_u = r_u0 >> 8;
                    let n8c_u = (r_u0 & 255) >> 5;
                    let w_blk_u = n8c_u << 7;
                    let s_blk_u = n8c_u << 5;

                    let r_g0 = inter_shard + r_u0;
                    let nt_g = r_g0 >> 8;
                    let n8c_g = (r_g0 & 255) >> 5;
                    let w_blk_g = n8c_g << 7;
                    let s_blk_g = n8c_g << 5;

                    if is_s2b {
                        for j in 0..32 {
                            let rp = gu_base.add((rb + j) * gu_rb);
                            decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_blk[j].as_mut_ptr());
                            decode_ue8m0_s2b_vec_avx512(rp.add(s2b_gu_vec_b), h_blks, shard, su_blk[j].as_mut_ptr());
                        }
                    }

                    for kt in 0..kt1 {
                        let mut su_lo = [0u32; 16];
                        let mut su_hi = [0u32; 16];
                        let mut sg_lo = [0u32; 16];
                        let mut sg_hi = [0u32; 16];
                        let s_off_g = kt * 4;
                        let s_off_u = h_blks + kt * 4;
                        if is_s2b {
                            for j in 0..16 {
                                sg_lo[j] = std::ptr::read_unaligned(sg_blk[j].as_ptr().add(s_off_g) as *const u32);
                                su_lo[j] = std::ptr::read_unaligned(su_blk[j].as_ptr().add(s_off_g) as *const u32);
                                sg_hi[j] = std::ptr::read_unaligned(sg_blk[16 + j].as_ptr().add(s_off_g) as *const u32);
                                su_hi[j] = std::ptr::read_unaligned(su_blk[16 + j].as_ptr().add(s_off_g) as *const u32);
                            }
                        } else {
                            for j in 0..16 {
                                let rp0 = gu_base.add((rb + j) * gu_rb);
                                let rp1 = gu_base.add((rb + 16 + j) * gu_rb);
                                sg_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_g) as *const u32);
                                su_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_u) as *const u32);
                                sg_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_g) as *const u32);
                                su_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_u) as *const u32);
                            }
                        }
                        let s_dst_u = s1_dst.add((nt_u * kt1 + kt) * 256 + s_blk_u);
                        let s_dst_g = s1_dst.add((nt_g * kt1 + kt) * 256 + s_blk_g);
                        stream_u32x16(s_dst_u, &su_lo);
                        stream_u32x16(s_dst_u.add(16), &su_hi);
                        stream_u32x16(s_dst_g, &sg_lo);
                        stream_u32x16(s_dst_g.add(16), &sg_hi);

                        let tile_u_kt = w1_dst.add((nt_u * kt1 + kt) * 4096 + w_blk_u);
                        let tile_g_kt = w1_dst.add((nt_g * kt1 + kt) * 4096 + w_blk_g);
                        for k32 in 0..4usize {
                            let bo = k32 * 32;
                            let k_base = k32 << 10;
                            for r8 in 0..8usize {
                                let p0 = gu_base.add((rb + r8) * gu_rb + gu_w_off + kt * 128 + bo);
                                let p1 = gu_base.add((rb + r8 + 8) * gu_rb + gu_w_off + kt * 128 + bo);
                                let p2 = gu_base.add((rb + r8 + 16) * gu_rb + gu_w_off + kt * 128 + bo);
                                let p3 = gu_base.add((rb + r8 + 24) * gu_rb + gu_w_off + kt * 128 + bo);
                                let k_off = k_base + (r8 << 4);
                                let v0 = _mm256_loadu_si256(p0 as *const __m256i);
                                let v1 = _mm256_loadu_si256(p1 as *const __m256i);
                                let v2 = _mm256_loadu_si256(p2 as *const __m256i);
                                let v3 = _mm256_loadu_si256(p3 as *const __m256i);
                                let t0 = _mm256_unpacklo_epi32(v0, v1);
                                let t1 = _mm256_unpacklo_epi32(v2, v3);
                                let t2 = _mm256_unpackhi_epi32(v0, v1);
                                let t3 = _mm256_unpackhi_epi32(v2, v3);
                                let r0 = _mm256_unpacklo_epi64(t0, t1);
                                let r1 = _mm256_unpackhi_epi64(t0, t1);
                                let r2 = _mm256_unpacklo_epi64(t2, t3);
                                let r3 = _mm256_unpackhi_epi64(t2, t3);
                                let g01 = _mm256_permute2x128_si256::<0x20>(r0, r1);
                                let g23 = _mm256_permute2x128_si256::<0x20>(r2, r3);
                                let g_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g01), g23);
                                stream_or_storeu_si512(tile_g_kt.add(k_off) as *mut __m512i, g_z);
                                let u01 = _mm256_permute2x128_si256::<0x31>(r0, r1);
                                let u23 = _mm256_permute2x128_si256::<0x31>(r2, r3);
                                let u_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u01), u23);
                                stream_or_storeu_si512(tile_u_kt.add(k_off) as *mut __m512i, u_z);
                            }
                        }
                    }
                    rb_g += 32;
                }
                while rb_g < ov_hi {
                    repack_gu256_row(rb_g);
                    rb_g += 1;
                }
            }
        }

        {
            let dn_base = shard.down_ptr(global_eid);
            let dn_row_base = shard.hidden_col_offset;
            let dn_end = dn_r1.min(shard.hidden_per_node);
            let repack_dn256_row = |r: usize| {
                let row = dn_row_base + r;
                let nt = row >> 8;
                let n8c = (row & 255) >> 5;
                let n8 = (row & 31) >> 3;
                let r8 = row & 7;
                let rp = dn_base.add(r * dn_rb);
                let mut sd_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                let sd_p = if is_s2b {
                    decode_ue8m0_s2b_vec_avx512(rp, i_blks_full, shard, sd_tmp.as_mut_ptr());
                    sd_tmp.as_ptr()
                } else {
                    rp
                };
                for kt in 0..kt2 {
                    let sd = std::ptr::read_unaligned(sd_p.add(i_col_blk_off + kt * 4) as *const u32);
                    std::ptr::write_unaligned(s2_dst.add((nt * kt2 + kt) * 256 + (row & 255)), sd);
                    let tile_kt = w2_dst.add((nt * kt2 + kt) * 4096 + (n8c << 7));
                    let wp = rp.add(dn_w_off + i_col_byte_off + kt * 64);
                    for k32 in 0..4usize {
                        let bo = k32 * 16;
                        let base_d = (k32 << 10) + (r8 << 4) + n8;
                        for cgrp in 0..4usize {
                            let wd = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                            std::ptr::write_unaligned(tile_kt.add(base_d + (cgrp << 2)), wd);
                        }
                    }
                }
            };

            let mut rb = dn_r0.min(dn_end);
            while rb < dn_end && ((dn_row_base + rb) & 31) != 0 {
                repack_dn256_row(rb);
                rb += 1;
            }
            while rb + 32 <= dn_end {
                let row0 = dn_row_base + rb;
                let nt = row0 >> 8;
                let n8c = (row0 & 255) >> 5;
                let w_blk = n8c << 7;
                let s_blk = n8c << 5;
                if is_s2b {
                    for j in 0..32 {
                        let rp = dn_base.add((rb + j) * dn_rb);
                        decode_ue8m0_s2b_vec_avx512(rp, i_blks_full, shard, sg_blk[j].as_mut_ptr());
                    }
                }
                for kt in 0..kt2 {
                    let mut sd_lo = [0u32; 16];
                    let mut sd_hi = [0u32; 16];
                    let s_off = i_col_blk_off + kt * 4;
                    if is_s2b {
                        for j in 0..16 {
                            sd_lo[j] = std::ptr::read_unaligned(sg_blk[j].as_ptr().add(s_off) as *const u32);
                            sd_hi[j] = std::ptr::read_unaligned(sg_blk[16 + j].as_ptr().add(s_off) as *const u32);
                        }
                    } else {
                        for j in 0..16 {
                            let rp0 = dn_base.add((rb + j) * dn_rb);
                            let rp1 = dn_base.add((rb + 16 + j) * dn_rb);
                            sd_lo[j] = std::ptr::read_unaligned(rp0.add(s_off) as *const u32);
                            sd_hi[j] = std::ptr::read_unaligned(rp1.add(s_off) as *const u32);
                        }
                    }
                    let s_dst = s2_dst.add((nt * kt2 + kt) * 256 + s_blk);
                    stream_u32x16(s_dst, &sd_lo);
                    stream_u32x16(s_dst.add(16), &sd_hi);

                    let tile_kt = w2_dst.add((nt * kt2 + kt) * 4096 + w_blk);
                    let w_base_off = dn_w_off + i_col_byte_off + kt * 64;
                    for k32 in 0..4usize {
                        let bo = k32 * 16;
                        let k_base = k32 << 10;
                        for r8 in 0..8usize {
                            let p0 = dn_base.add((rb + r8) * dn_rb + w_base_off + bo);
                            let p1 = dn_base.add((rb + r8 + 8) * dn_rb + w_base_off + bo);
                            let p2 = dn_base.add((rb + r8 + 16) * dn_rb + w_base_off + bo);
                            let p3 = dn_base.add((rb + r8 + 24) * dn_rb + w_base_off + bo);
                            let k_off = k_base + (r8 << 4);
                            let v0 = _mm_loadu_si128(p0 as *const __m128i);
                            let v1 = _mm_loadu_si128(p1 as *const __m128i);
                            let v2 = _mm_loadu_si128(p2 as *const __m128i);
                            let v3 = _mm_loadu_si128(p3 as *const __m128i);
                            let t0 = _mm_unpacklo_epi32(v0, v1);
                            let t1 = _mm_unpacklo_epi32(v2, v3);
                            let t2 = _mm_unpackhi_epi32(v0, v1);
                            let t3 = _mm_unpackhi_epi32(v2, v3);
                            let r0 = _mm_unpacklo_epi64(t0, t1);
                            let r1 = _mm_unpackhi_epi64(t0, t1);
                            let r2 = _mm_unpacklo_epi64(t2, t3);
                            let r3 = _mm_unpackhi_epi64(t2, t3);
                            let d01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1);
                            let d23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r2), r3);
                            let d_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(d01), d23);
                            stream_or_storeu_si512(tile_kt.add(k_off) as *mut __m512i, d_z);
                        }
                    }
                }
                rb += 32;
            }
            while rb < dn_end {
                repack_dn256_row(rb);
                rb += 1;
            }
        }
        _mm_sfence();
    }
}

/// Bit-exact AVX-512 `b12x` W4A8 `n64_repack` repacker (`inter_shard % 128 == 64`, e.g. DS4.1 TP4 `I=576`).
/// Matches `_qweight_to_w4a8_n64_kernel` and `_grid_to_w4a8_n64_sfb_kernel` with 0-byte diff!
#[inline(never)]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn repack_expert_tp_slice_mxfp4_b12x_n64_avx512(
    shard: &NodeWeightShard,
    geom: MoeGeometry,
    layout: &StageSlabLayout,
    global_eid: usize,
    slot: usize,
    slab_base: *mut u8,
    tp_rank: usize,
    inter_shard: usize,
    gu_r0: usize,
    gu_r1: usize,
    dn_r0: usize,
    dn_r1: usize,
) {
    let h = geom.hidden;
    let inter_full = geom.inter;
    let h_blks = h / 32;
    let i_blks_full = inter_full / 32;
    let host_fmt = shard.expert_format(global_eid);
    let is_s2b = host_fmt == ExpertFormat::Mxfp4Scale2b;
    let s2b_gu_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_blks);
    let gu_w_off = if is_s2b {
        ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(h)
    } else {
        2 * h_blks
    };
    let dn_w_off = if is_s2b {
        ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(inter_full)
    } else {
        i_blks_full
    };
    let gu_rb = host_fmt.gate_up_row_bytes(h);
    let dn_rb = host_fmt.down_row_bytes(inter_full);

    let i_start = tp_rank * inter_shard;
    let i_end = i_start + inter_shard;
    let i_col_blk_off = i_start / 32;
    let i_col_byte_off = i_start / 2;

    let q_cols1 = h / 8;
    let s_cols1 = h / 32;
    let kt1 = h / 128;
    let full_nt1 = inter_shard / 128;
    let tail_rows1 = inter_shard % 128;
    let group_w1_words = inter_shard * q_cols1;
    let group_s1_u32 = (inter_shard * s_cols1) / 4;
    let w1_expert_words = 2 * group_w1_words;
    let s1_expert_u32 = 2 * group_s1_u32;

    let q_cols2 = inter_shard / 8;
    let s_cols2 = inter_shard / 32;
    let full_kt2 = q_cols2 / 16;
    let rem_k_words2 = q_cols2 % 16;
    let rem_s_cols2 = s_cols2 % 4;
    let w2_expert_words = h * q_cols2;
    let s2_expert_bytes = h * s_cols2;

    unsafe {
        let w1_dst = (slab_base.add(layout.w1_fp4_off) as *mut u32).add(slot * w1_expert_words);
        let s1_dst = (slab_base.add(layout.w1_bs_off) as *mut u32).add(slot * s1_expert_u32);
        let w2_dst = (slab_base.add(layout.w2_fp4_off) as *mut u32).add(slot * w2_expert_words);
        let s2_dst_u8 = slab_base.add(layout.w2_bs_off + slot * s2_expert_bytes);

        let full_nt2 = h / 128;
        let tail_rows2 = h % 128;
        let n64_subblock_word_off = |n_rows: usize, n32: usize, in_32: usize, k32: usize, cgrp: usize| -> usize {
            let blk_rows = n_rows.saturating_sub(n32 * 32).min(32);
            let k_base = k32 * (n_rows * 4) + n32 * 128;
            if blk_rows == 32 {
                let n8 = in_32 >> 3;
                let r8 = in_32 & 7;
                k_base + (r8 << 4) + (cgrp << 2) + n8
            } else if blk_rows > 0 && (blk_rows & 7) == 0 {
                let n8_cnt = blk_rows >> 3;
                let n8 = in_32 >> 3;
                let r8 = in_32 & 7;
                k_base + (r8 * 4 + cgrp) * n8_cnt + n8
            } else {
                k_base + in_32 * 4 + cgrp
            }
        };

        {
            let sh_lo = shard.inter_col_offset;
            let ov_lo = (sh_lo + gu_r0.min(shard.inter_per_node)).max(i_start);
            let ov_hi = (sh_lo + gu_r1.min(shard.inter_per_node)).min(i_end);
            if ov_lo < ov_hi {
                let gu_base = shard.gate_up_ptr(global_eid);
                let repack_gu_n64_row = |rg: usize| {
                    let rb = rg - sh_lo;
                    let r_local = rg - i_start;
                    let nt = r_local / 128;
                    let in_nt = r_local % 128;
                    let n_rows = if nt < full_nt1 { 128 } else { tail_rows1 };
                    let n32 = in_nt / 32;
                    let in_32 = in_nt % 32;
                    let nt_w_base = nt * 128 * q_cols1;
                    let nt_s_base = nt * 128 * s_cols1;
                    let rp = gu_base.add(rb * gu_rb);
                    let mut sg_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    let mut su_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                    let (sg_p, su_p) = if is_s2b {
                        decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_tmp.as_mut_ptr());
                        decode_ue8m0_s2b_vec_avx512(rp.add(s2b_gu_vec_b), h_blks, shard, su_tmp.as_mut_ptr());
                        (sg_tmp.as_ptr(), su_tmp.as_ptr())
                    } else {
                        (rp, rp.add(h_blks))
                    };
                    for kt in 0..kt1 {
                        let sg = std::ptr::read_unaligned(sg_p.add(kt * 4) as *const u32);
                        let su = std::ptr::read_unaligned(su_p.add(kt * 4) as *const u32);
                        let s_u32_idx = nt_s_base / 4 + kt * n_rows + in_nt;
                        std::ptr::write_unaligned(s1_dst.add(s_u32_idx), su);
                        std::ptr::write_unaligned(s1_dst.add(group_s1_u32 + s_u32_idx), sg);

                        let tile_off = nt_w_base + kt * n_rows * 16;
                        let tile_u_kt = w1_dst.add(tile_off);
                        let tile_g_kt = w1_dst.add(group_w1_words + tile_off);
                        let wp = rp.add(gu_w_off + kt * 128);
                        for k32 in 0..4usize {
                            let bo = k32 * 32;
                            for cgrp in 0..4usize {
                                let w_off = n64_subblock_word_off(n_rows, n32, in_32, k32, cgrp);
                                let wg = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                                let wu = std::ptr::read_unaligned(wp.add(bo + 16 + cgrp * 4) as *const u32);
                                std::ptr::write_unaligned(tile_g_kt.add(w_off), wg);
                                std::ptr::write_unaligned(tile_u_kt.add(w_off), wu);
                            }
                        }
                    }
                };

                let mut rb_g = ov_lo;
                while rb_g < ov_hi && ((rb_g - i_start) & 31) != 0 {
                    repack_gu_n64_row(rb_g);
                    rb_g += 1;
                }
                while rb_g + 32 <= ov_hi {
                    let r_local = rb_g - i_start;
                    let nt = r_local / 128;
                    let in_nt = r_local % 128;
                    let n_rows = if nt < full_nt1 { 128 } else { tail_rows1 };
                    if in_nt + 32 > n_rows {
                        break;
                    }
                    let rb = rb_g - sh_lo;
                    let n32 = in_nt / 32;
                    let nt_w_base = nt * 128 * q_cols1;
                    let nt_s_base = nt * 128 * s_cols1;

                    let mut sg_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];
                    let mut su_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];
                    if is_s2b {
                        for j in 0..32 {
                            let rp = gu_base.add((rb + j) * gu_rb);
                            decode_ue8m0_s2b_vec_avx512(rp, h_blks, shard, sg_blk[j].as_mut_ptr());
                            decode_ue8m0_s2b_vec_avx512(rp.add(s2b_gu_vec_b), h_blks, shard, su_blk[j].as_mut_ptr());
                        }
                    }

                    for kt in 0..kt1 {
                        let mut su_lo = [0u32; 16];
                        let mut su_hi = [0u32; 16];
                        let mut sg_lo = [0u32; 16];
                        let mut sg_hi = [0u32; 16];
                        let s_off_g = kt * 4;
                        let s_off_u = h_blks + kt * 4;
                        if is_s2b {
                            for j in 0..16 {
                                sg_lo[j] = std::ptr::read_unaligned(sg_blk[j].as_ptr().add(s_off_g) as *const u32);
                                su_lo[j] = std::ptr::read_unaligned(su_blk[j].as_ptr().add(s_off_g) as *const u32);
                                sg_hi[j] = std::ptr::read_unaligned(sg_blk[16 + j].as_ptr().add(s_off_g) as *const u32);
                                su_hi[j] = std::ptr::read_unaligned(su_blk[16 + j].as_ptr().add(s_off_g) as *const u32);
                            }
                        } else {
                            for j in 0..16 {
                                let rp0 = gu_base.add((rb + j) * gu_rb);
                                let rp1 = gu_base.add((rb + 16 + j) * gu_rb);
                                sg_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_g) as *const u32);
                                su_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_u) as *const u32);
                                sg_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_g) as *const u32);
                                su_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_u) as *const u32);
                            }
                        }
                        let s_u32_off = (nt_s_base + kt * n_rows * 4) / 4 + n32 * 32;
                        let s_dst_u = s1_dst.add(s_u32_off);
                        let s_dst_g = s1_dst.add(group_s1_u32 + s_u32_off);
                        stream_u32x16(s_dst_u, &su_lo);
                        stream_u32x16(s_dst_u.add(16), &su_hi);
                        stream_u32x16(s_dst_g, &sg_lo);
                        stream_u32x16(s_dst_g.add(16), &sg_hi);

                        let tile_off = nt_w_base + kt * n_rows * 16;
                        let tile_u_kt = w1_dst.add(tile_off);
                        let tile_g_kt = w1_dst.add(group_w1_words + tile_off);
                        for k32 in 0..4usize {
                            let bo = k32 * 32;
                            let k_base = k32 * (n_rows * 4) + (n32 << 7);
                            for r8 in 0..8usize {
                                let p0 = gu_base.add((rb + r8) * gu_rb + gu_w_off + kt * 128 + bo);
                                let p1 = gu_base.add((rb + r8 + 8) * gu_rb + gu_w_off + kt * 128 + bo);
                                let p2 = gu_base.add((rb + r8 + 16) * gu_rb + gu_w_off + kt * 128 + bo);
                                let p3 = gu_base.add((rb + r8 + 24) * gu_rb + gu_w_off + kt * 128 + bo);
                                let k_off = k_base + (r8 << 4);
                                let v0 = _mm256_loadu_si256(p0 as *const __m256i);
                                let v1 = _mm256_loadu_si256(p1 as *const __m256i);
                                let v2 = _mm256_loadu_si256(p2 as *const __m256i);
                                let v3 = _mm256_loadu_si256(p3 as *const __m256i);
                                let t0 = _mm256_unpacklo_epi32(v0, v1);
                                let t1 = _mm256_unpacklo_epi32(v2, v3);
                                let t2 = _mm256_unpackhi_epi32(v0, v1);
                                let t3 = _mm256_unpackhi_epi32(v2, v3);
                                let r0 = _mm256_unpacklo_epi64(t0, t1);
                                let r1 = _mm256_unpackhi_epi64(t0, t1);
                                let r2 = _mm256_unpacklo_epi64(t2, t3);
                                let r3 = _mm256_unpackhi_epi64(t2, t3);
                                let g01 = _mm256_permute2x128_si256::<0x20>(r0, r1);
                                let g23 = _mm256_permute2x128_si256::<0x20>(r2, r3);
                                let g_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g01), g23);
                                stream_or_storeu_si512(tile_g_kt.add(k_off) as *mut __m512i, g_z);
                                let u01 = _mm256_permute2x128_si256::<0x31>(r0, r1);
                                let u23 = _mm256_permute2x128_si256::<0x31>(r2, r3);
                                let u_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u01), u23);
                                stream_or_storeu_si512(tile_u_kt.add(k_off) as *mut __m512i, u_z);
                            }
                        }
                    }
                    rb_g += 32;
                }
                while rb_g < ov_hi {
                    repack_gu_n64_row(rb_g);
                    rb_g += 1;
                }
            }
        }

        {
            let dn_base = shard.down_ptr(global_eid);
            let dn_row_base = shard.hidden_col_offset;
            let dn_end = dn_r1.min(shard.hidden_per_node);
            let repack_dn_n64_row = |r: usize| {
                let row0 = dn_row_base + r;
                let nt = row0 / 128;
                let in_nt = row0 % 128;
                let n_rows = if nt < full_nt2 { 128 } else { tail_rows2 };
                let n32 = in_nt / 32;
                let in_32 = in_nt % 32;
                let nt_w_base = nt * 128 * q_cols2;
                let nt_s_base = nt * 128 * s_cols2;
                let rp = dn_base.add(r * dn_rb);
                let mut sd_tmp = [0u8; MAX_MXFP4_SCALE_BLOCKS];
                let sd_p = if is_s2b {
                    decode_ue8m0_s2b_vec_avx512(rp, i_blks_full, shard, sd_tmp.as_mut_ptr());
                    sd_tmp.as_ptr()
                } else {
                    rp
                };

                for kt in 0..full_kt2 {
                    let sd = std::ptr::read_unaligned(sd_p.add(i_col_blk_off + kt * 4) as *const u32);
                    let s_dst = s2_dst_u8.add(nt_s_base + kt * n_rows * 4 + in_nt * 4) as *mut u32;
                    std::ptr::write_unaligned(s_dst, sd);

                    let tile_kt = w2_dst.add(nt_w_base + kt * n_rows * 16);
                    let wp = rp.add(dn_w_off + i_col_byte_off + kt * 64);
                    for k32 in 0..4usize {
                        let bo = k32 * 16;
                        for cgrp in 0..4usize {
                            let w_off = n64_subblock_word_off(n_rows, n32, in_32, k32, cgrp);
                            let wd = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                            std::ptr::write_unaligned(tile_kt.add(w_off), wd);
                        }
                    }
                }

                if rem_k_words2 > 0 {
                    let s_off = i_col_blk_off + full_kt2 * 4;
                    let s_tail_dst = s2_dst_u8.add(nt_s_base + full_kt2 * n_rows * 4 + in_nt * rem_s_cols2);
                    std::ptr::copy_nonoverlapping(sd_p.add(s_off), s_tail_dst, rem_s_cols2);

                    let tile_kt = w2_dst.add(nt_w_base + full_kt2 * n_rows * 16);
                    let wp = rp.add(dn_w_off + i_col_byte_off + full_kt2 * 64);
                    let k32_cnt = rem_k_words2 / 4;
                    for k32 in 0..k32_cnt {
                        let bo = k32 * 16;
                        for cgrp in 0..4usize {
                            let w_off = n64_subblock_word_off(n_rows, n32, in_32, k32, cgrp);
                            let wd = std::ptr::read_unaligned(wp.add(bo + cgrp * 4) as *const u32);
                            std::ptr::write_unaligned(tile_kt.add(w_off), wd);
                        }
                    }
                }
            };

            let mut rb = dn_r0.min(dn_end);
            while rb < dn_end && ((dn_row_base + rb) & 31) != 0 {
                repack_dn_n64_row(rb);
                rb += 1;
            }
            while rb + 32 <= dn_end {
                let row0 = dn_row_base + rb;
                let nt = row0 / 128;
                let in_nt = row0 % 128;
                let n_rows = if nt < full_nt2 { 128 } else { tail_rows2 };
                if in_nt + 32 > n_rows {
                    break;
                }
                let n32 = in_nt / 32;
                let nt_w_base = nt * 128 * q_cols2;
                let nt_s_base = nt * 128 * s_cols2;

                let mut sd_blk = [[0u8; MAX_MXFP4_SCALE_BLOCKS]; 32];
                if is_s2b {
                    for j in 0..32 {
                        let rp = dn_base.add((rb + j) * dn_rb);
                        decode_ue8m0_s2b_vec_avx512(rp, i_blks_full, shard, sd_blk[j].as_mut_ptr());
                    }
                }

                for kt in 0..full_kt2 {
                    let mut sd_lo = [0u32; 16];
                    let mut sd_hi = [0u32; 16];
                    let s_off = i_col_blk_off + kt * 4;
                    if is_s2b {
                        for j in 0..16 {
                            sd_lo[j] = std::ptr::read_unaligned(sd_blk[j].as_ptr().add(s_off) as *const u32);
                            sd_hi[j] = std::ptr::read_unaligned(sd_blk[16 + j].as_ptr().add(s_off) as *const u32);
                        }
                    } else {
                        for j in 0..16 {
                            let rp0 = dn_base.add((rb + j) * dn_rb);
                            let rp1 = dn_base.add((rb + 16 + j) * dn_rb);
                            sd_lo[j] = std::ptr::read_unaligned(rp0.add(s_off) as *const u32);
                            sd_hi[j] = std::ptr::read_unaligned(rp1.add(s_off) as *const u32);
                        }
                    }
                    let s_dst = s2_dst_u8.add(nt_s_base + kt * n_rows * 4 + n32 * 32 * 4) as *mut u32;
                    stream_u32x16(s_dst, &sd_lo);
                    stream_u32x16(s_dst.add(16), &sd_hi);

                    let tile_kt = w2_dst.add(nt_w_base + kt * n_rows * 16);
                    let w_base_off = dn_w_off + i_col_byte_off + kt * 64;
                    for k32 in 0..4usize {
                        let bo = k32 * 16;
                        let k_base = k32 * (n_rows * 4) + (n32 << 7);
                        for r8 in 0..8usize {
                            let p0 = dn_base.add((rb + r8) * dn_rb + w_base_off + bo);
                            let p1 = dn_base.add((rb + r8 + 8) * dn_rb + w_base_off + bo);
                            let p2 = dn_base.add((rb + r8 + 16) * dn_rb + w_base_off + bo);
                            let p3 = dn_base.add((rb + r8 + 24) * dn_rb + w_base_off + bo);
                            let k_off = k_base + (r8 << 4);
                            let v0 = _mm_loadu_si128(p0 as *const __m128i);
                            let v1 = _mm_loadu_si128(p1 as *const __m128i);
                            let v2 = _mm_loadu_si128(p2 as *const __m128i);
                            let v3 = _mm_loadu_si128(p3 as *const __m128i);
                            let t0 = _mm_unpacklo_epi32(v0, v1);
                            let t1 = _mm_unpacklo_epi32(v2, v3);
                            let t2 = _mm_unpackhi_epi32(v0, v1);
                            let t3 = _mm_unpackhi_epi32(v2, v3);
                            let r0 = _mm_unpacklo_epi64(t0, t1);
                            let r1 = _mm_unpackhi_epi64(t0, t1);
                            let r2 = _mm_unpacklo_epi64(t2, t3);
                            let r3 = _mm_unpackhi_epi64(t2, t3);
                            let d01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1);
                            let d23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r2), r3);
                            let d_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(d01), d23);
                            stream_or_storeu_si512(tile_kt.add(k_off) as *mut __m512i, d_z);
                        }
                    }
                }

                if rem_k_words2 > 0 {
                    let s_off = i_col_blk_off + full_kt2 * 4;
                    let s_tail_dst = s2_dst_u8.add(nt_s_base + full_kt2 * n_rows * 4 + n32 * 32 * rem_s_cols2);
                    for j in 0..32 {
                        let rp = if is_s2b {
                            sd_blk[j].as_ptr().add(s_off)
                        } else {
                            dn_base.add((rb + j) * dn_rb + s_off)
                        };
                        std::ptr::copy_nonoverlapping(rp, s_tail_dst.add(j * rem_s_cols2), rem_s_cols2);
                    }

                    let tile_kt = w2_dst.add(nt_w_base + full_kt2 * n_rows * 16);
                    let w_base_off = dn_w_off + i_col_byte_off + full_kt2 * 64;
                    let k32_cnt = rem_k_words2 / 4;
                    for k32 in 0..k32_cnt {
                        let bo = k32 * 16;
                        let k_base = k32 * (n_rows * 4) + (n32 << 7);
                        for r8 in 0..8usize {
                            let p0 = dn_base.add((rb + r8) * dn_rb + w_base_off + bo);
                            let p1 = dn_base.add((rb + r8 + 8) * dn_rb + w_base_off + bo);
                            let p2 = dn_base.add((rb + r8 + 16) * dn_rb + w_base_off + bo);
                            let p3 = dn_base.add((rb + r8 + 24) * dn_rb + w_base_off + bo);
                            let k_off = k_base + (r8 << 4);
                            let v0 = _mm_loadu_si128(p0 as *const __m128i);
                            let v1 = _mm_loadu_si128(p1 as *const __m128i);
                            let v2 = _mm_loadu_si128(p2 as *const __m128i);
                            let v3 = _mm_loadu_si128(p3 as *const __m128i);
                            let t0 = _mm_unpacklo_epi32(v0, v1);
                            let t1 = _mm_unpacklo_epi32(v2, v3);
                            let t2 = _mm_unpackhi_epi32(v0, v1);
                            let t3 = _mm_unpackhi_epi32(v2, v3);
                            let r0 = _mm_unpacklo_epi64(t0, t1);
                            let r1 = _mm_unpackhi_epi64(t0, t1);
                            let r2 = _mm_unpacklo_epi64(t2, t3);
                            let r3 = _mm_unpackhi_epi64(t2, t3);
                            let d01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1);
                            let d23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r2), r3);
                            let d_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(d01), d23);
                            stream_or_storeu_si512(tile_kt.add(k_off) as *mut __m512i, d_z);
                        }
                    }
                }
                rb += 32;
            }
            while rb < dn_end {
                repack_dn_n64_row(rb);
                rb += 1;
            }
        }
        _mm_sfence();
    }
}

#[cfg(test)]
mod tp_slice_tests {
    use super::*;
    use crate::{GatedAct, NodeWeightShard};

    fn build_synthetic_shards(num_nodes: usize, h: usize, inter: usize) -> (Vec<NodeWeightShard>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut w1 = vec![0u8; inter * (h / 2)];
        let mut s1 = vec![0u8; inter * (h / 32)];
        let mut w3 = vec![0u8; inter * (h / 2)];
        let mut s3 = vec![0u8; inter * (h / 32)];
        let mut w2 = vec![0u8; h * (inter / 2)];
        let mut s2 = vec![0u8; h * (inter / 32)];
        for (i, b) in w1.iter_mut().enumerate() { *b = ((i * 7 + 3) & 0xFF) as u8; }
        for (i, b) in s1.iter_mut().enumerate() { *b = ((i * 11 + 5) & 0xFF) as u8; }
        for (i, b) in w3.iter_mut().enumerate() { *b = ((i * 13 + 17) & 0xFF) as u8; }
        for (i, b) in s3.iter_mut().enumerate() { *b = ((i * 19 + 23) & 0xFF) as u8; }
        for (i, b) in w2.iter_mut().enumerate() { *b = ((i * 29 + 31) & 0xFF) as u8; }
        for (i, b) in s2.iter_mut().enumerate() { *b = ((i * 37 + 41) & 0xFF) as u8; }

        let h_blks = h / 32;
        let i_blks = inter / 32;
        let gu_rb = ExpertFormat::Mxfp4Block32.gate_up_row_bytes(h);
        let dn_rb = ExpertFormat::Mxfp4Block32.down_row_bytes(inter);
        let geom = MoeGeometry { hidden: h, inter, num_experts: 1, act: GatedAct::SwiGlu };
        let mut shards = Vec::with_capacity(num_nodes);
        for n in 0..num_nodes {
            let sh = NodeWeightShard::alloc_synthetic(geom, num_nodes, n, 1, false).unwrap();
            let i_off = sh.inter_col_offset;
            let h_off = sh.hidden_col_offset;
            unsafe {
                let gu_ptr = sh.gate_up_ptr(0) as *mut u8;
                for r in 0..sh.inter_per_node {
                    let gr = i_off + r;
                    let dst = std::slice::from_raw_parts_mut(gu_ptr.add(r * gu_rb), gu_rb);
                    dst[..h_blks].copy_from_slice(&s1[gr * h_blks..(gr + 1) * h_blks]);
                    dst[h_blks..2 * h_blks].copy_from_slice(&s3[gr * h_blks..(gr + 1) * h_blks]);
                    let dst_w = &mut dst[2 * h_blks..];
                    for blk in 0..h_blks {
                        dst_w[blk * 32..blk * 32 + 16].copy_from_slice(&w1[gr * (h / 2) + blk * 16..gr * (h / 2) + blk * 16 + 16]);
                        dst_w[blk * 32 + 16..blk * 32 + 32].copy_from_slice(&w3[gr * (h / 2) + blk * 16..gr * (h / 2) + blk * 16 + 16]);
                    }
                }
                let dn_ptr = sh.down_ptr(0) as *mut u8;
                for r in 0..sh.hidden_per_node {
                    let hr = h_off + r;
                    let dst = std::slice::from_raw_parts_mut(dn_ptr.add(r * dn_rb), dn_rb);
                    dst[..i_blks].copy_from_slice(&s2[hr * i_blks..(hr + 1) * i_blks]);
                    dst[i_blks..i_blks + inter / 2].copy_from_slice(&w2[hr * (inter / 2)..(hr + 1) * (inter / 2)]);
                }
            }
            shards.push(sh);
        }
        (shards, w1, s1, w3, s3, w2, s2)
    }

    fn ref_n64_w(q_u8: &[u8], rows: usize, k: usize, group_rows: usize) -> Vec<u32> {
        let q_cols = k / 8;
        let mut out = Vec::with_capacity(rows * q_cols);
        for g in 0..(rows / group_rows) {
            let mut nt_list = vec![128usize; group_rows / 128];
            if group_rows % 128 != 0 { nt_list.push(group_rows % 128); }
            let mut r_base = g * group_rows;
            for n_rows in nt_list {
                let mut kt_list = vec![16usize; q_cols / 16];
                if q_cols % 16 != 0 { kt_list.push(q_cols % 16); }
                let mut c_base = 0usize;
                for k_words in kt_list {
                    for k32 in 0..(k_words / 4) {
                        for n32 in 0..(n_rows / 32) {
                            for r8 in 0..8 {
                                for cgrp in 0..4 {
                                    for n8 in 0..4 {
                                        let row = r_base + n32 * 32 + n8 * 8 + r8;
                                        let col = c_base + k32 * 4 + cgrp;
                                        let off = (row * q_cols + col) * 4;
                                        let word = u32::from_le_bytes([q_u8[off], q_u8[off+1], q_u8[off+2], q_u8[off+3]]);
                                        out.push(word);
                                    }
                                }
                            }
                        }
                    }
                    c_base += k_words;
                }
                r_base += n_rows;
            }
        }
        out
    }

    fn ref_n64_s(s_u8: &[u8], rows: usize, k: usize, group_rows: usize) -> Vec<u8> {
        let sc = k / 32;
        let mut out = Vec::with_capacity(rows * sc);
        for g in 0..(rows / group_rows) {
            let mut nt_list = vec![128usize; group_rows / 128];
            if group_rows % 128 != 0 { nt_list.push(group_rows % 128); }
            let mut r_base = g * group_rows;
            for n_rows in nt_list {
                let mut kt_list = vec![4usize; sc / 4];
                if sc % 4 != 0 { kt_list.push(sc % 4); }
                let mut c_base = 0usize;
                for tc in kt_list {
                    for r in 0..n_rows {
                        let row = r_base + r;
                        out.extend_from_slice(&s_u8[row * sc + c_base..row * sc + c_base + tc]);
                    }
                    c_base += tc;
                }
                r_base += n_rows;
            }
        }
        out
    }

    fn ref_256_w(q_u8: &[u8], rows: usize, k: usize) -> Vec<u32> {
        let q_cols = k / 8;
        let nt = rows / 256;
        let kt = q_cols / 16;
        let mut out = Vec::with_capacity(rows * q_cols);
        for t_n in 0..nt {
            for t_k in 0..kt {
                for k32 in 0..4 {
                    for n8c in 0..8 {
                        for r8 in 0..8 {
                            for cgrp in 0..4 {
                                for n8 in 0..4 {
                                    let row = t_n * 256 + n8c * 32 + n8 * 8 + r8;
                                    let col = t_k * 16 + k32 * 4 + cgrp;
                                    let off = (row * q_cols + col) * 4;
                                    out.push(u32::from_le_bytes([q_u8[off], q_u8[off+1], q_u8[off+2], q_u8[off+3]]));
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn ref_256_s(s_u8: &[u8], rows: usize, k: usize) -> Vec<u8> {
        let sc = k / 32;
        let nt = rows / 256;
        let kt = sc / 4;
        let mut out = Vec::with_capacity(rows * sc);
        for t_n in 0..nt {
            for t_k in 0..kt {
                for r in 0..256 {
                    let row = t_n * 256 + r;
                    out.extend_from_slice(&s_u8[row * sc + t_k * 4..row * sc + t_k * 4 + 4]);
                }
            }
        }
        out
    }

    #[test]
    fn test_tp2_and_tp4_mxfp4_b12x_repack_bit_exact() {
        // Check 2-NUMA DS4.1 exact geometry (5120 x 2304), plus 2-NUMA & 8-NUMA compact (512 x 768)
        for &(num_nodes, h, inter) in &[(1usize, 512usize, 768usize), (2, 512, 768), (2, 5120, 2304)] {
            let (shards, w1, s1, w3, s3, w2, s2) = build_synthetic_shards(num_nodes, h, inter);
            let geom = MoeGeometry { hidden: h, inter, num_experts: 1, act: GatedAct::SwiGlu };

            // 1. Verify TP2 (256x128 swizzle) across BOTH ranks!
            let i2 = inter / 2;
            let lay2 = StageSlabLayout::for_mxfp4_b12x_slice(h, i2, 1);
            let mut slab2 = vec![0u8; lay2.slab_bytes + 64];
            let b2 = (64 - (slab2.as_ptr() as usize % 64)) % 64;
            for r in 0..2 {
                unsafe {
                    repack_expert_tp_slice_mxfp4_b12x(&shards, geom, &lay2, 0, 0, slab2.as_mut_ptr().add(b2), r, 2);
                }
                let a = r * i2;
                let b = a + i2;
                let mut w_ug = Vec::with_capacity(2 * i2 * (h / 2));
                w_ug.extend_from_slice(&w3[a * (h / 2)..b * (h / 2)]);
                w_ug.extend_from_slice(&w1[a * (h / 2)..b * (h / 2)]);
                let mut s_ug = Vec::with_capacity(2 * i2 * (h / 32));
                s_ug.extend_from_slice(&s3[a * (h / 32)..b * (h / 32)]);
                s_ug.extend_from_slice(&s1[a * (h / 32)..b * (h / 32)]);
                let ref_w1 = ref_256_w(&w_ug, 2 * i2, h);
                let ref_s1 = ref_256_s(&s_ug, 2 * i2, h);
                let got_w1 = unsafe { std::slice::from_raw_parts(slab2.as_ptr().add(b2 + lay2.w1_fp4_off) as *const u32, ref_w1.len()) };
                let got_s1 = &slab2[b2 + lay2.w1_bs_off..b2 + lay2.w1_bs_off + ref_s1.len()];
                assert_eq!(got_w1, &ref_w1[..], "TP2 w1 mismatch (nodes={num_nodes}, h={h}, r={r})");
                assert_eq!(got_s1, &ref_s1[..], "TP2 s1 mismatch (nodes={num_nodes}, h={h}, r={r})");

                let mut w2_s = Vec::with_capacity(h * (i2 / 2));
                let mut s2_s = Vec::with_capacity(h * (i2 / 32));
                for hr in 0..h {
                    w2_s.extend_from_slice(&w2[hr * (inter / 2) + a / 2..hr * (inter / 2) + b / 2]);
                    s2_s.extend_from_slice(&s2[hr * (inter / 32) + a / 32..hr * (inter / 32) + b / 32]);
                }
                let ref_w2 = ref_256_w(&w2_s, h, i2);
                let ref_s2 = ref_256_s(&s2_s, h, i2);
                let got_w2 = unsafe { std::slice::from_raw_parts(slab2.as_ptr().add(b2 + lay2.w2_fp4_off) as *const u32, ref_w2.len()) };
                let got_s2 = &slab2[b2 + lay2.w2_bs_off..b2 + lay2.w2_bs_off + ref_s2.len()];
                assert_eq!(got_w2, &ref_w2[..], "TP2 w2 mismatch (nodes={num_nodes}, h={h}, r={r})");
                assert_eq!(got_s2, &ref_s2[..], "TP2 s2 mismatch (nodes={num_nodes}, h={h}, r={r})");
            }

            // 2. Verify TP4 (n64_repack) across ALL 4 ranks!
            let i4 = inter / 4;
            let lay4 = StageSlabLayout::for_mxfp4_b12x_slice(h, i4, 1);
            let mut slab = vec![0u8; lay4.slab_bytes + 64];
            let base_off = (64 - (slab.as_ptr() as usize % 64)) % 64;
            for r in 0..4 {
                unsafe {
                    repack_expert_tp_slice_mxfp4_b12x(&shards, geom, &lay4, 0, 0, slab.as_mut_ptr().add(base_off), r, 4);
                }
                let a = r * i4;
                let b = a + i4;
                let mut w_ug = Vec::with_capacity(2 * i4 * (h / 2));
                w_ug.extend_from_slice(&w3[a * (h / 2)..b * (h / 2)]);
                w_ug.extend_from_slice(&w1[a * (h / 2)..b * (h / 2)]);
                let mut s_ug = Vec::with_capacity(2 * i4 * (h / 32));
                s_ug.extend_from_slice(&s3[a * (h / 32)..b * (h / 32)]);
                s_ug.extend_from_slice(&s1[a * (h / 32)..b * (h / 32)]);

                let ref_w1 = ref_n64_w(&w_ug, 2 * i4, h, i4);
                let ref_s1 = ref_n64_s(&s_ug, 2 * i4, h, i4);
                let got_w1 = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(base_off + lay4.w1_fp4_off) as *const u32, ref_w1.len()) };
                let got_s1 = &slab[base_off + lay4.w1_bs_off..base_off + lay4.w1_bs_off + ref_s1.len()];
                assert_eq!(got_w1, &ref_w1[..], "TP4 w1 mismatch (nodes={num_nodes}, h={h}, r={r})");
                assert_eq!(got_s1, &ref_s1[..], "TP4 s1 mismatch (nodes={num_nodes}, h={h}, r={r})");

                let mut w2_s = Vec::with_capacity(h * (i4 / 2));
                let mut s2_s = Vec::with_capacity(h * (i4 / 32));
                for hr in 0..h {
                    w2_s.extend_from_slice(&w2[hr * (inter / 2) + a / 2..hr * (inter / 2) + b / 2]);
                    s2_s.extend_from_slice(&s2[hr * (inter / 32) + a / 32..hr * (inter / 32) + b / 32]);
                }
                let ref_w2 = ref_n64_w(&w2_s, h, i4, h);
                let ref_s2 = ref_n64_s(&s2_s, h, i4, h);
                let got_w2 = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(base_off + lay4.w2_fp4_off) as *const u32, ref_w2.len()) };
                let got_s2 = &slab[base_off + lay4.w2_bs_off..base_off + lay4.w2_bs_off + ref_s2.len()];
                assert_eq!(got_w2, &ref_w2[..], "TP4 w2 mismatch (nodes={num_nodes}, h={h}, r={r})");
                assert_eq!(got_s2, &ref_s2[..], "TP4 s2 mismatch (nodes={num_nodes}, h={h}, r={r})");
            }

            // 3. Verify TP1 (`tp_world=1`) matches original `repack_expert_node_to_b12x` bit-for-bit!
            let lay1 = StageSlabLayout::for_mxfp4_b12x_slice(h, inter, 1);
            let mut s_new = vec![0u8; lay1.slab_bytes + 64];
            let mut s_old = vec![0u8; lay1.slab_bytes + 64];
            let o1 = (64 - (s_new.as_ptr() as usize % 64)) % 64;
            let o2 = (64 - (s_old.as_ptr() as usize % 64)) % 64;
            unsafe {
                repack_expert_tp_slice_mxfp4_b12x(&shards, geom, &lay1, 0, 0, s_new.as_mut_ptr().add(o1), 0, 1);
                for (n, sh) in shards.iter().enumerate() {
                    repack_expert_node_to_b12x(sh, geom, &lay1, n, 0, 0, s_old.as_mut_ptr().add(o2));
                }
            }
            assert_eq!(&s_new[o1..o1 + lay1.slab_bytes], &s_old[o2..o2 + lay1.slab_bytes], "TP1 slice mismatch");
        }
    }

    #[test]
    fn test_misaligned_slab_and_non_32_row_remainders() {
        let (shards, _w1, _s1, _w3, _s3, _w2, _s2) = build_synthetic_shards(1, 512, 768);
        let geom = MoeGeometry { hidden: 512, inter: 768, num_experts: 1, act: GatedAct::SwiGlu };

        // 1. Non-64B aligned destination pointer + non-32-multiple row ranges in TP1 repack & unpack roundtrip
        let lay1 = StageSlabLayout::for_mxfp4_b12x_slice(512, 768, 1);
        let mut ref_slab = vec![0u8; lay1.slab_bytes + 64];
        let mut mis_slab = vec![0u8; lay1.slab_bytes + 128];
        let aligned_off = (64 - (ref_slab.as_ptr() as usize % 64)) % 64;
        // Force +16 byte misalignment relative to 64B cache line
        let misaligned_off = ((64 - (mis_slab.as_ptr() as usize % 64)) % 64) + 16;

        let gu_splits = [(0usize, 19usize), (19, 53), (53, 301), (301, 768)];
        let dn_splits = [(0usize, 13usize), (13, 77), (77, 250), (250, 512)];
        unsafe {
            repack_expert_node_to_b12x(&shards[0], geom, &lay1, 0, 0, 0, ref_slab.as_mut_ptr().add(aligned_off));
            for i in 0..4 {
                repack_expert_node_range_to_b12x(
                    &shards[0],
                    geom,
                    &lay1,
                    0,
                    0,
                    0,
                    mis_slab.as_mut_ptr().add(misaligned_off),
                    gu_splits[i].0,
                    gu_splits[i].1,
                    dn_splits[i].0,
                    dn_splits[i].1,
                );
            }
        }
        assert_eq!(
            &mis_slab[misaligned_off..misaligned_off + lay1.slab_bytes],
            &ref_slab[aligned_off..aligned_off + lay1.slab_bytes],
            "Misaligned + non-32-row split TP1 repack mismatch"
        );

        // Verify non-32-row split unpack roundtrip back into a blank synthetic shard
        let dst_shard = NodeWeightShard::alloc_synthetic(geom, 1, 0, 1, false).unwrap();
        unsafe {
            let dst_off = dst_shard.slot_offset_for(0, 0);
            for i in 0..4 {
                unpack_expert_node_range_from_slab(
                    &dst_shard,
                    geom,
                    ExpertFormat::Mxfp4Block32,
                    1,
                    0,
                    mis_slab.as_ptr().add(misaligned_off),
                    dst_off,
                    gu_splits[i].0,
                    gu_splits[i].1,
                    dn_splits[i].0,
                    dn_splits[i].1,
                );
            }
            let src_bytes = std::slice::from_raw_parts(shards[0].gate_up_ptr(0), shards[0].stride_lut[0] as usize);
            let dst_bytes = std::slice::from_raw_parts(dst_shard.gate_up_ptr(0), dst_shard.stride_lut[0] as usize);
            assert_eq!(dst_bytes, src_bytes, "Non-32-row split unpack roundtrip mismatch");
        }

        // 2. Non-64B aligned + non-32-row splits for TP2 (256x128) and TP4 (n64_repack)
        for &tp_world in &[2usize, 4usize] {
            let inter_s = 768 / tp_world;
            let lay = StageSlabLayout::for_mxfp4_b12x_slice(512, inter_s, 1);
            for rank in 0..tp_world {
                let mut ref_tp = vec![0u8; lay.slab_bytes + 64];
                let mut split_tp = vec![0u8; lay.slab_bytes + 128];
                let ro = (64 - (ref_tp.as_ptr() as usize % 64)) % 64;
                let mo = ((64 - (split_tp.as_ptr() as usize % 64)) % 64) + 16;
                unsafe {
                    repack_expert_tp_slice_mxfp4_b12x(&shards, geom, &lay, 0, 0, ref_tp.as_mut_ptr().add(ro), rank, tp_world);
                    for i in 0..4 {
                        repack_expert_tp_slice_shard_range_mxfp4_b12x(
                            &shards[0],
                            geom,
                            &lay,
                            0,
                            0,
                            split_tp.as_mut_ptr().add(mo),
                            rank,
                            tp_world,
                            gu_splits[i].0,
                            gu_splits[i].1,
                            dn_splits[i].0,
                            dn_splits[i].1,
                        );
                    }
                }
                assert_eq!(
                    &split_tp[mo..mo + lay.slab_bytes],
                    &ref_tp[ro..ro + lay.slab_bytes],
                    "Misaligned + non-32-row split TP{tp_world} rank={rank} mismatch"
                );
            }
        }
    }

    #[test]
    fn test_p1_2_mxfp4_b12x_tp1_tp2_tp4_tail_0ulp() {
        // Explicit 0-ULP parity test for all 7 flipped k32-outer/r8-inner loops across:
        // - TP1 (inter=2304, h=5120 -> 256x128 swizzle)
        // - TP2 (inter_s=1152 -> 256x128 swizzle)
        // - TP4 (inter_s=576 -> n64_repack with rem_k_words2 = (576/8) % 16 = 8 > 0 tail!)
        let (shards, w1, s1, w3, s3, w2, s2) = build_synthetic_shards(8, 5120, 2304);
        let geom = MoeGeometry { hidden: 5120, inter: 2304, num_experts: 1, act: GatedAct::SwiGlu };

        // 1. TP1 full 8-node repack vs exact scalar reference
        let lay1 = StageSlabLayout::for_mxfp4_b12x_slice(geom.hidden, geom.inter, 1);
        let mut slab1 = vec![0u8; lay1.slab_bytes + 64];
        let o1 = (64 - (slab1.as_ptr() as usize % 64)) % 64;
        unsafe {
            for (n, sh) in shards.iter().enumerate() {
                repack_expert_node_to_b12x(sh, geom, &lay1, n, 0, 0, slab1.as_mut_ptr().add(o1));
            }
        }
        let mut w_ug_full = Vec::with_capacity(2 * geom.inter * (geom.hidden / 2));
        w_ug_full.extend_from_slice(&w3);
        w_ug_full.extend_from_slice(&w1);
        let ref_w1_tp1 = ref_256_w(&w_ug_full, 2 * geom.inter, geom.hidden);
        let ref_w2_tp1 = ref_256_w(&w2, geom.hidden, geom.inter);
        let got_w1_tp1 = unsafe {
            std::slice::from_raw_parts(slab1.as_ptr().add(o1 + lay1.w1_fp4_off) as *const u32, ref_w1_tp1.len())
        };
        let got_w2_tp1 = unsafe {
            std::slice::from_raw_parts(slab1.as_ptr().add(o1 + lay1.w2_fp4_off) as *const u32, ref_w2_tp1.len())
        };
        assert_eq!(got_w1_tp1, &ref_w1_tp1[..], "P1-2 TP1 w1 0-ULP mismatch");
        assert_eq!(got_w2_tp1, &ref_w2_tp1[..], "P1-2 TP1 w2 0-ULP mismatch");

        // 2. TP2 (256x128) & TP4 (n64 with rem_k_words2 = 8 > 0 tail) across all ranks on 8-node shards
        for &tp_world in &[2usize, 4usize] {
            let inter_s = geom.inter / tp_world;
            let lay = StageSlabLayout::for_mxfp4_b12x_slice(geom.hidden, inter_s, 1);
            let mut slab = vec![0u8; lay.slab_bytes + 64];
            let off = (64 - (slab.as_ptr() as usize % 64)) % 64;
            for r in 0..tp_world {
                unsafe {
                    repack_expert_tp_slice_mxfp4_b12x(&shards, geom, &lay, 0, 0, slab.as_mut_ptr().add(off), r, tp_world);
                }
                let a = r * inter_s;
                let b = a + inter_s;
                let mut w_ug = Vec::with_capacity(2 * inter_s * (geom.hidden / 2));
                w_ug.extend_from_slice(&w3[a * (geom.hidden / 2)..b * (geom.hidden / 2)]);
                w_ug.extend_from_slice(&w1[a * (geom.hidden / 2)..b * (geom.hidden / 2)]);
                let mut s_ug = Vec::with_capacity(2 * inter_s * (geom.hidden / 32));
                s_ug.extend_from_slice(&s3[a * (geom.hidden / 32)..b * (geom.hidden / 32)]);
                s_ug.extend_from_slice(&s1[a * (geom.hidden / 32)..b * (geom.hidden / 32)]);
                let mut w2_s = Vec::with_capacity(geom.hidden * (inter_s / 2));
                let mut s2_s = Vec::with_capacity(geom.hidden * (inter_s / 32));
                for hr in 0..geom.hidden {
                    w2_s.extend_from_slice(&w2[hr * (geom.inter / 2) + a / 2..hr * (geom.inter / 2) + b / 2]);
                    s2_s.extend_from_slice(&s2[hr * (geom.inter / 32) + a / 32..hr * (geom.inter / 32) + b / 32]);
                }
                let (ref_w1, ref_s1, ref_w2, ref_s2) = if tp_world == 2 {
                    (
                        ref_256_w(&w_ug, 2 * inter_s, geom.hidden),
                        ref_256_s(&s_ug, 2 * inter_s, geom.hidden),
                        ref_256_w(&w2_s, geom.hidden, inter_s),
                        ref_256_s(&s2_s, geom.hidden, inter_s),
                    )
                } else {
                    assert_eq!((inter_s / 8) % 16, 8, "TP4 DS4.1 must exercise rem_k_words2 > 0 tail");
                    (
                        ref_n64_w(&w_ug, 2 * inter_s, geom.hidden, inter_s),
                        ref_n64_s(&s_ug, 2 * inter_s, geom.hidden, inter_s),
                        ref_n64_w(&w2_s, geom.hidden, inter_s, geom.hidden),
                        ref_n64_s(&s2_s, geom.hidden, inter_s, geom.hidden),
                    )
                };
                let got_w1 = unsafe {
                    std::slice::from_raw_parts(slab.as_ptr().add(off + lay.w1_fp4_off) as *const u32, ref_w1.len())
                };
                let got_s1 = &slab[off + lay.w1_bs_off..off + lay.w1_bs_off + ref_s1.len()];
                let got_w2 = unsafe {
                    std::slice::from_raw_parts(slab.as_ptr().add(off + lay.w2_fp4_off) as *const u32, ref_w2.len())
                };
                let got_s2 = &slab[off + lay.w2_bs_off..off + lay.w2_bs_off + ref_s2.len()];
                assert_eq!(got_w1, &ref_w1[..], "P1-2 TP{tp_world} rank={r} w1 0-ULP mismatch");
                assert_eq!(got_s1, &ref_s1[..], "P1-2 TP{tp_world} rank={r} s1 0-ULP mismatch");
                assert_eq!(got_w2, &ref_w2[..], "P1-2 TP{tp_world} rank={r} w2 0-ULP mismatch");
                assert_eq!(got_s2, &ref_s2[..], "P1-2 TP{tp_world} rank={r} s2 0-ULP mismatch");
            }
        }
    }

    fn decode_fp4_e2m1(nib: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = LUT[(nib & 0x7) as usize];
        if (nib & 0x8) != 0 { -v } else { v }
    }

    fn decode_ue8m0(b: u8) -> f32 {
        if b == 0 { 0.0 } else { f32::from_bits((b as u32) << 23) }
    }

    fn decode_fp8_e4m3fn(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as u32;
        if exp == 0 {
            sign * (mant as f32) * 2.0f32.powi(-9)
        } else if exp == 15 && mant == 7 {
            0.0
        } else {
            sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    fn unswizzle_256_w(words: &[u32], rows: usize, k: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * (k / 2)];
        let (nt, kt) = (rows / 256, k / 128);
        for t in 0..nt {
            for k_idx in 0..kt {
                let tile = &words[(t * kt + k_idx) * 4096..];
                for r_in in 0..256 {
                    let row = t * 256 + r_in;
                    let (n8c, n8, r8) = (r_in >> 5, (r_in & 31) >> 3, r_in & 7);
                    for k32 in 0..4 {
                        for cgrp in 0..4 {
                            let w = tile[(n8c << 7) + (k32 << 10) + (r8 << 4) + (cgrp << 2) + n8];
                            let dst = row * (k / 2) + k_idx * 64 + k32 * 16 + cgrp * 4;
                            out[dst..dst + 4].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                }
            }
        }
        out
    }

    fn unswizzle_256_s(bytes: &[u8], rows: usize, k: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * (k / 32)];
        let (nt, kt) = (rows / 256, k / 128);
        for t in 0..nt {
            for k_idx in 0..kt {
                let tile = &bytes[(t * kt + k_idx) * 1024..];
                for r_in in 0..256 {
                    let row = t * 256 + r_in;
                    let dst = row * (k / 32) + k_idx * 4;
                    out[dst..dst + 4].copy_from_slice(&tile[r_in * 4..r_in * 4 + 4]);
                }
            }
        }
        out
    }

    fn unswizzle_cutlass_128x4(u32s: &[u32], rows: usize, s_row_bytes: usize) -> Vec<u8> {
        let cg_cnt = s_row_bytes / 4;
        let mut out = vec![0u8; rows * s_row_bytes];
        for r in 0..rows {
            let base = ((r >> 7) * cg_cnt) * 128 + (r & 31) * 4 + ((r >> 5) & 3);
            for cg in 0..cg_cnt {
                let dst = r * s_row_bytes + cg * 4;
                out[dst..dst + 4].copy_from_slice(&u32s[base + cg * 128].to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn test_t1_5_tp2_mxfp4_b12x_slice_0ulp_identity() {
        let (h, inter) = (5120usize, 2304usize);
        let inter_s = inter / 2;
        let (shards, _, _, _, _, _, _) = build_synthetic_shards(4, h, inter);
        let geom = MoeGeometry { hidden: h, inter, num_experts: 1, act: GatedAct::SwiGlu };
        let slice_geom = MoeGeometry { inter: inter_s, ..geom };

        let lay1 = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Mxfp4Block32, geom, 1, 2);
        let mut slab1 = vec![0u8; lay1.slab_bytes + 64];
        let o1 = (64 - (slab1.as_ptr() as usize % 64)) % 64;
        unsafe { repack_expert_tp_slice_b12x_ex(&shards, geom, &lay1, 0, 0, slab1.as_mut_ptr().add(o1), 0, 1); }

        let lay2 = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Mxfp4Block32, slice_geom, 1, 2);
        let mut slabs_full = [vec![0u8; lay2.slab_bytes + 64], vec![0u8; lay2.slab_bytes + 64]];
        let mut slabs_chk = [vec![0u8; lay2.slab_bytes + 64], vec![0u8; lay2.slab_bytes + 64]];
        let offs_full: [usize; 2] = std::array::from_fn(|r| (64 - (slabs_full[r].as_ptr() as usize % 64)) % 64);
        let offs_chk: [usize; 2] = std::array::from_fn(|r| (64 - (slabs_chk[r].as_ptr() as usize % 64)) % 64);
        for rank in 0..2 {
            unsafe {
                repack_expert_tp_slice_b12x_ex(&shards, geom, &lay2, 0, 0, slabs_full[rank].as_mut_ptr().add(offs_full[rank]), rank, 2);
                for sh in &shards {
                    for g0 in (0..sh.inter_per_node).step_by(32) {
                        repack_expert_tp_slice_shard_range_b12x_ex(
                            sh, geom, &lay2, 0, 0, slabs_chk[rank].as_mut_ptr().add(offs_chk[rank]),
                            rank, 2, g0, (g0 + 32).min(sh.inter_per_node), 0, 0,
                        );
                    }
                    for d0 in (0..sh.hidden_per_node).step_by(32) {
                        repack_expert_tp_slice_shard_range_b12x_ex(
                            sh, geom, &lay2, 0, 0, slabs_chk[rank].as_mut_ptr().add(offs_chk[rank]),
                            rank, 2, 0, 0, d0, (d0 + 32).min(sh.hidden_per_node),
                        );
                    }
                }
            }
            assert_eq!(
                &slabs_full[rank][offs_full[rank]..offs_full[rank] + lay2.slab_bytes],
                &slabs_chk[rank][offs_chk[rank]..offs_chk[rank] + lay2.slab_bytes],
                "TP2 MXFP4 rank={rank} 32-row chunked vs full repack mismatch"
            );
        }

        let unswizzle_slab = |slab: &[u8], off: usize, lay: &StageSlabLayout, i_dim: usize| {
            let w1_u32 = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(off + lay.w1_fp4_off) as *const u32, lay.w1_fp4_bytes / 4) };
            let s1_u8 = &slab[off + lay.w1_bs_off..off + lay.w1_bs_off + lay.w1_bs_bytes];
            let w2_u32 = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(off + lay.w2_fp4_off) as *const u32, lay.w2_fp4_bytes / 4) };
            let s2_u8 = &slab[off + lay.w2_bs_off..off + lay.w2_bs_off + lay.w2_bs_bytes];
            (unswizzle_256_w(w1_u32, 2 * i_dim, h), unswizzle_256_s(s1_u8, 2 * i_dim, h),
             unswizzle_256_w(w2_u32, h, i_dim), unswizzle_256_s(s2_u8, h, i_dim))
        };
        let (w1_t1, s1_t1, w2_t1, s2_t1) = unswizzle_slab(&slab1, o1, &lay1, inter);
        let (w1_r0, s1_r0, w2_r0, s2_r0) = unswizzle_slab(&slabs_full[0], offs_full[0], &lay2, inter_s);
        let (w1_r1, s1_r1, w2_r1, s2_r1) = unswizzle_slab(&slabs_full[1], offs_full[1], &lay2, inter_s);

        let x: Vec<f32> = (0..h).map(|k| (((k * 17 + 5) % 23) as f32 - 11.0) * 0.03125).collect();
        let dot_mx = |w: &[u8], s: &[u8], row: usize, k_len: usize, inp: &[f32]| -> f64 {
            let mut acc = 0.0f64;
            for blk in 0..(k_len / 32) {
                let sc = decode_ue8m0(s[row * (k_len / 32) + blk]) as f64;
                let woff = row * (k_len / 2) + blk * 16;
                let mut bsum = 0.0f64;
                for j in 0..16 {
                    let byte = w[woff + j];
                    bsum += (decode_fp4_e2m1(byte & 0x0F) as f64) * (inp[blk * 32 + j * 2] as f64);
                    bsum += (decode_fp4_e2m1(byte >> 4) as f64) * (inp[blk * 32 + j * 2 + 1] as f64);
                }
                acc += bsum * sc;
            }
            acc
        };
        let run_mid = |w1: &[u8], s1: &[u8], i_dim: usize| -> Vec<f32> {
            (0..i_dim).map(|r| {
                let up = dot_mx(w1, s1, r, h, &x) as f32;
                let gate = dot_mx(w1, s1, i_dim + r, h, &x) as f32;
                (gate / (1.0 + (-gate).exp())) * up
            }).collect()
        };
        let mid_t1 = run_mid(&w1_t1, &s1_t1, inter);
        let mid_r0 = run_mid(&w1_r0, &s1_r0, inter_s);
        let mid_r1 = run_mid(&w1_r1, &s1_r1, inter_s);
        for i in 0..inter_s {
            assert_eq!(mid_t1[i].to_bits(), mid_r0[i].to_bits(), "MXFP4 TP2 R0 mid[{i}] 0-ULP mismatch");
            assert_eq!(mid_t1[inter_s + i].to_bits(), mid_r1[i].to_bits(), "MXFP4 TP2 R1 mid[{i}] 0-ULP mismatch");
        }
        for hr in (0..h).step_by(64) {
            let y_t1 = dot_mx(&w2_t1, &s2_t1, hr, inter, &mid_t1);
            let y_r0 = dot_mx(&w2_r0, &s2_r0, hr, inter_s, &mid_r0);
            let y_r1 = dot_mx(&w2_r1, &s2_r1, hr, inter_s, &mid_r1);
            assert_eq!((y_t1 as f32).to_bits(), ((y_r0 + y_r1) as f32).to_bits(), "MXFP4 TP2 down row {hr} mismatch");
        }
    }

    #[test]
    fn test_t1_5_tp2_nvfp4_b12x_slice_0ulp_identity() {
        let (h, inter) = (6144usize, 2048usize);
        let inter_s = inter / 2;
        let geom = MoeGeometry { hidden: h, inter, num_experts: 1, act: GatedAct::SwiGlu };
        let slice_geom = MoeGeometry { inter: inter_s, ..geom };

        let mx_lay = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Mxfp4Block32, slice_geom, 1, 2);
        let nv_lay1 = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Nvfp4B12xBlock16, slice_geom, 1, 1);
        let nv_lay2 = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Nvfp4B12xBlock16, slice_geom, 1, 2);
        assert!(nv_lay1.slab_bytes > mx_lay.slab_bytes, "NVFP4(g1=1) slab must exceed MXFP4 slab");
        assert!(nv_lay2.slab_bytes > mx_lay.slab_bytes, "NVFP4(g1=2) slab must exceed MXFP4 slab");

        let (num_nodes, h_s16, i_s16) = (4usize, h / 16, inter / 16);
        let gu_rb = ExpertFormat::Nvfp4B12xBlock16.gate_up_row_bytes(h);
        let dn_rb = ExpertFormat::Nvfp4B12xBlock16.down_row_bytes(inter);
        let mut w_g = vec![0u8; inter * (h / 2)];
        let mut s_g = vec![0u8; inter * h_s16];
        let mut w_u = vec![0u8; inter * (h / 2)];
        let mut s_u = vec![0u8; inter * h_s16];
        let mut w_d = vec![0u8; h * (inter / 2)];
        let mut s_d = vec![0u8; h * i_s16];
        for (i, b) in w_g.iter_mut().enumerate() { *b = ((i * 7 + 3) & 0xFF) as u8; }
        for (i, b) in w_u.iter_mut().enumerate() { *b = ((i * 13 + 17) & 0xFF) as u8; }
        for (i, b) in w_d.iter_mut().enumerate() { *b = ((i * 29 + 31) & 0xFF) as u8; }
        let mk_e4m3 = |v: usize| -> u8 { (((4 + (v % 7)) as u8) << 3) | ((v % 8) as u8) };
        for (i, b) in s_g.iter_mut().enumerate() { *b = mk_e4m3(i * 3 + 1); }
        for (i, b) in s_u.iter_mut().enumerate() { *b = mk_e4m3(i * 5 + 2); }
        for (i, b) in s_d.iter_mut().enumerate() { *b = mk_e4m3(i * 7 + 4); }

        let meta = crate::Nvfp4ExpertMeta {
            w13_amax: 12.0, w13_denom: 1.0, w2_amax: 8.0, w2_denom: 1.0,
            scale_gu: 0.015625, scale_dn: 0.03125, scale_up: 0.0234375, _pad: [0u32; 9],
        };
        let mut shards = Vec::with_capacity(num_nodes);
        for n in 0..num_nodes {
            let sh = NodeWeightShard::alloc_synthetic_with_formats(
                geom, num_nodes, n, &[ExpertFormat::Nvfp4B12xBlock16], 1, false,
            ).unwrap();
            let (i_off, h_off) = (sh.inter_col_offset, sh.hidden_col_offset);
            unsafe {
                *(sh.raw_slot_ptr(0) as *mut crate::Nvfp4ExpertMeta) = meta;
                let gu_ptr = sh.gate_up_ptr(0) as *mut u8;
                for r in 0..sh.inter_per_node {
                    let gr = i_off + r;
                    let dst = std::slice::from_raw_parts_mut(gu_ptr.add(r * gu_rb), gu_rb);
                    dst[..h_s16].copy_from_slice(&s_g[gr * h_s16..(gr + 1) * h_s16]);
                    dst[h_s16..2 * h_s16].copy_from_slice(&s_u[gr * h_s16..(gr + 1) * h_s16]);
                    let dst_w = &mut dst[2 * h_s16..];
                    for blk in 0..(h / 32) {
                        dst_w[blk * 32..blk * 32 + 16].copy_from_slice(&w_g[gr * (h / 2) + blk * 16..gr * (h / 2) + blk * 16 + 16]);
                        dst_w[blk * 32 + 16..blk * 32 + 32].copy_from_slice(&w_u[gr * (h / 2) + blk * 16..gr * (h / 2) + blk * 16 + 16]);
                    }
                }
                let dn_ptr = sh.down_ptr(0) as *mut u8;
                for r in 0..sh.hidden_per_node {
                    let hr = h_off + r;
                    let dst = std::slice::from_raw_parts_mut(dn_ptr.add(r * dn_rb), dn_rb);
                    dst[..i_s16].copy_from_slice(&s_d[hr * i_s16..(hr + 1) * i_s16]);
                    dst[i_s16..i_s16 + inter / 2].copy_from_slice(&w_d[hr * (inter / 2)..(hr + 1) * (inter / 2)]);
                }
            }
            shards.push(sh);
        }

        let x: Vec<f32> = (0..h).map(|k| (((k * 19 + 7) % 29) as f32 - 14.0) * 0.015625).collect();
        let dot_nv = |w: &[u8], s: &[u8], row: usize, k_len: usize, inp: &[f32], outer: f32| -> f64 {
            let mut acc = 0.0f64;
            for blk in 0..(k_len / 16) {
                let sc = decode_fp8_e4m3fn(s[row * (k_len / 16) + blk]) as f64;
                let woff = row * (k_len / 2) + blk * 8;
                let mut bsum = 0.0f64;
                for j in 0..8 {
                    let byte = w[woff + j];
                    bsum += (decode_fp4_e2m1(byte & 0x0F) as f64) * (inp[blk * 16 + j * 2] as f64);
                    bsum += (decode_fp4_e2m1(byte >> 4) as f64) * (inp[blk * 16 + j * 2 + 1] as f64);
                }
                acc += bsum * sc;
            }
            acc * (outer as f64)
        };

        for &g1_cols in &[1usize, 2usize] {
            let lay1 = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Nvfp4B12xBlock16, geom, 1, g1_cols);
            let lay2 = StageSlabLayout::for_tp_slice_ex(ExpertFormat::Nvfp4B12xBlock16, slice_geom, 1, g1_cols);
            let mut slab1 = vec![0u8; lay1.slab_bytes + 64];
            let o1 = (64 - (slab1.as_ptr() as usize % 64)) % 64;
            unsafe {
                for (n, sh) in shards.iter().enumerate() {
                    repack_expert_node_to_b12x(sh, geom, &lay1, n, 0, 0, slab1.as_mut_ptr().add(o1));
                }
            }
            let mut slabs_full = [vec![0u8; lay2.slab_bytes + 64], vec![0u8; lay2.slab_bytes + 64]];
            let mut slabs_chk = [vec![0u8; lay2.slab_bytes + 64], vec![0u8; lay2.slab_bytes + 64]];
            let offs_full: [usize; 2] = std::array::from_fn(|r| (64 - (slabs_full[r].as_ptr() as usize % 64)) % 64);
            let offs_chk: [usize; 2] = std::array::from_fn(|r| (64 - (slabs_chk[r].as_ptr() as usize % 64)) % 64);

            for rank in 0..2 {
                unsafe {
                    repack_expert_tp_slice_b12x_ex(&shards, geom, &lay2, 0, 0, slabs_full[rank].as_mut_ptr().add(offs_full[rank]), rank, 2);
                    for sh in &shards {
                        for g0 in (0..sh.inter_per_node).step_by(32) {
                            repack_expert_tp_slice_shard_range_b12x_ex(
                                sh, geom, &lay2, 0, 0, slabs_chk[rank].as_mut_ptr().add(offs_chk[rank]),
                                rank, 2, g0, (g0 + 32).min(sh.inter_per_node), 0, 0,
                            );
                        }
                        for d0 in (0..sh.hidden_per_node).step_by(32) {
                            repack_expert_tp_slice_shard_range_b12x_ex(
                                sh, geom, &lay2, 0, 0, slabs_chk[rank].as_mut_ptr().add(offs_chk[rank]),
                                rank, 2, 0, 0, d0, (d0 + 32).min(sh.hidden_per_node),
                            );
                        }
                    }
                }
                assert_eq!(
                    &slabs_full[rank][offs_full[rank]..offs_full[rank] + lay2.slab_bytes],
                    &slabs_chk[rank][offs_chk[rank]..offs_chk[rank] + lay2.slab_bytes],
                    "TP2 NVFP4(g1={g1_cols}) rank={rank} 32-row chunked vs full mismatch"
                );
                let g1_got = unsafe { std::slice::from_raw_parts(slabs_full[rank].as_ptr().add(offs_full[rank] + lay2.g1_off) as *const f32, g1_cols) };
                let g2_got = unsafe { *(slabs_full[rank].as_ptr().add(offs_full[rank] + lay2.g2_off) as *const f32) };
                assert_eq!(g1_got[0].to_bits(), meta.effective_scale_up().to_bits(), "g1[0] must be verbatim");
                if g1_cols == 2 { assert_eq!(g1_got[1].to_bits(), meta.scale_gu.to_bits(), "g1[1] must be verbatim"); }
                assert_eq!(g2_got.to_bits(), meta.scale_dn.to_bits(), "g2 must be verbatim");
            }

            let extract_nv = |slab: &[u8], off: usize, lay: &StageSlabLayout, i_dim: usize| {
                let w1 = slab[off + lay.w1_fp4_off..off + lay.w1_fp4_off + lay.w1_fp4_bytes].to_vec();
                let s1_u32 = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(off + lay.w1_bs_off) as *const u32, lay.w1_bs_bytes / 4) };
                let s1 = unswizzle_cutlass_128x4(s1_u32, 2 * i_dim, h / 16);
                let w2 = slab[off + lay.w2_fp4_off..off + lay.w2_fp4_off + lay.w2_fp4_bytes].to_vec();
                let s2_u32 = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(off + lay.w2_bs_off) as *const u32, lay.w2_bs_bytes / 4) };
                let s2 = unswizzle_cutlass_128x4(s2_u32, h, i_dim / 16);
                let g1_slice = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(off + lay.g1_off) as *const f32, g1_cols) };
                let g1_up = g1_slice[0];
                let g1_gate = if g1_cols == 2 { g1_slice[1] } else { g1_slice[0] };
                let g2 = unsafe { *(slab.as_ptr().add(off + lay.g2_off) as *const f32) };
                (w1, s1, w2, s2, g1_up, g1_gate, g2)
            };
            let (w1_t1, s1_t1, w2_t1, s2_t1, g1u_1, g1g_1, g2_1) = extract_nv(&slab1, o1, &lay1, inter);
            let (w1_r0, s1_r0, w2_r0, s2_r0, g1u_0, g1g_0, g2_0) = extract_nv(&slabs_full[0], offs_full[0], &lay2, inter_s);
            let (w1_r1, s1_r1, w2_r1, s2_r1, g1u_r1, g1g_r1, g2_r1) = extract_nv(&slabs_full[1], offs_full[1], &lay2, inter_s);

            let run_mid_nv = |w1: &[u8], s1: &[u8], i_dim: usize, su: f32, sg: f32| -> Vec<f32> {
                (0..i_dim).map(|r| {
                    let up = dot_nv(w1, s1, r, h, &x, su) as f32;
                    let gate = dot_nv(w1, s1, i_dim + r, h, &x, sg) as f32;
                    (gate / (1.0 + (-gate).exp())) * up
                }).collect()
            };
            let mid_t1 = run_mid_nv(&w1_t1, &s1_t1, inter, g1u_1, g1g_1);
            let mid_r0 = run_mid_nv(&w1_r0, &s1_r0, inter_s, g1u_0, g1g_0);
            let mid_r1 = run_mid_nv(&w1_r1, &s1_r1, inter_s, g1u_r1, g1g_r1);
            for i in 0..inter_s {
                assert_eq!(mid_t1[i].to_bits(), mid_r0[i].to_bits(), "NVFP4(g1={g1_cols}) R0 mid[{i}] 0-ULP mismatch");
                assert_eq!(mid_t1[inter_s + i].to_bits(), mid_r1[i].to_bits(), "NVFP4(g1={g1_cols}) R1 mid[{i}] 0-ULP mismatch");
            }
            for hr in (0..h).step_by(64) {
                let y_t1 = dot_nv(&w2_t1, &s2_t1, hr, inter, &mid_t1, g2_1);
                let y_r0 = dot_nv(&w2_r0, &s2_r0, hr, inter_s, &mid_r0, g2_0);
                let y_r1 = dot_nv(&w2_r1, &s2_r1, hr, inter_s, &mid_r1, g2_r1);
                assert_eq!((y_t1 as f32).to_bits(), ((y_r0 + y_r1) as f32).to_bits(), "NVFP4(g1={g1_cols}) down row {hr} mismatch");
            }
        }
    }
}
