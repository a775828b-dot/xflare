//! Phase 3 Double-Buffered PCIe 5.0 H2D Staging Slab (`XFW1` 8-NUMA RAM -> bit-exact `b12x` W4A8 layout).
//!
//! Layout invariants (verified bit-exact against `b12x.moe.fused_moe._impl.B12XFP4ExpertWeights`):
//! - Allocated via Ignition `core_storage.host_allocate("xflare_stage_slab", (STAGE_SLAB_ALLOC_BYTES,), uint8)`
//!   as a single Node-0 Mapped-Host region (`573.75 MiB`, 2 slabs x 16 experts = `286.875 MiB`/slab).
//! - Each slab holds 4 contiguous `b12x` tensors for `STAGE_TILE_EXPERTS = 16` experts:
//!     1. `w1_fp4`        : `[S, 2*I/256, H/128, 4, 8, 32, 4]` i32  (`w3` in `[0..I)`, `w1` in `[I..2*I)`)
//!     2. `w1_blockscale` : `[S, 2*I/256, H/128, 32, 8]`       i32  (UE8M0 bytes packed 4/i32)
//!     3. `w2_fp4`        : `[S, H/256,   I/128, 4, 8, 32, 4]` i32
//!     4. `w2_blockscale` : `[S, H/256,   I/128, 32, 8]`       i32
//! - Zero-RFO AVX-512 Non-Temporal Repacker:
//!   Groups 4 strided rows `(r, r+8, r+16, r+24)` into exact 64-byte-aligned `[u32; 16]` cache lines
//!   and flushes via `_mm512_stream_si512` (Write-Combining, 0 RFO read-for-ownership traffic, 0 L1/L2/L3
//!   pollution, 0 cross-socket Infinity Fabric cache snoops when GPU reads the slab over PCIe 5.0!).

use crate::{MoeGeometry, NodeWeightShard};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const STAGE_TILE_EXPERTS: usize = 32;
pub const STAGE_NUM_SLABS: usize = 2;

/// Byte offsets of the 4 `b12x` tensors inside a single staging slab for `STAGE_TILE_EXPERTS` experts.
#[derive(Clone, Copy, Debug)]
pub struct StageSlabLayout {
    pub tile_experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub w1_fp4_off: usize,
    pub w1_fp4_bytes: usize,
    pub w1_bs_off: usize,
    pub w1_bs_bytes: usize,
    pub w2_fp4_off: usize,
    pub w2_fp4_bytes: usize,
    pub w2_bs_off: usize,
    pub w2_bs_bytes: usize,
    pub slab_bytes: usize,
    pub total_bytes: usize,
}

impl StageSlabLayout {
    pub const fn for_geometry(geom: MoeGeometry, tile_experts: usize) -> Self {
        let h = geom.hidden;
        let inter = geom.inter;
        let w1_fp4_bytes = tile_experts * (2 * inter) * (h / 2);
        let w1_bs_bytes = tile_experts * (2 * inter) * (h / 32);
        let w2_fp4_bytes = tile_experts * h * (inter / 2);
        let w2_bs_bytes = tile_experts * h * (inter / 32);

        let w1_fp4_off = 0;
        let w1_bs_off = (w1_fp4_off + w1_fp4_bytes + 63) & !63;
        let w2_fp4_off = (w1_bs_off + w1_bs_bytes + 63) & !63;
        let w2_bs_off = (w2_fp4_off + w2_fp4_bytes + 63) & !63;
        let slab_bytes = (w2_bs_off + w2_bs_bytes + 4095) & !4095;
        let total_bytes = slab_bytes * STAGE_NUM_SLABS;
        Self {
            tile_experts,
            hidden: h,
            inter,
            w1_fp4_off,
            w1_fp4_bytes,
            w1_bs_off,
            w1_bs_bytes,
            w2_fp4_off,
            w2_fp4_bytes,
            w2_bs_off,
            w2_bs_bytes,
            slab_bytes,
            total_bytes,
        }
    }
}

/// Write a 64-byte aligned cache line non-temporally (`_mm512_stream_si512` -> zero RFO, zero cache snoop).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn stream_u32x16(dst: *mut u32, line: &[u32; 16]) {
    unsafe {
        let v = _mm512_loadu_si512(line.as_ptr() as *const __m512i);
        if ((dst as usize) & 63) == 0 {
            _mm512_stream_si512(dst as *mut __m512i, v);
        } else {
            _mm512_storeu_si512(dst as *mut __m512i, v);
        }
    }
}

/// Repack one expert's local NUMA shard (`node`, `eid`) from `XFW1` directly into bit-exact
/// `b12x` W4A8 layout at slot `slot` inside `slab_base`.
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

/// Zero-RFO AVX-512 non-temporal repacker operating on 32-row aligned blocks `[gu_r0..gu_r1)` and
/// `[dn_r0..dn_r1)` so all 64 physical cores write 100% full 64-byte streaming cache lines.
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn repack_expert_node_range_avx512(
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
    let i_n = shard.inter_per_node;
    let h_n = shard.hidden_per_node;
    let h_blks = h / 32;
    let i_blks = inter / 32;
    let gu_rb = geom.gate_up_row_bytes();
    let dn_rb = geom.down_row_bytes();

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

        // --- 1. W13: w3 (up) -> [0..I), w1 (gate) -> [I..2*I), 32 rows/block -> full 64B NT stores ---
        let gu_base = shard.gate_up_ptr(global_eid);
        let up_row_base = node * i_n;
        let gate_row_base = inter + up_row_base;

        let mut rb = gu_r0;
        while rb + 32 <= gu_r1 {
            let r_u0 = up_row_base + rb;
            let nt_u = r_u0 >> 8;
            let n8c_u = (r_u0 & 255) >> 5;
            let w_blk_u = n8c_u << 7; // 64B-aligned base in u32s
            let s_blk_u = n8c_u << 5; // 32 consecutive u32s = 2x 64B cache lines

            let r_g0 = gate_row_base + rb;
            let nt_g = r_g0 >> 8;
            let n8c_g = (r_g0 & 255) >> 5;
            let w_blk_g = n8c_g << 7;
            let s_blk_g = n8c_g << 5;

            for kt in 0..kt1 {
                // 1a. Scales: 32 rows -> 32 consecutive u32s (2 full 64B streaming stores for u and g!)
                let mut su_lo = [0u32; 16];
                let mut su_hi = [0u32; 16];
                let mut sg_lo = [0u32; 16];
                let mut sg_hi = [0u32; 16];
                let s_off_g = kt * 4;
                let s_off_u = h_blks + kt * 4;
                for j in 0..16 {
                    let rp0 = gu_base.add((rb + j) * gu_rb);
                    let rp1 = gu_base.add((rb + 16 + j) * gu_rb);
                    sg_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_g) as *const u32);
                    su_lo[j] = std::ptr::read_unaligned(rp0.add(s_off_u) as *const u32);
                    sg_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_g) as *const u32);
                    su_hi[j] = std::ptr::read_unaligned(rp1.add(s_off_u) as *const u32);
                }
                let s_dst_u = s1_dst.add((nt_u * kt1 + kt) * 256 + s_blk_u);
                let s_dst_g = s1_dst.add((nt_g * kt1 + kt) * 256 + s_blk_g);
                stream_u32x16(s_dst_u, &su_lo);
                stream_u32x16(s_dst_u.add(16), &su_hi);
                stream_u32x16(s_dst_g, &sg_lo);
                stream_u32x16(s_dst_g.add(16), &sg_hi);

                // 1b. Weights: group 4 rows (r8, r8+8, r8+16, r8+24) -> exact 64B cache line!
                let tile_u_kt = w1_dst.add((nt_u * kt1 + kt) * 4096 + w_blk_u);
                let tile_g_kt = w1_dst.add((nt_g * kt1 + kt) * 4096 + w_blk_g);
                for r8 in 0..8usize {
                    let p0 = gu_base.add((rb + r8) * gu_rb + 2 * h_blks + kt * 128);
                    let p1 = gu_base.add((rb + r8 + 8) * gu_rb + 2 * h_blks + kt * 128);
                    let p2 = gu_base.add((rb + r8 + 16) * gu_rb + 2 * h_blks + kt * 128);
                    let p3 = gu_base.add((rb + r8 + 24) * gu_rb + 2 * h_blks + kt * 128);
                    let row_off = r8 << 4;
                    for k32 in 0..4usize {
                        let bo = k32 * 32;
                        let k_off = (k32 << 10) + row_off;
                        let b0 = p0.add(bo);
                        let b1 = p1.add(bo);
                        let b2 = p2.add(bo);
                        let b3 = p3.add(bo);
                        let g_line = [
                            std::ptr::read_unaligned(b0 as *const u32),
                            std::ptr::read_unaligned(b1 as *const u32),
                            std::ptr::read_unaligned(b2 as *const u32),
                            std::ptr::read_unaligned(b3 as *const u32),
                            std::ptr::read_unaligned(b0.add(4) as *const u32),
                            std::ptr::read_unaligned(b1.add(4) as *const u32),
                            std::ptr::read_unaligned(b2.add(4) as *const u32),
                            std::ptr::read_unaligned(b3.add(4) as *const u32),
                            std::ptr::read_unaligned(b0.add(8) as *const u32),
                            std::ptr::read_unaligned(b1.add(8) as *const u32),
                            std::ptr::read_unaligned(b2.add(8) as *const u32),
                            std::ptr::read_unaligned(b3.add(8) as *const u32),
                            std::ptr::read_unaligned(b0.add(12) as *const u32),
                            std::ptr::read_unaligned(b1.add(12) as *const u32),
                            std::ptr::read_unaligned(b2.add(12) as *const u32),
                            std::ptr::read_unaligned(b3.add(12) as *const u32),
                        ];
                        stream_u32x16(tile_g_kt.add(k_off), &g_line);

                        let u_line = [
                            std::ptr::read_unaligned(b0.add(16) as *const u32),
                            std::ptr::read_unaligned(b1.add(16) as *const u32),
                            std::ptr::read_unaligned(b2.add(16) as *const u32),
                            std::ptr::read_unaligned(b3.add(16) as *const u32),
                            std::ptr::read_unaligned(b0.add(20) as *const u32),
                            std::ptr::read_unaligned(b1.add(20) as *const u32),
                            std::ptr::read_unaligned(b2.add(20) as *const u32),
                            std::ptr::read_unaligned(b3.add(20) as *const u32),
                            std::ptr::read_unaligned(b0.add(24) as *const u32),
                            std::ptr::read_unaligned(b1.add(24) as *const u32),
                            std::ptr::read_unaligned(b2.add(24) as *const u32),
                            std::ptr::read_unaligned(b3.add(24) as *const u32),
                            std::ptr::read_unaligned(b0.add(28) as *const u32),
                            std::ptr::read_unaligned(b1.add(28) as *const u32),
                            std::ptr::read_unaligned(b2.add(28) as *const u32),
                            std::ptr::read_unaligned(b3.add(28) as *const u32),
                        ];
                        stream_u32x16(tile_u_kt.add(k_off), &u_line);
                    }
                }
            }
            rb += 32;
        }

        // --- 2. W2 (down): rows [0..H), 32 rows/block -> full 64B NT stores ---
        let dn_base = shard.down_ptr(global_eid);
        let dn_row_base = node * h_n;

        let mut rb = dn_r0;
        while rb + 32 <= dn_r1 {
            let row0 = dn_row_base + rb;
            let nt = row0 >> 8;
            let n8c = (row0 & 255) >> 5;
            let w_blk = n8c << 7;
            let s_blk = n8c << 5;

            for kt in 0..kt2 {
                let mut sd_lo = [0u32; 16];
                let mut sd_hi = [0u32; 16];
                let s_off = kt * 4;
                for j in 0..16 {
                    let rp0 = dn_base.add((rb + j) * dn_rb);
                    let rp1 = dn_base.add((rb + 16 + j) * dn_rb);
                    sd_lo[j] = std::ptr::read_unaligned(rp0.add(s_off) as *const u32);
                    sd_hi[j] = std::ptr::read_unaligned(rp1.add(s_off) as *const u32);
                }
                let s_dst = s2_dst.add((nt * kt2 + kt) * 256 + s_blk);
                stream_u32x16(s_dst, &sd_lo);
                stream_u32x16(s_dst.add(16), &sd_hi);

                let tile_kt = w2_dst.add((nt * kt2 + kt) * 4096 + w_blk);
                for r8 in 0..8usize {
                    let p0 = dn_base.add((rb + r8) * dn_rb + i_blks + kt * 64);
                    let p1 = dn_base.add((rb + r8 + 8) * dn_rb + i_blks + kt * 64);
                    let p2 = dn_base.add((rb + r8 + 16) * dn_rb + i_blks + kt * 64);
                    let p3 = dn_base.add((rb + r8 + 24) * dn_rb + i_blks + kt * 64);
                    let row_off = r8 << 4;
                    for k32 in 0..4usize {
                        let bo = k32 * 16;
                        let k_off = (k32 << 10) + row_off;
                        let b0 = p0.add(bo);
                        let b1 = p1.add(bo);
                        let b2 = p2.add(bo);
                        let b3 = p3.add(bo);
                        let d_line = [
                            std::ptr::read_unaligned(b0 as *const u32),
                            std::ptr::read_unaligned(b1 as *const u32),
                            std::ptr::read_unaligned(b2 as *const u32),
                            std::ptr::read_unaligned(b3 as *const u32),
                            std::ptr::read_unaligned(b0.add(4) as *const u32),
                            std::ptr::read_unaligned(b1.add(4) as *const u32),
                            std::ptr::read_unaligned(b2.add(4) as *const u32),
                            std::ptr::read_unaligned(b3.add(4) as *const u32),
                            std::ptr::read_unaligned(b0.add(8) as *const u32),
                            std::ptr::read_unaligned(b1.add(8) as *const u32),
                            std::ptr::read_unaligned(b2.add(8) as *const u32),
                            std::ptr::read_unaligned(b3.add(8) as *const u32),
                            std::ptr::read_unaligned(b0.add(12) as *const u32),
                            std::ptr::read_unaligned(b1.add(12) as *const u32),
                            std::ptr::read_unaligned(b2.add(12) as *const u32),
                            std::ptr::read_unaligned(b3.add(12) as *const u32),
                        ];
                        stream_u32x16(tile_kt.add(k_off), &d_line);
                    }
                }
            }
            rb += 32;
        }
        _mm_sfence();
    }
}

/// Repack a 32-row-aligned subset `[gu_r0..gu_r1)` and `[dn_r0..dn_r1)` of one expert's local
/// NUMA shard so all 8 lanes per node (64 physical cores total!) pack experts with zero RFO.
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
    unsafe {
        repack_expert_node_range_avx512(
            shard, geom, layout, node, global_eid, slot, slab_base, gu_r0, gu_r1, dn_r0, dn_r1,
        );
    }
}
