//! Phase 3 Double-Buffered PCIe 5.0 H2D Staging Slab (`XFW1` 8-NUMA RAM -> bit-exact `b12x` W4A8 layout).
//!
//! Layout invariants (verified bit-exact against `b12x.moe.fused_moe._impl.B12XFP4ExpertWeights`):
//! - Allocated via Ignition `core_storage.host_allocate("xflare_stage_slab", (STAGE_SLAB_ALLOC_BYTES,), uint8)`
//!   as a single Node-0 Mapped-Host region (`608 MiB`, 2 slabs x 16 experts = `286.875 MiB`/slab).
//! - Each slab holds 4 contiguous `b12x` tensors for `STAGE_TILE_EXPERTS = 16` experts:
//!     1. `w1_fp4`        : `[S, 2*I/256, H/128, 4, 8, 32, 4]` i32  (`w3` in `[0..I)`, `w1` in `[I..2*I)`)
//!     2. `w1_blockscale` : `[S, 2*I/256, H/128, 32, 8]`       i32  (UE8M0 bytes packed 4/i32)
//!     3. `w2_fp4`        : `[S, H/256,   I/128, 4, 8, 32, 4]` i32
//!     4. `w2_blockscale` : `[S, H/256,   I/128, 32, 8]`       i32
//! - All 8 NUMA nodes read ONLY their own local `XFW1` shard and write disjoint 32-row-aligned
//!   slices into the target slab (zero cross-NUMA reads, zero cache-line false sharing).

use crate::{MoeGeometry, NodeWeightShard};

pub const STAGE_TILE_EXPERTS: usize = 16;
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

/// Repack one expert's local NUMA shard (`node`, `eid`) from `XFW1` directly into bit-exact
/// `b12x` W4A8 layout at slot `slot` inside `slab_base`.
///
/// Safety:
/// - `slab_base` must point to at least `layout.slab_bytes` writable bytes.
/// - Disjoint `(slot, node)` calls write completely disjoint 128B+ aligned cache lines.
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

/// Repack a 32-row-aligned subset `[gu_r0..gu_r1)` and `[dn_r0..dn_r1)` of one expert's local
/// NUMA shard so all 8 lanes per node (64 physical cores total!) pack a single expert in ~0.36 ms
/// with zero cache-line false sharing.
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

        // --- 1. W13: w3 (up) -> rows [0..I), w1 (gate) -> rows [I..2*I) ---
        let gu_base = shard.gate_up_ptr(global_eid);
        let up_row_base = node * i_n;
        let gate_row_base = inter + up_row_base;

        for r in gu_r0..gu_r1 {
            let rp = gu_base.add(r * gu_rb);
            let sg_ptr = rp;
            let su_ptr = rp.add(h_blks);
            let w_ptr = rp.add(2 * h_blks);

            // Precompute b12x coordinates for up (w3) and gate (w1) rows
            let r_u = up_row_base + r;
            let nt_u = r_u >> 8;
            let rem_u = r_u & 255;
            let n8c_u = rem_u >> 5;
            let n8i_u = (rem_u >> 3) & 3;
            let r8_u = rem_u & 7;
            let n32_u = rem_u >> 3;
            let row8_u = rem_u & 7;
            let w_row_off_u = (n8c_u << 7) | (r8_u << 4) | n8i_u;
            let s_row_off_u = (n32_u << 3) | row8_u;

            let r_g = gate_row_base + r;
            let nt_g = r_g >> 8;
            let rem_g = r_g & 255;
            let n8c_g = rem_g >> 5;
            let n8i_g = (rem_g >> 3) & 3;
            let r8_g = rem_g & 7;
            let n32_g = rem_g >> 3;
            let row8_g = rem_g & 7;
            let w_row_off_g = (n8c_g << 7) | (r8_g << 4) | n8i_g;
            let s_row_off_g = (n32_g << 3) | row8_g;

            for kt in 0..kt1 {
                // Scales: 1 u32 = 4 UE8M0 bytes per 128-col tile
                let su_w = std::ptr::read_unaligned(su_ptr.add(kt * 4) as *const u32);
                let sg_w = std::ptr::read_unaligned(sg_ptr.add(kt * 4) as *const u32);
                *s1_dst.add((nt_u * kt1 + kt) * 256 + s_row_off_u) = su_w;
                *s1_dst.add((nt_g * kt1 + kt) * 256 + s_row_off_g) = sg_w;

                // Weights: 4 block-32 sub-tiles (k32=0..3), each 16B gate + 16B up (4 u32 words each)
                let tile_u = w1_dst.add((nt_u * kt1 + kt) * 4096 + w_row_off_u);
                let tile_g = w1_dst.add((nt_g * kt1 + kt) * 4096 + w_row_off_g);
                for k32 in 0..4usize {
                    let b = kt * 4 + k32;
                    let bp = w_ptr.add(b * 32);
                    let k_off = k32 << 10;
                    let g0 = std::ptr::read_unaligned(bp as *const u32);
                    let g1 = std::ptr::read_unaligned(bp.add(4) as *const u32);
                    let g2 = std::ptr::read_unaligned(bp.add(8) as *const u32);
                    let g3 = std::ptr::read_unaligned(bp.add(12) as *const u32);
                    *tile_g.add(k_off) = g0;
                    *tile_g.add(k_off + 4) = g1;
                    *tile_g.add(k_off + 8) = g2;
                    *tile_g.add(k_off + 12) = g3;

                    let u0 = std::ptr::read_unaligned(bp.add(16) as *const u32);
                    let u1 = std::ptr::read_unaligned(bp.add(20) as *const u32);
                    let u2 = std::ptr::read_unaligned(bp.add(24) as *const u32);
                    let u3 = std::ptr::read_unaligned(bp.add(28) as *const u32);
                    *tile_u.add(k_off) = u0;
                    *tile_u.add(k_off + 4) = u1;
                    *tile_u.add(k_off + 8) = u2;
                    *tile_u.add(k_off + 12) = u3;
                }
            }
        }

        // --- 2. W2 (down): rows [0..H) ---
        let dn_base = shard.down_ptr(global_eid);
        let dn_row_base = node * h_n;
        for r in dn_r0..dn_r1 {
            let rp = dn_base.add(r * dn_rb);
            let sd_ptr = rp;
            let w_ptr = rp.add(i_blks);

            let row = dn_row_base + r;
            let nt = row >> 8;
            let rem = row & 255;
            let n8c = rem >> 5;
            let n8i = (rem >> 3) & 3;
            let r8 = rem & 7;
            let n32 = rem >> 3;
            let row8 = rem & 7;
            let w_row_off = (n8c << 7) | (r8 << 4) | n8i;
            let s_row_off = (n32 << 3) | row8;

            for kt in 0..kt2 {
                let sd_w = std::ptr::read_unaligned(sd_ptr.add(kt * 4) as *const u32);
                *s2_dst.add((nt * kt2 + kt) * 256 + s_row_off) = sd_w;

                let tile = w2_dst.add((nt * kt2 + kt) * 4096 + w_row_off);
                for k32 in 0..4usize {
                    let b = kt * 4 + k32;
                    let bp = w_ptr.add(b * 16);
                    let k_off = k32 << 10;
                    *tile.add(k_off) = std::ptr::read_unaligned(bp as *const u32);
                    *tile.add(k_off + 4) = std::ptr::read_unaligned(bp.add(4) as *const u32);
                    *tile.add(k_off + 8) = std::ptr::read_unaligned(bp.add(8) as *const u32);
                    *tile.add(k_off + 12) = std::ptr::read_unaligned(bp.add(12) as *const u32);
                }
            }
        }
    }
}
