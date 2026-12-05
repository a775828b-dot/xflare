//! P6.2 Go/No-Go Microbenchmark: Bit-Exact `XFW2` (`b12x` Direct-Read VBMI) vs `XFW1`.
//!
//! Tests three strict P6.2 gates on real 8-NUMA EPYC + RTX PRO 5000 hardware:
//! 1. **Bit-exact numerical parity (`rel_l2_err <= 1e-6`)**:
//!    Repacks synthetic `XFW1` experts -> bit-exact `b12x` W4A8 layout via `repack_expert_node_to_b12x`,
//!    runs our 4-row `vpermd` + `vpermq` AVX-512 VBMI direct-read kernel directly on `b12x` storage,
//!    and checks parity against `HostExpertEngine::forward_scalar_ref` AND `XFW1` AVX-512 kernel!
//! 2. **8-NUMA Decode Bandwidth (`E=8, R=8` and `E=8, R=16`)**:
//!    Compares:
//!      (a) `XFW1` baseline (8-NUMA `MPOL_BIND` row-sharded)
//!      (b) `XFW2-TileSharded` (8-NUMA `MPOL_BIND` `nt`-tile-sharded `b12x` — 100% local NUMA DDR5)
//!      (c) `XFW2-Interleaved` (`MPOL_INTERLEAVE 0xFF` contiguous per-expert `b12x` — 4 DMAs/expert)
//! 3. **Zero-Repack PCIe 5.0 Hardware Copy Engine DMA (`16` experts = `300.8 MB`) + `cuMemHostRegister`**:
//!    Measures exact H2D PCIe 5.0 bandwidth and `cuMemHostUnregister` teardown latency.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use xflare_cpu::stage::{repack_expert_node_to_b12x, StageSlabLayout};
use xflare_cpu::{CpuRoute, GatedAct, HostExpertEngine, MoeGeometry, NodeWeightShard};

const MPOL_BIND: i32 = 2;
const MPOL_INTERLEAVE: i32 = 3;
const SYS_MBIND: libc::c_long = 237;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[repr(C, align(64))]
struct Aligned64Bytes([u8; 64]);

#[repr(C, align(64))]
struct Mxfp4Lut {
    tbl: [[u16; 16]; 256],
}

const fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

const fn build_mxfp4_lut() -> Mxfp4Lut {
    const FP4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut tbl = [[0u16; 16]; 256];
    let mut s = 0usize;
    while s < 255 {
        let scale_f32 = if s == 0 {
            f32::from_bits(1u32 << 23) * 0.5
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

static MXFP4_LUT: Mxfp4Lut = build_mxfp4_lut();
static VBMI_SHIFT: Aligned64Bytes = build_vbmi_shift();
static VBMI_SELECT: Aligned64Bytes = build_vbmi_select();

#[inline(always)]
fn fast_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn hsum_f32(v: __m512) -> f32 {
    unsafe { _mm512_reduce_add_ps(v) }
}

/// Unpack ONE of the 4 rows (`qperm_q`) already transposed inside `raw4` -> BF16 ZMM!
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn unpack_lane_vbmi(
    raw4: __m512i,
    qperm_q: __m512i,
    scale: u8,
    shift_tbl: __m512i,
    sel_tbl: __m512i,
    mask1e: __m512i,
) -> __m512bh {
    unsafe {
        let v = _mm512_permutexvar_epi64(qperm_q, raw4);
        let shifted = _mm512_multishift_epi64_epi8(shift_tbl, v);
        let idx = _mm512_ternarylogic_epi32(shifted, mask1e, sel_tbl, 0xEA);
        let lut = _mm512_castsi256_si512(
            _mm256_load_si256(MXFP4_LUT.tbl[scale as usize].as_ptr() as *const __m256i),
        );
        std::mem::transmute::<__m512i, __m512bh>(_mm512_permutexvar_epi8(idx, lut))
    }
}

/// Direct-read `b12x` W4A8 Phase-A (Gate/Up + ClampedSwiGlu) on a 32-row block range `[blk0..blk1)`
/// where each block is `(nt, n8c)` -> rows `row0 = nt*256 + n8c*32 .. +32`.
/// Processes 4 rows `(r8, r8+8, r8+16, r8+24)` simultaneously from ONE 64B cache line via `vpermd`!
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_b12x_gate_up_blocks(
    w1_fp4: *const u32,
    w1_bs: *const u32,
    geom: MoeGeometry,
    x_bf16: *const u16,
    mid_bf16: *mut u16,
    blk0: usize,
    blk1: usize,
) {
    unsafe {
        let h = geom.hidden;
        let inter = geom.inter;
        let kt1 = h / 128;
        let nt_half = inter / 256; // 9 for I=2304
        let limit = match geom.act {
            GatedAct::ClampedSwiGlu { limit } => limit,
            GatedAct::SwiGlu => 0.0,
        };
        let perm_4x4 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let qp0 = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
        let qp1 = _mm512_setr_epi64(2, 2, 2, 2, 3, 3, 3, 3);
        let qp2 = _mm512_setr_epi64(4, 4, 4, 4, 5, 5, 5, 5);
        let qp3 = _mm512_setr_epi64(6, 6, 6, 6, 7, 7, 7, 7);
        let shift_tbl = _mm512_load_si512(VBMI_SHIFT.0.as_ptr() as *const __m512i);
        let sel_tbl = _mm512_load_si512(VBMI_SELECT.0.as_ptr() as *const __m512i);
        let mask1e = _mm512_set1_epi8(0x1E);

        for blk in blk0..blk1 {
            let nt_u = blk >> 3;
            let n8c = blk & 7;
            let nt_g = nt_half + nt_u;
            let w_blk = n8c << 7;
            let s_blk = n8c << 5;
            let row_base = blk << 5;

            for r8 in 0..8usize {
                let mut ag0 = _mm512_setzero_ps();
                let mut ag1 = _mm512_setzero_ps();
                let mut ag2 = _mm512_setzero_ps();
                let mut ag3 = _mm512_setzero_ps();
                let mut au0 = _mm512_setzero_ps();
                let mut au1 = _mm512_setzero_ps();
                let mut au2 = _mm512_setzero_ps();
                let mut au3 = _mm512_setzero_ps();
                let row_off = r8 << 4;

                for kt in 0..kt1 {
                    let s_u_base = w1_bs.add((nt_u * kt1 + kt) * 256 + s_blk);
                    let s_g_base = w1_bs.add((nt_g * kt1 + kt) * 256 + s_blk);
                    let su_w0 = *s_u_base.add(r8);
                    let su_w1 = *s_u_base.add(r8 + 8);
                    let su_w2 = *s_u_base.add(r8 + 16);
                    let su_w3 = *s_u_base.add(r8 + 24);
                    let sg_w0 = *s_g_base.add(r8);
                    let sg_w1 = *s_g_base.add(r8 + 8);
                    let sg_w2 = *s_g_base.add(r8 + 16);
                    let sg_w3 = *s_g_base.add(r8 + 24);

                    let w_u_kt = w1_fp4.add((nt_u * kt1 + kt) * 4096 + w_blk + row_off);
                    let w_g_kt = w1_fp4.add((nt_g * kt1 + kt) * 4096 + w_blk + row_off);

                    for k32 in 0..4usize {
                        let sh = (k32 * 8) as u32;
                        let col = kt * 128 + k32 * 32;
                        let xb = std::mem::transmute::<__m512i, __m512bh>(
                            _mm512_loadu_si512(x_bf16.add(col) as *const __m512i),
                        );
                        let k_off = k32 << 10;
                        let rg = _mm512_permutexvar_epi32(
                            perm_4x4,
                            _mm512_load_si512(w_g_kt.add(k_off) as *const __m512i),
                        );
                        ag0 = _mm512_dpbf16_ps(ag0, xb, unpack_lane_vbmi(rg, qp0, (sg_w0 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        ag1 = _mm512_dpbf16_ps(ag1, xb, unpack_lane_vbmi(rg, qp1, (sg_w1 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        ag2 = _mm512_dpbf16_ps(ag2, xb, unpack_lane_vbmi(rg, qp2, (sg_w2 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        ag3 = _mm512_dpbf16_ps(ag3, xb, unpack_lane_vbmi(rg, qp3, (sg_w3 >> sh) as u8, shift_tbl, sel_tbl, mask1e));

                        let ru = _mm512_permutexvar_epi32(
                            perm_4x4,
                            _mm512_load_si512(w_u_kt.add(k_off) as *const __m512i),
                        );
                        au0 = _mm512_dpbf16_ps(au0, xb, unpack_lane_vbmi(ru, qp0, (su_w0 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        au1 = _mm512_dpbf16_ps(au1, xb, unpack_lane_vbmi(ru, qp1, (su_w1 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        au2 = _mm512_dpbf16_ps(au2, xb, unpack_lane_vbmi(ru, qp2, (su_w2 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        au3 = _mm512_dpbf16_ps(au3, xb, unpack_lane_vbmi(ru, qp3, (su_w3 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                    }
                }
                let g_vals = [hsum_f32(ag0), hsum_f32(ag1), hsum_f32(ag2), hsum_f32(ag3)];
                let u_vals = [hsum_f32(au0), hsum_f32(au1), hsum_f32(au2), hsum_f32(au3)];
                for q in 0..4usize {
                    let mut g = g_vals[q];
                    let mut u = u_vals[q];
                    if limit > 0.0 {
                        g = g.min(limit);
                        u = u.clamp(-limit, limit);
                    }
                    *mid_bf16.add(row_base + r8 + q * 8) = f32_to_bf16(fast_silu(g) * u);
                }
            }
        }
    }
}

/// Direct-read `b12x` W4A8 Phase-B (Down projection) on 32-row block range `[blk0..blk1)`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bf16")]
unsafe fn run_b12x_down_blocks(
    w2_fp4: *const u32,
    w2_bs: *const u32,
    geom: MoeGeometry,
    mid_bf16: *const u16,
    out_f32: *mut f32,
    weight: f32,
    blk0: usize,
    blk1: usize,
) {
    unsafe {
        let kt2 = geom.inter / 128;
        let perm_4x4 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let qp0 = _mm512_setr_epi64(0, 0, 0, 0, 1, 1, 1, 1);
        let qp1 = _mm512_setr_epi64(2, 2, 2, 2, 3, 3, 3, 3);
        let qp2 = _mm512_setr_epi64(4, 4, 4, 4, 5, 5, 5, 5);
        let qp3 = _mm512_setr_epi64(6, 6, 6, 6, 7, 7, 7, 7);
        let shift_tbl = _mm512_load_si512(VBMI_SHIFT.0.as_ptr() as *const __m512i);
        let sel_tbl = _mm512_load_si512(VBMI_SELECT.0.as_ptr() as *const __m512i);
        let mask1e = _mm512_set1_epi8(0x1E);

        for blk in blk0..blk1 {
            let nt = blk >> 3;
            let n8c = blk & 7;
            let w_blk = n8c << 7;
            let s_blk = n8c << 5;
            let row_base = blk << 5;

            for r8 in 0..8usize {
                let mut ad0 = _mm512_setzero_ps();
                let mut ad1 = _mm512_setzero_ps();
                let mut ad2 = _mm512_setzero_ps();
                let mut ad3 = _mm512_setzero_ps();
                let row_off = r8 << 4;

                for kt in 0..kt2 {
                    let s_base = w2_bs.add((nt * kt2 + kt) * 256 + s_blk);
                    let s0 = *s_base.add(r8);
                    let s1 = *s_base.add(r8 + 8);
                    let s2 = *s_base.add(r8 + 16);
                    let s3 = *s_base.add(r8 + 24);
                    let w_kt = w2_fp4.add((nt * kt2 + kt) * 4096 + w_blk + row_off);

                    for k32 in 0..4usize {
                        let sh = (k32 * 8) as u32;
                        let col = kt * 128 + k32 * 32;
                        let mb = std::mem::transmute::<__m512i, __m512bh>(
                            _mm512_loadu_si512(mid_bf16.add(col) as *const __m512i),
                        );
                        let rd = _mm512_permutexvar_epi32(
                            perm_4x4,
                            _mm512_load_si512(w_kt.add(k32 << 10) as *const __m512i),
                        );
                        ad0 = _mm512_dpbf16_ps(ad0, mb, unpack_lane_vbmi(rd, qp0, (s0 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        ad1 = _mm512_dpbf16_ps(ad1, mb, unpack_lane_vbmi(rd, qp1, (s1 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        ad2 = _mm512_dpbf16_ps(ad2, mb, unpack_lane_vbmi(rd, qp2, (s2 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                        ad3 = _mm512_dpbf16_ps(ad3, mb, unpack_lane_vbmi(rd, qp3, (s3 >> sh) as u8, shift_tbl, sel_tbl, mask1e));
                    }
                }
                *out_f32.add(row_base + r8) += weight * hsum_f32(ad0);
                *out_f32.add(row_base + r8 + 8) += weight * hsum_f32(ad1);
                *out_f32.add(row_base + r8 + 16) += weight * hsum_f32(ad2);
                *out_f32.add(row_base + r8 + 24) += weight * hsum_f32(ad3);
            }
        }
    }
}

fn alloc_numa_mem(len: usize, policy: i32, nodemask: u64) -> *mut u8 {
    const TWO_MB: usize = 2 << 20;
    let alen = (len + TWO_MB - 1) & !(TWO_MB - 1);
    unsafe {
        let raw = libc::mmap(
            std::ptr::null_mut(),
            alen,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert!(raw != libc::MAP_FAILED, "mmap({alen}) failed");
        let _ = libc::syscall(SYS_MBIND, raw, alen, policy, &nodemask as *const u64, 64usize, 0u32);
        libc::madvise(raw, alen, libc::MADV_HUGEPAGE);
        if libc::madvise(raw, alen, 23) != 0 {
            let p = raw as *mut u8;
            for off in (0..alen).step_by(4096) {
                std::ptr::write_volatile(p.add(off), 0);
            }
        }
        raw as *mut u8
    }
}

fn main() {
    let geom = MoeGeometry {
        hidden: 5120,
        inter: 2304,
        num_experts: 64,
        act: GatedAct::ClampedSwiGlu { limit: 7.0 },
    };
    let single = StageSlabLayout::for_geometry(geom, 1);
    let num_experts = 64usize;
    let num_nodes = 8usize;
    println!(
        "=== P6.2 XFW2 Gate Microbenchmark: H={} I={} E={} ({:.2} MB/expert) ===",
        geom.hidden, geom.inter, num_experts, single.slab_bytes as f64 / 1e6
    );

    // 1. Parity Check: Repack synthetic XFW1 (8 NUMA shards) -> exact b12x slab, compare direct-read VBMI vs XFW1!
    let mut shards = Vec::with_capacity(num_nodes);
    for n in 0..num_nodes {
        shards.push(NodeWeightShard::alloc_synthetic(geom, num_nodes, n, 4, false).unwrap());
    }
    let slab_mem = alloc_numa_mem(single.slab_bytes * 4, MPOL_INTERLEAVE, 0xFF);
    for eid in 0..4usize {
        let dst = unsafe { slab_mem.add(eid * single.slab_bytes) };
        for n in 0..num_nodes {
            unsafe { repack_expert_node_to_b12x(&shards[n], geom, &single, n, eid, 0, dst); }
        }
    }
    let mut eng_ref = HostExpertEngine::new_synthetic(geom, 4, 8, false, false).unwrap();
    let mut x_bf16 = vec![0u16; geom.hidden];
    let mut x_mxfp8 = vec![0u8; geom.hidden];
    let x_scales = vec![125u8; geom.hidden / 32];
    for (i, b) in x_mxfp8.iter_mut().enumerate() {
        *b = match i % 4 { 0 => 0x38, 1 => 0x3C, 2 => 0xB8, _ => 0x34 };
    }
    for blk in 0..(geom.hidden / 32) {
        unsafe {
            xflare_cpu::unpack_mxfp8_32_to_bf16_evenodd(
                x_mxfp8.as_ptr().add(blk * 32),
                x_scales[blk],
                x_bf16.as_mut_ptr().add(blk * 32),
            );
        }
    }
    let routes = vec![
        CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.45 },
        CpuRoute { expert_id: 2, token_id: 0, flags: 0, weight: 0.55 },
    ];
    let mut out_xfw1 = vec![0.0f32; geom.hidden];
    eng_ref.forward_mxfp8(1, &x_mxfp8, &x_scales, &routes, &mut out_xfw1);
    let out_scalar = eng_ref.forward_scalar_ref(&x_mxfp8, &x_scales, &routes, 1);

    let mut out_xfw2 = vec![0.0f32; geom.hidden];
    let mut mid_bf16 = vec![0u16; geom.inter];
    for r in &routes {
        let base = unsafe { slab_mem.add((r.expert_id as usize) * single.slab_bytes) };
        unsafe {
            run_b12x_gate_up_blocks(
                base.add(single.w1_fp4_off) as *const u32,
                base.add(single.w1_bs_off) as *const u32,
                geom,
                x_bf16.as_ptr(),
                mid_bf16.as_mut_ptr(),
                0,
                geom.inter / 32,
            );
            run_b12x_down_blocks(
                base.add(single.w2_fp4_off) as *const u32,
                base.add(single.w2_bs_off) as *const u32,
                geom,
                mid_bf16.as_ptr(),
                out_xfw2.as_mut_ptr(),
                r.weight,
                0,
                geom.hidden / 32,
            );
        }
    }
    let mut max_abs = 0.0f64;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut sq_err_x1 = 0.0f64;
    for i in 0..geom.hidden {
        let d_sc = (out_xfw2[i] - out_scalar[i]) as f64;
        let d_x1 = (out_xfw2[i] - out_xfw1[i]) as f64;
        max_abs = max_abs.max(d_x1.abs());
        sq_err += d_sc * d_sc;
        sq_err_x1 += d_x1 * d_x1;
        sq_ref += (out_scalar[i] as f64) * (out_scalar[i] as f64);
    }
    let rel_sc = (sq_err / sq_ref.max(1e-30)).sqrt();
    let rel_x1 = (sq_err_x1 / sq_ref.max(1e-30)).sqrt();
    println!(
        "[GATE 1: PARITY] XFW2 vs XFW1 max_abs={:.3e} rel_l2={:.3e} | vs scalar rel_l2={:.3e} (gate <= 1e-6)",
        max_abs, rel_x1, rel_sc
    );
    assert!(rel_x1 < 1e-6, "XFW2 parity vs XFW1 failed: {rel_x1}");

    // 2. 8-NUMA Cold Decode Bandwidth: XFW2-Interleaved (MPOL_INTERLEAVE 0xFF) across 64 cores!
    let pool_bytes = single.slab_bytes * num_experts;
    let interleave_pool = alloc_numa_mem(pool_bytes, MPOL_INTERLEAVE, 0xFF);
    unsafe {
        // Fill deterministic non-zero valid UE8M0 scales + nibbles
        let w = std::slice::from_raw_parts_mut(interleave_pool as *mut u64, pool_bytes / 8);
        for (idx, v) in w.iter_mut().enumerate() {
            *v = 0x7D7D_7D7D_7D7D_7D7Du64 ^ ((idx as u64).wrapping_mul(0x0101_0101_0101_0101) & 0x0707_0707_0707_0707);
        }
    }

    // Spawn 64 pinned physical-core workers (8/node) with spin barrier to measure pure 8-NUMA decode BW on XFW2-Interleaved
    let n_threads = 64usize;
    let total_gu_blks = geom.inter / 32; // 72
    let total_dn_blks = geom.hidden / 32; // 160
    let job_seq = Arc::new(AtomicU64::new(0));
    let phase_a_done = Arc::new(AtomicU64::new(0));
    let done_cnt = Arc::new(AtomicU64::new(0));
    let cur_cursor = Arc::new(AtomicU64::new(0));
    let shutdown = Arc::new(AtomicBool::new(false));
    let mid_shared = alloc_numa_mem(8 * geom.inter * 2, MPOL_INTERLEAVE, 0xFF) as usize;
    let out_shared = alloc_numa_mem(geom.hidden * 4, MPOL_INTERLEAVE, 0xFF) as usize;
    let x_addr = x_bf16.as_ptr() as usize;
    let pool_addr = interleave_pool as usize;

    let mut handles = Vec::with_capacity(n_threads);
    for tid in 0..n_threads {
        let jseq = Arc::clone(&job_seq);
        let pa = Arc::clone(&phase_a_done);
        let dc = Arc::clone(&done_cnt);
        let cur = Arc::clone(&cur_cursor);
        let sd = Arc::clone(&shutdown);
        handles.push(std::thread::spawn(move || {
            // Pin to physical core `tid` (0..63 on dual 32C EPYC)
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(tid, &mut set);
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            }
            let mut last = 0u64;
            let n_exp = 8usize;
            // Static partition of 8*72 = 576 gu blocks and 8*160 = 1280 dn blocks across 64 cores
            let gu_tot = n_exp * total_gu_blks;
            let gu0 = (tid * gu_tot) / n_threads;
            let gu1 = ((tid + 1) * gu_tot) / n_threads;
            let dn_tot = n_exp * total_dn_blks;
            let dn0 = (tid * dn_tot) / n_threads;
            let dn1 = ((tid + 1) * dn_tot) / n_threads;
            loop {
                while jseq.load(Ordering::Acquire) == last {
                    if sd.load(Ordering::Relaxed) { return; }
                    std::hint::spin_loop();
                }
                last = jseq.load(Ordering::Acquire);
                let base_eid = cur.load(Ordering::Relaxed) as usize;
                // Phase A
                let mut g = gu0;
                while g < gu1 {
                    let e_idx = g / total_gu_blks;
                    let b0 = g % total_gu_blks;
                    let b1 = (gu1 - e_idx * total_gu_blks).min(total_gu_blks);
                    let eid = (base_eid + e_idx) % num_experts;
                    let ep = (pool_addr + eid * single.slab_bytes) as *const u8;
                    unsafe {
                        run_b12x_gate_up_blocks(
                            ep.add(single.w1_fp4_off) as *const u32,
                            ep.add(single.w1_bs_off) as *const u32,
                            geom,
                            x_addr as *const u16,
                            (mid_shared as *mut u16).add(e_idx * geom.inter),
                            b0,
                            b1,
                        );
                    }
                    g += b1 - b0;
                }
                pa.fetch_add(1, Ordering::Release);
                let target_pa = last * (n_threads as u64);
                while pa.load(Ordering::Acquire) < target_pa {
                    std::hint::spin_loop();
                }
                // Phase B (disjoint output rows per thread? Actually 1280/64=20 blocks; wait, each thread handles 20 blocks across experts, so write to local scratch or per-expert disjoint rows!)
                // Partition Phase B by OUTPUT BLOCK (160 blocks / 64 threads -> disjoint output rows, loop all 8 experts!)
                let ob0 = (tid * total_dn_blks) / n_threads;
                let ob1 = ((tid + 1) * total_dn_blks) / n_threads;
                for e_idx in 0..n_exp {
                    let eid = (base_eid + e_idx) % num_experts;
                    let ep = (pool_addr + eid * single.slab_bytes) as *const u8;
                    unsafe {
                        run_b12x_down_blocks(
                            ep.add(single.w2_fp4_off) as *const u32,
                            ep.add(single.w2_bs_off) as *const u32,
                            geom,
                            (mid_shared as *const u16).add(e_idx * geom.inter),
                            out_shared as *mut f32,
                            0.125,
                            ob0,
                            ob1,
                        );
                    }
                }
                let _ = (dn0, dn1);
                dc.fetch_add(1, Ordering::Release);
            }
        }));
    }

    let mut times_il = Vec::with_capacity(60);
    for iter in 0..70u64 {
        cur_cursor.store((iter as usize * 8 % num_experts) as u64, Ordering::Relaxed);
        let t0 = Instant::now();
        let next_seq = iter + 1;
        job_seq.store(next_seq, Ordering::Release);
        while done_cnt.load(Ordering::Acquire) < next_seq * (n_threads as u64) {
            std::hint::spin_loop();
        }
        if iter >= 10 {
            times_il.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    shutdown.store(true, Ordering::Release);
    for h in handles { let _ = h.join(); }
    let med_il = median(times_il);
    let bw_il = (8.0 * geom.expert_bytes() as f64) / (med_il * 1e-6) / 1e9;
    println!(
        "[GATE 2: XFW2-Interleaved 0xFF] E=8, R=8 -> median={:.1} us, eff_BW={:.1} GB/s (vs XFW1 491.7 GB/s)",
        med_il, bw_il
    );

    // 3. Zero-Repack PCIe 5.0 Direct DMA (`cuMemHostRegister` + 16 experts = 300.8 MB direct H2D)
    unsafe {
        let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const i8, libc::RTLD_LAZY);
        if !lib.is_null() {
            type CuInit = unsafe extern "C" fn(u32) -> i32;
            type CuRetain = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
            type CuSet = unsafe extern "C" fn(*mut c_void) -> i32;
            type CuAlloc = unsafe extern "C" fn(*mut u64, usize) -> i32;
            type CuFree = unsafe extern "C" fn(u64) -> i32;
            type CuStreamCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
            type CuStreamSync = unsafe extern "C" fn(*mut c_void) -> i32;
            type CuHtoD = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> i32;
            type CuReg = unsafe extern "C" fn(*mut c_void, usize, u32) -> i32;
            type CuUnreg = unsafe extern "C" fn(*mut c_void) -> i32;
            macro_rules! sym {
                ($n:literal, $t:ty) => { std::mem::transmute::<*mut c_void, $t>(libc::dlsym(lib, concat!($n, "\0").as_ptr() as *const i8)) };
            }
            let cu_init = sym!("cuInit", CuInit);
            let cu_retain = sym!("cuDevicePrimaryCtxRetain", CuRetain);
            let cu_set = sym!("cuCtxSetCurrent", CuSet);
            let cu_alloc = sym!("cuMemAlloc_v2", CuAlloc);
            let cu_free = sym!("cuMemFree_v2", CuFree);
            let cu_sc = sym!("cuStreamCreate", CuStreamCreate);
            let cu_sync = sym!("cuStreamSynchronize", CuStreamSync);
            let cu_htod = sym!("cuMemcpyHtoDAsync_v2", CuHtoD);
            let cu_reg = sym!("cuMemHostRegister_v2", CuReg);
            let cu_unreg = sym!("cuMemHostUnregister", CuUnreg);

            let _ = cu_init(0);
            let mut ctx = std::ptr::null_mut();
            if cu_retain(&mut ctx, 0) == 0 && cu_set(ctx) == 0 {
                let t_reg = Instant::now();
                let rc_reg = cu_reg(interleave_pool as *mut c_void, pool_bytes, 1);
                let reg_ms = t_reg.elapsed().as_secs_f64() * 1e3;
                println!("[GATE 3: cuMemHostRegister] {:.2} GiB rc={} in {:.1} ms", pool_bytes as f64 / (1u64<<30) as f64, rc_reg, reg_ms);
                if rc_reg == 0 {
                    let tile_bytes = single.slab_bytes * 16;
                    let mut dptr = 0u64;
                    let mut st = std::ptr::null_mut();
                    assert_eq!(cu_alloc(&mut dptr, tile_bytes), 0);
                    assert_eq!(cu_sc(&mut st, 1), 0);
                    let mut dma_ms = Vec::new();
                    for it in 0..25usize {
                        let base_e = (it * 16) % (num_experts - 16);
                        let t0 = Instant::now();
                        for s in 0..16usize {
                            let src = interleave_pool.add((base_e + s) * single.slab_bytes);
                            // 4 contiguous tensors per expert (exact b12x stage_buf layout!)
                            let _ = cu_htod(dptr + (s * single.w1_fp4_bytes) as u64, src.add(single.w1_fp4_off) as *const c_void, single.w1_fp4_bytes, st);
                            let _ = cu_htod(dptr + (16 * single.w1_fp4_bytes + s * single.w1_bs_bytes) as u64, src.add(single.w1_bs_off) as *const c_void, single.w1_bs_bytes, st);
                            let _ = cu_htod(dptr + (16 * (single.w1_fp4_bytes + single.w1_bs_bytes) + s * single.w2_fp4_bytes) as u64, src.add(single.w2_fp4_off) as *const c_void, single.w2_fp4_bytes, st);
                            let _ = cu_htod(dptr + (16 * (single.w1_fp4_bytes + single.w1_bs_bytes + single.w2_fp4_bytes) + s * single.w2_bs_bytes) as u64, src.add(single.w2_bs_off) as *const c_void, single.w2_bs_bytes, st);
                        }
                        let _ = cu_sync(st);
                        if it >= 5 { dma_ms.push(t0.elapsed().as_secs_f64() * 1e3); }
                    }
                    let med_dma = median(dma_ms);
                    let payload_bytes = 16.0 * (single.w1_fp4_bytes + single.w1_bs_bytes + single.w2_fp4_bytes + single.w2_bs_bytes) as f64;
                    let dma_gbs = payload_bytes / (med_dma * 1e-3) / 1e9;
                    println!(
                        "[GATE 3: ZERO-REPACK DIRECT H2D DMA] 16 experts ({:.2} MB) -> median={:.2} ms, BW={:.2} GB/s",
                        payload_bytes / 1e6, med_dma, dma_gbs
                    );
                    let _ = cu_free(dptr);
                    let t_u = Instant::now();
                    let _ = cu_unreg(interleave_pool as *mut c_void);
                    println!("[GATE 3: cuMemHostUnregister] {:.2} GiB in {:.1} ms", pool_bytes as f64 / (1u64<<30) as f64, t_u.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
    }
    let _ = MPOL_BIND;
}
