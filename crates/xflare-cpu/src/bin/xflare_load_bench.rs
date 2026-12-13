//! T1.1 Cold O_DIRECT Parallel XFW1 Load Benchmark & Numerical Self-Check.
//!
//! Loads all 8 NUMA shards (`node0..7.xfw`) in parallel from 4x PCIe 5.0 NVMe into
//! `MPOL_BIND` + `MADV_HUGEPAGE` RAM, reports wall time, aggregate read GB/s,
//! `AnonHugePages` residency, and verifies AVX-512 vs scalar FP32 parity on real weights!

use std::path::PathBuf;
use std::time::Instant;
use xflare_cpu::{CpuRoute, HostExpertEngine};

fn read_smaps_anon_huge_kib() -> (u64, u64) {
    let Ok(txt) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
        return (0, 0);
    };
    let mut rss = 0u64;
    let mut huge = 0u64;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("Rss:") {
            rss = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("AnonHugePages:") {
            huge = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        }
    }
    (rss, huge)
}

fn read_proc_cached_kib() -> i64 {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("Cached:") {
            return rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        }
    }
    0
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let manifest_path = PathBuf::from(
        args.get(1)
            .expect("Usage: xflare_load_bench <manifest.json> [lanes] [--cold-tail <K>]"),
    );
    let lanes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut cold_tail_k: usize = 0;
    for i in 2..args.len() {
        if args[i] == "--cold-tail" {
            cold_tail_k = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0);
        }
    }

    if cold_tail_k > 0 {
        // Compute reference outputs first, then DROP `ref_eng` before spawning `cold_eng`
        // so two 64-core pinned spin-pools never contend on the same physical CPU cores!
        let (m_ref, mut ref_eng) = HostExpertEngine::from_xfw_pool(&manifest_path, lanes, true)?;
        let h = m_ref.hidden;
        let num_e = m_ref.num_experts;
        let mut x_bf16 = vec![0x3C00u16; 16 * h];
        for (idx, v) in x_bf16.iter_mut().enumerate() {
            *v = 0x3B00u16 ^ ((idx as u16) & 0x00FF);
        }
        let cold_start = num_e - cold_tail_k;
        let mut ref_gold: Vec<Vec<u16>> = Vec::with_capacity(8);
        for iter in 0..8usize {
            let target_cold = cold_start + (iter % cold_tail_k);
            let mut rts = Vec::with_capacity(16);
            for r in 0..15usize {
                let eid = (48 + ((iter * 11 + r * 5) % 64)) as u16;
                rts.push(CpuRoute {
                    expert_id: eid,
                    token_id: (r % 8) as u8,
                    flags: 0,
                    weight: 0.125,
                });
            }
            rts.push(CpuRoute {
                expert_id: target_cold as u16,
                token_id: (iter % 8) as u8,
                flags: 0,
                weight: 0.125,
            });
            let mut out_ref = vec![0.0f32; 8 * h];
            let mut bf16_ref = vec![0u16; 8 * h];
            ref_eng.forward_bf16_direct(
                8,
                [0xFF, 0, 0, 0],
                &x_bf16[..8 * h],
                &rts,
                &mut out_ref,
                bf16_ref.as_mut_ptr(),
            );
            ref_gold.push(bf16_ref);
        }
        drop(ref_eng);

        let cached_before = read_proc_cached_kib();
        let tier_cfg = xflare_cpu::xfw::PoolTierConfig {
            vram_exclusive: true,
            hot_slots: 48,
            seed_profile_path: None,
            explicit_hot_eids: None,
            cold_tail_experts: cold_tail_k,
            spare_swap_slots_per_layer: 2,
            spare_cold_slots_per_layer: 8,
            node0_reserve_bytes: 0,
        };
        let t_load = Instant::now();
        let (manifest, mut cold_eng) =
            HostExpertEngine::from_xfw_pool_tiered(&manifest_path, lanes, true, &tier_cfg)?;
        let load_s = t_load.elapsed().as_secs_f64();
        let expert_bytes: usize = manifest.expert_stride * manifest.num_nodes;
        println!(
            "[STAGE 1.5 TIERED LOAD] model={} ({}L x {}E) hot=48 cold_tail={} loaded in {:.3}s",
            manifest.model_name, manifest.num_layers, num_e, cold_tail_k, load_s
        );

        let mut out_cold = vec![0.0f32; 8 * h];
        let mut bf16_cold = vec![0u16; 8 * h];

        // 1. Measure baseline 1-pass RAM-only latency for T=8, K=12 warm experts
        let mut ram_samples = Vec::new();
        for iter in 0..80usize {
            let mut rts = Vec::with_capacity(16);
            for r in 0..16usize {
                let eid = (48 + ((iter * 13 + r * 7) % (num_e - 48 - cold_tail_k))) as u16;
                rts.push(CpuRoute {
                    expert_id: eid,
                    token_id: (r % 8) as u8,
                    flags: 0,
                    weight: 0.125,
                });
            }
            let t1 = Instant::now();
            cold_eng.forward_bf16_tiered_direct(
                8,
                [0xFF, 0, 0, 0],
                &x_bf16[..8 * h],
                &rts,
                &[0u64; 8],
                &mut out_cold,
                bf16_cold.as_mut_ptr(),
            );
            if iter >= 16 {
                ram_samples.push(t1.elapsed().as_secs_f64() * 1e6);
            }
        }
        ram_samples.sort_by(|a, b| a.total_cmp(b));
        let ram_p50 = ram_samples[ram_samples.len() / 2];

        // 2. Measure 2-pass overlapped cold-miss latency (T=8, 11 warm RAM experts + 1 cold NVMe expert!)
        // Cycle across `cold_tail_k` cold experts + evicted warm experts to force continuous real 4x9100 PRO O_DIRECT reads!
        let mut ov_samples = Vec::new();
        let mut max_rel_l2 = 0.0f64;
        let cold_start = num_e - cold_tail_k;
        for iter in 0..(cold_tail_k * 2).max(64) {
            let target_cold = cold_start + (iter % cold_tail_k);
            // Ensure `target_cold` is not resident if we looped around by cycling all `cold_tail_k` (> spare_cold=8)
            let mut rts = Vec::with_capacity(16);
            for r in 0..15usize {
                let eid = (48 + ((iter * 11 + r * 5) % 64)) as u16;
                rts.push(CpuRoute {
                    expert_id: eid,
                    token_id: (r % 8) as u8,
                    flags: 0,
                    weight: 0.125,
                });
            }
            rts.push(CpuRoute {
                expert_id: target_cold as u16,
                token_id: (iter % 8) as u8,
                flags: 0,
                weight: 0.125,
            });
            let was_resident = cold_eng.is_expert_ram_resident(0, target_cold);
            let t1 = Instant::now();
            cold_eng.forward_bf16_tiered_direct(
                8,
                [0xFF, 0, 0, 0],
                &x_bf16[..8 * h],
                &rts,
                &[0u64; 8],
                &mut out_cold,
                bf16_cold.as_mut_ptr(),
            );
            let us = t1.elapsed().as_secs_f64() * 1e6;
            if !was_resident {
                ov_samples.push(us);
            }
            if iter < 8 {
                let bf16_ref = &ref_gold[iter];
                let mut n2 = 0.0f64;
                let mut d2 = 0.0f64;
                for i in 0..(8 * h) {
                    let a = f32::from_bits((bf16_ref[i] as u32) << 16) as f64;
                    let b = f32::from_bits((bf16_cold[i] as u32) << 16) as f64;
                    n2 += (a - b) * (a - b);
                    d2 += a * a;
                }
                let rl2 = (n2 / d2.max(1e-30)).sqrt();
                if rl2 > max_rel_l2 {
                    max_rel_l2 = rl2;
                }
            }
        }
        ov_samples.sort_by(|a, b| a.total_cmp(b));
        let ov_p50 = ov_samples[ov_samples.len() / 2];
        let ov_p95 = ov_samples[ov_samples.len() * 95 / 100];
        let cached_after = read_proc_cached_kib();
        let ct = cold_eng.cold_tier.as_ref().unwrap();
        let avg_wait_us = (ct.total_io_wait_ns as f64) / (ct.total_fetches.max(1) as f64 * 1000.0);
        let eff_nvme_gbs = if ov_p50 > ram_p50 {
            (expert_bytes as f64) / ((ov_p50 - ram_p50).max(1.0) * 1e-6) / 1e9
        } else {
            999.9
        };
        println!(
            "[STAGE 1.5 4x9100PRO LIVE] O_DIRECT={} fetches={} evictions={} overlap_calls={} | RAM-only p50={:.1}us vs 2-pass(11RAM+1NVMe) p50={:.1}us p95={:.1}us (net_miss_delta=+{:.1}us, avg_cqe_wait={:.1}us, eff_overlapped_BW={:.1} GB/s) | BF16 max_rel_l2={:.3e} | page_cache_delta={} KiB",
            ct.direct_io_enabled,
            ct.total_fetches,
            ct.total_evictions,
            ct.decode_overlap_calls,
            ram_p50,
            ov_p50,
            ov_p95,
            ov_p50 - ram_p50,
            avg_wait_us,
            eff_nvme_gbs,
            max_rel_l2,
            cached_after - cached_before,
        );
        assert!(ct.direct_io_enabled, "Expected O_DIRECT=true on 4x9100 PRO!");
        assert!(max_rel_l2 < 2e-3, "BF16 parity mismatch: {max_rel_l2}");
        return Ok(());
    }

    let t0 = Instant::now();
    let (manifest, mut engine) = HostExpertEngine::from_xfw_pool(&manifest_path, lanes, true)?;
    let load_s = t0.elapsed().as_secs_f64();

    let total_bytes = (manifest.num_layers * manifest.num_experts * manifest.expert_stride * manifest.num_nodes) as f64;
    let gb_s = (total_bytes / 1e9) / load_s;
    let (rss_kib, huge_kib) = read_smaps_anon_huge_kib();
    let thp_pct = if rss_kib > 0 { 100.0 * (huge_kib as f64) / (rss_kib as f64) } else { 0.0 };

    println!(
        "[T1.1 LOAD] model={} ({}L x {}E) total={:.2} GiB loaded in {:.3}s ({:.2} GB/s)",
        manifest.model_name,
        manifest.num_layers,
        manifest.num_experts,
        total_bytes / (1u64 << 30) as f64,
        load_s,
        gb_s
    );
    println!(
        "[T1.1 MEM]  RSS={:.2} GiB, AnonHugePages={:.2} GiB ({:.2}% 2MiB THP)",
        rss_kib as f64 / (1024.0 * 1024.0),
        huge_kib as f64 / (1024.0 * 1024.0),
        thp_pct
    );

    // Numerical self-check on real packed weights (Layer 0, Experts 0..5)
    let h = manifest.hidden;
    let mut x_mxfp8 = vec![0u8; 2 * h];
    let x_scales = vec![127u8; 2 * (h / 32)];
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    for b in x_mxfp8.iter_mut() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        *b = (rng & 0x3F) as u8; // modest positive E4M3FN values
    }
    let routes = vec![
        CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.4 },
        CpuRoute { expert_id: 1, token_id: 0, flags: 0, weight: 0.6 },
        CpuRoute { expert_id: 0, token_id: 1, flags: 0, weight: 0.5 },
        CpuRoute { expert_id: 383, token_id: 1, flags: 0, weight: 0.5 },
    ];
    let mut out_fast = vec![0.0f32; 2 * h];
    engine.forward_mxfp8(2, &x_mxfp8, &x_scales, &routes, &mut out_fast);
    let out_ref = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes, 2);

    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (a, b) in out_fast.iter().zip(out_ref.iter()) {
        let d = (*a as f64) - (*b as f64);
        diff_sq += d * d;
        ref_sq += (*b as f64) * (*b as f64);
    }
    let rel_l2 = (diff_sq.sqrt()) / ref_sq.sqrt().max(1e-12);
    println!(
        "[T1.1 PARITY] Real packed weights AVX-512 vs scalar ref: rel_l2={:.3e}, ref_norm={:.4}",
        rel_l2,
        ref_sq.sqrt()
    );
    assert!(rel_l2 < 1e-4, "Parity check failed: rel_l2={rel_l2}");
    println!("[T1.1] PASS");

    // Real 268.95 GiB 40-layer cold DDR5 latency sweep (matching live decode_speed K=9/R=12 and K=16/R=22!)
    let mut x_bf16 = vec![0x3C00u16; 16 * h];
    for (idx, v) in x_bf16.iter_mut().enumerate() {
        *v = 0x3B00u16 ^ ((idx as u16) & 0x00FF);
    }
    let mut out_b = vec![0.0f32; 16 * h];
    let mut out_bf16 = vec![0u16; 16 * h];
    for &(n_tok, n_uniq, n_routes) in &[(4usize, 9usize, 12usize), (6, 12, 18), (8, 16, 22)] {
        let mut samples = Vec::with_capacity(200);
        for iter in 0..240usize {
            let layer = iter % manifest.num_layers;
            let base_e = layer * manifest.num_experts;
            let mut rts = Vec::with_capacity(n_routes);
            for r in 0..n_routes {
                let e_local = ((iter * 37 + r * 13) % n_uniq) * 4 + ((iter * 17) % 100);
                let eid = (base_e + (e_local % manifest.num_experts)) as u16;
                rts.push(CpuRoute {
                    expert_id: eid,
                    token_id: (r % n_tok) as u8,
                    flags: 0,
                    weight: 1.0 / 6.0,
                });
            }
            let t1 = Instant::now();
            engine.forward_bf16_direct(n_tok, [u64::MAX; 4], &x_bf16[..n_tok * h], &rts, &mut out_b[..n_tok * h], out_bf16.as_mut_ptr());
            let us = t1.elapsed().as_secs_f64() * 1e6;
            if iter >= 40 {
                samples.push(us);
            }
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        let p50 = samples[samples.len() / 2];
        let p95 = samples[samples.len() * 95 / 100];
        let bw_gbs = (n_uniq as f64 * 18.80064e6) / (p50 * 1e-6) / 1e9;
        println!(
            "[REAL 269GiB POOL lanes={lanes}] T={n_tok} K={n_uniq:2} R={n_routes:2} -> p50={p50:6.1}us mean={mean:6.1}us p95={p95:6.1}us ({:.1} us/exp, eff_BW={bw_gbs:5.1} GB/s)",
            p50 / n_uniq as f64
        );
    }
    Ok(())
}
