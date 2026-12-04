//! T0.3 & T0.4 Decomposed Microbenchmark for XFlare Pure-Rust 8-CCD AVX-512 CPU Engine.
//!
//! Measures:
//! 1. Numerical parity against scalar FP32 reference (`max_abs_err`, `rel_err`).
//! 2. Decomposed T0.3 cost model:
//!    - Fixed + cross-NUMA barrier overhead (`empty_ping`, gate <= 10 us)
//!    - Cold DDR5 bandwidth & per-expert marginal cost (`E = 4, 8, 12` rotating across 384 cold experts)
//!    - Per-route compute marginal cost (`E = 8` fixed while varying routes `R = 8, 16, 24, 32`)
//!    - Lane count sweep (`8` physical cores/node vs `12` vs `14` SMT threads/node)
//! 3. T0.4 Zen 4 L3 pre-stashing & Victim-L3 protection:
//!    - Pre-stash time for `5` and `6` experts (`gate <= 180 us`)
//!    - L3-hot execution time for `6 experts + 12 routes` (`gate <= 95 us`)
//!    - Mixed `6 L3-hot + 3 cold DDR5` with & without NTA on cold experts + `48 MiB` predictor L3 residency check

use std::time::Instant;
use xflare_cpu::{CpuRoute, GatedAct, HostExpertEngine, MoeGeometry};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn p95(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[(v.len() * 95) / 100]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lanes: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(14);
    let num_experts: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(384);
    let use_hugetlb: bool = args.get(3).map(|s| s == "hugetlb").unwrap_or(false);

    let geom = MoeGeometry {
        hidden: 5120,
        inter: 2304,
        num_experts,
        act: GatedAct::ClampedSwiGlu { limit: 7.0 },
    };
    let expert_mb = geom.expert_bytes() as f64 / 1e6;
    println!(
        "=== XFlare T0.3/T0.4 Bench: H={} I={} E={} ({:.2} MB/expert, {:.2} GiB total), lanes/node={}, hugetlb={} ===",
        geom.hidden,
        geom.inter,
        num_experts,
        expert_mb,
        (geom.expert_bytes() * num_experts) as f64 / (1u64 << 30) as f64,
        lanes,
        use_hugetlb
    );

    let t_init = Instant::now();
    let mut eng = HostExpertEngine::new_synthetic(geom, num_experts, lanes, use_hugetlb, false)
        .expect("Failed to allocate synthetic NUMA expert shards");
    println!(
        "Allocated {} experts across {} NUMA nodes in {:.2}s",
        num_experts,
        eng.num_nodes(),
        t_init.elapsed().as_secs_f64()
    );

    // Prepare MXFP8 input activations for 8 tokens
    let max_t = 8usize;
    let mut x_mxfp8 = vec![0u8; max_t * geom.hidden];
    let x_scales = vec![125u8; max_t * (geom.hidden / 32)];
    for (idx, b) in x_mxfp8.iter_mut().enumerate() {
        // Non-zero normal E4M3 values (0x38 = 1.0, 0x3C = 1.5, 0xB8 = -1.0)
        *b = match idx % 4 {
            0 => 0x38,
            1 => 0x3C,
            2 => 0xB8,
            _ => 0x34,
        };
    }
    let mut out = vec![0.0f32; max_t * geom.hidden];

    // ---- 1. Numerical Parity Check against FP32 Reference ----
    let test_routes = vec![
        CpuRoute { expert_id: 3, token_id: 0, flags: 0, weight: 0.45 },
        CpuRoute { expert_id: 3, token_id: 1, flags: 0, weight: 0.35 },
        CpuRoute { expert_id: 17, token_id: 0, flags: 0, weight: 0.55 },
        CpuRoute { expert_id: 42, token_id: 2, flags: 0, weight: 0.25 },
    ];
    out.fill(0.0);
    eng.forward_mxfp8(3, &x_mxfp8, &x_scales, &test_routes, &mut out);
    let ref_out = eng.forward_scalar_ref(&x_mxfp8, &x_scales, &test_routes, 3);
    let mut max_abs = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for i in 0..(3 * geom.hidden) {
        let d = (out[i] - ref_out[i]) as f64;
        max_abs = max_abs.max(d.abs());
        sum_sq_err += d * d;
        sum_sq_ref += (ref_out[i] as f64) * (ref_out[i] as f64);
    }
    let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
    println!(
        "[PARITY] max_abs_diff={:.3e}, rel_l2_err={:.3e} (ref_rms={:.3e})",
        max_abs,
        rel_l2,
        (sum_sq_ref / (3 * geom.hidden) as f64).sqrt()
    );
    assert!(rel_l2 < 1e-4, "AVX-512 parity failed: rel_l2={rel_l2}");

    // ---- 2. Fixed + Barrier Overhead (`empty_ping`) ----
    for _ in 0..200 { eng.empty_ping(); }
    let mut ping_us = Vec::with_capacity(2000);
    for _ in 0..2000 {
        let t0 = Instant::now();
        eng.empty_ping();
        ping_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    println!(
        "[T0.3 FIXED/BARRIER] empty_ping median={:.2} us, p95={:.2} us (gate <= 10 us)",
        median(ping_us.clone()),
        p95(ping_us)
    );

    // ---- 3. Cold DDR5 Sweep (rotating through all 384 experts so nothing sits in L3) ----
    let mut cursor = 0usize;
    let mut cold_results: Vec<(usize, usize, f64, f64)> = Vec::new();
    for &(n_exp, n_routes) in &[(4, 8), (8, 8), (8, 16), (8, 24), (8, 32), (12, 16), (12, 24)] {
        let iters = 80;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut routes = Vec::with_capacity(n_routes);
            for r in 0..n_routes {
                let eid = ((cursor + (r % n_exp)) % num_experts) as u16;
                let tid = ((r / n_exp) % max_t) as u8;
                routes.push(CpuRoute { expert_id: eid, token_id: tid, flags: 0, weight: 0.25 });
            }
            cursor = (cursor + n_exp) % num_experts;
            out.fill(0.0);
            let t0 = Instant::now();
            eng.forward_mxfp8(max_t.min(6), &x_mxfp8, &x_scales, &routes, &mut out);
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let med = median(times.clone());
        let p95v = p95(times);
        let bw_gbs = (n_exp as f64 * geom.expert_bytes() as f64) / (med * 1e-6) / 1e9;
        println!(
            "[T0.3 COLD DDR5] E={:2}, R={:2} -> median={:6.1} us, p95={:6.1} us, eff_BW={:6.1} GB/s ({:.1} us/expert)",
            n_exp, n_routes, med, p95v, bw_gbs, med / n_exp as f64
        );
        cold_results.push((n_exp, n_routes, med, bw_gbs));
    }

    // Solve linear model: T = fixed + a * E + b * R from (4,8), (8,8), (8,24), (12,24)
    let t_4_8 = cold_results[0].2;
    let t_8_8 = cold_results[1].2;
    let t_8_16 = cold_results[2].2;
    let t_8_24 = cold_results[3].2;
    let t_12_24 = cold_results[6].2;
    let marginal_exp_us = ((t_8_8 - t_4_8) / 4.0 + (t_12_24 - t_8_24) / 4.0) * 0.5;
    let marginal_bw_gbs = (geom.expert_bytes() as f64) / (marginal_exp_us * 1e-6) / 1e9;
    let marginal_route_us = (t_8_24 - t_8_8) / 16.0;
    let inferred_fixed_us = t_8_16 - marginal_exp_us * 8.0 - marginal_route_us * 16.0;
    println!(
        "[T0.3 DECOMPOSED MODEL] fixed={:.1} us, mem_marginal={:.2} us/expert ({:.1} GB/s), route_compute={:.2} us/route",
        inferred_fixed_us, marginal_exp_us, marginal_bw_gbs, marginal_route_us
    );

    // ---- 4. T0.4 Attention-Window L3 Pre-Stashing (5 & 6 experts) ----
    for &k_pre in &[5usize, 6usize] {
        let mut prestash_us = Vec::with_capacity(60);
        let mut l3_exec_us = Vec::with_capacity(60);
        let mut l3_repeat_us = Vec::with_capacity(60);
        for _ in 0..60 {
            let mut eids = Vec::with_capacity(k_pre);
            for j in 0..k_pre {
                eids.push(((cursor + j) % num_experts) as u16);
            }
            cursor = (cursor + k_pre) % num_experts;

            // Step A: Pre-stash during simulated GPU attention window
            let t0 = Instant::now();
            eng.prestash_l3(&eids);
            prestash_us.push(t0.elapsed().as_secs_f64() * 1e6);

            // Step B: Execute 2 routes per pre-stashed expert (e.g., 6 experts + 12 routes)
            let mut routes = Vec::with_capacity(k_pre * 2);
            for (idx, &eid) in eids.iter().enumerate() {
                routes.push(CpuRoute { expert_id: eid, token_id: (idx % 6) as u8, flags: 1, weight: 0.3 });
                routes.push(CpuRoute { expert_id: eid, token_id: ((idx + 1) % 6) as u8, flags: 1, weight: 0.2 });
            }
            out.fill(0.0);
            let t1 = Instant::now();
            eng.forward_mxfp8(6, &x_mxfp8, &x_scales, &routes, &mut out);
            l3_exec_us.push(t1.elapsed().as_secs_f64() * 1e6);

            // Step C: Immediate repeat on identical 6 experts (pure L3-resident floor)
            out.fill(0.0);
            let t2 = Instant::now();
            eng.forward_mxfp8(6, &x_mxfp8, &x_scales, &routes, &mut out);
            l3_repeat_us.push(t2.elapsed().as_secs_f64() * 1e6);
        }
        let ps_med = median(prestash_us.clone());
        let ex_med = median(l3_exec_us.clone());
        let rp_med = median(l3_repeat_us.clone());
        println!(
            "[T0.4 L3 PRESTASH] K={} (R={}) -> prestash={:.1} us (p95={:.1}, {:.1} GB/s), L3_exec={:.1} us (p95={:.1}), L3_repeat={:.1} us ({:.1} us/exp)",
            k_pre,
            k_pre * 2,
            ps_med,
            p95(prestash_us),
            (k_pre as f64 * geom.expert_bytes() as f64) / (ps_med * 1e-6) / 1e9,
            ex_med,
            p95(l3_exec_us),
            rp_med,
            rp_med / k_pre as f64
        );
    }

    // ---- 5. T0.4 Mixed (6 L3-hot + 3 cold DDR5) + 48 MiB Predictor L3 Residency (NTA off vs on) ----
    // Allocate a 6 MiB/node (= 48 MiB aggregate across 8 nodes, matching the 48 MiB ShadowRecurDepthAttn predictor)
    // buffer on Node 0 and measure read latency right after streaming 3 cold experts with NTA off vs on.
    let pred_buf: Vec<u64> = vec![0x1234_5678_9abc_def0; (6 << 20) / 8];
    for &nta in &[false, true] {
        eng.set_nta_for_cold(nta);
        let mut mixed_us = Vec::with_capacity(50);
        let mut pred_us = Vec::with_capacity(50);
        let mut sink = 0u64;
        for _ in 0..50 {
            // Warm predictor buffer in L3
            for chunk in pred_buf.chunks_exact(8) { sink ^= chunk[0]; }
            let mut hot = Vec::with_capacity(6);
            for j in 0..6 { hot.push(((cursor + j) % num_experts) as u16); }
            let mut cold = Vec::with_capacity(3);
            for j in 0..3 { cold.push(((cursor + 6 + j) % num_experts) as u16); }
            cursor = (cursor + 9) % num_experts;
            eng.prestash_l3(&hot);
            let mut routes = Vec::with_capacity(18);
            for (i, &e) in hot.iter().enumerate() {
                routes.push(CpuRoute { expert_id: e, token_id: (i % 6) as u8, flags: 1, weight: 0.3 });
                routes.push(CpuRoute { expert_id: e, token_id: ((i + 1) % 6) as u8, flags: 1, weight: 0.2 });
            }
            for (i, &e) in cold.iter().enumerate() {
                routes.push(CpuRoute { expert_id: e, token_id: (i % 6) as u8, flags: 0, weight: 0.3 });
                routes.push(CpuRoute { expert_id: e, token_id: ((i + 2) % 6) as u8, flags: 0, weight: 0.2 });
            }
            out.fill(0.0);
            let t0 = Instant::now();
            eng.forward_mxfp8(6, &x_mxfp8, &x_scales, &routes, &mut out);
            mixed_us.push(t0.elapsed().as_secs_f64() * 1e6);

            // Re-read 6 MiB Node-0 predictor slice to test L3 residency
            let tp = Instant::now();
            for chunk in pred_buf.chunks_exact(8) { sink ^= chunk[0]; }
            pred_us.push(tp.elapsed().as_secs_f64() * 1e6);
        }
        std::hint::black_box(sink);
        println!(
            "[T0.4 MIXED 6-L3 + 3-COLD (R=18)] nta={} -> median={:.1} us, p95={:.1} us | 6MiB_pred_reread={:.1} us ({:.1} GB/s)",
            nta,
            median(mixed_us.clone()),
            p95(mixed_us),
            median(pred_us.clone()),
            (6.0 * 1024.0 * 1024.0) / (median(pred_us) * 1e-6) / 1e9
        );
    }
}
