//! Standalone microbenchmark for GLM-5.3 CPU MoE geometry.
//!
//! Run:
//!   cargo run --release --bin bench_glm_cpu -- <lanes_per_node> [manifest.json]

use std::env;
use std::path::Path;
use std::time::Instant;

use xflare_cpu::{CpuRoute, GatedAct, HostExpertEngine, MoeGeometry};

const HIDDEN: usize = 6144;
const INTER: usize = 2048;
const NUM_EXPERTS: usize = 256;
const NUM_NODES: usize = 4;
const MAX_TOKENS: usize = 256;
const MAX_ROUTES: usize = 2048;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn stats(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = percentile(&samples, 0.50);
    let p95 = percentile(&samples, 0.95);
    (median, p95)
}

fn make_routes_decode(cold_k: usize, iter: usize, flags: u8) -> Vec<CpuRoute> {
    (0..cold_k)
        .map(|k| CpuRoute {
            expert_id: ((iter * 8 + k) % NUM_EXPERTS) as u16,
            token_id: 0,
            flags,
            weight: 1.0,
        })
        .collect()
}

fn make_routes_prefill() -> Vec<CpuRoute> {
    let mut routes = Vec::with_capacity(MAX_ROUTES);
    for r in 0..MAX_ROUTES {
        let token_id = (r / 8) as u8;
        let expert_id = ((r * 37 + token_id as usize * 13) % NUM_EXPERTS) as u16;
        routes.push(CpuRoute {
            expert_id,
            token_id,
            flags: 0,
            weight: 1.0,
        });
    }
    routes
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let lanes_per_node: usize = args
        .get(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let manifest = args.get(2).map(String::as_str);

    let geom = MoeGeometry {
        hidden: HIDDEN,
        inter: INTER,
        num_experts: NUM_EXPERTS,
        act: GatedAct::SwiGlu,
    };

    let mut engine = match manifest {
        Some(path) => HostExpertEngine::from_xfw_pool(Path::new(path), lanes_per_node, true)
            .expect("failed to load xfw manifest")
            .1,
        None => HostExpertEngine::new_synthetic(geom, NUM_EXPERTS, lanes_per_node, false, true)
            .expect("failed to alloc synthetic engine"),
    };

    let x_bf16 = vec![0x3c00u16; MAX_TOKENS * HIDDEN];
    let mut out_f32 = vec![0.0f32; MAX_TOKENS * HIDDEN];
    let mut out_bf16 = vec![0u16; MAX_TOKENS * HIDDEN];
    let decode_mask = [1u64, 0, 0, 0];
    let prefill_mask = [u64::MAX; 4];

    println!(
        "=== GLM-5.3 CPU MoE: H={} I={} E={} ({:.2} MB/exp) nodes={} lanes/node={} ===",
        HIDDEN, INTER, NUM_EXPERTS, geom.expert_bytes() as f64 / 1e6, NUM_NODES, lanes_per_node
    );

    for &cold_k in &[2usize, 4, 5, 6, 7, 8] {
        let warmup = 20usize;
        let iters = 120usize;
        let mut samples = Vec::with_capacity(iters);

        for iter in 0..warmup + iters {
            let routes = make_routes_decode(cold_k, iter, 0);
            let t0 = Instant::now();
            engine.forward_bf16_direct(
                1,
                decode_mask,
                &x_bf16[..HIDDEN],
                &routes,
                &mut out_f32[..HIDDEN],
                out_bf16.as_mut_ptr(),
            );
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            if iter >= warmup {
                samples.push(dt);
            }
        }

        let (median_us, p95_us) = stats(samples);
        let bytes = cold_k as f64 * geom.expert_bytes() as f64;
        let eff_gb_s = bytes / (median_us * 1e-6) / 1e9;
        let l75_ms = median_us * 75.0 / 1000.0;

        println!(
            "cold_k={cold_k:>2}  median_us={median_us:>8.1}  p95_us={p95_us:>8.1}  \
             eff_gb_s={eff_gb_s:>6.1}  75L_ms={l75_ms:>6.2}"
        );
    }

    {
        let warmup = 20usize;
        let iters = 200usize;
        let mut samples = Vec::with_capacity(iters);
        let routes: Vec<CpuRoute> = (0u16..8)
            .map(|expert_id| CpuRoute { expert_id, token_id: 0, flags: 1, weight: 1.0 })
            .collect();

        for iter in 0..warmup + iters {
            let t0 = Instant::now();
            engine.forward_bf16_direct(
                1,
                decode_mask,
                &x_bf16[..HIDDEN],
                &routes,
                &mut out_f32[..HIDDEN],
                out_bf16.as_mut_ptr(),
            );
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            if iter >= warmup {
                samples.push(dt);
            }
        }

        let (median_us, p95_us) = stats(samples);
        let bytes = 8.0 * geom.expert_bytes() as f64;
        let eff_gb_s = bytes / (median_us * 1e-6) / 1e9;
        let l75_ms = median_us * 75.0 / 1000.0;

        println!(
            "l3_hot_k=8  median_us={median_us:>8.1}  p95_us={p95_us:>8.1}  \
             eff_gb_s={eff_gb_s:>6.1}  75L_ms={l75_ms:>6.2}"
        );
    }

    {
        let warmup = 5usize;
        let iters = 30usize;
        let mut samples = Vec::with_capacity(iters);
        let routes = make_routes_prefill();

        for iter in 0..warmup + iters {
            let t0 = Instant::now();
            engine.forward_bf16_direct(
                MAX_TOKENS,
                prefill_mask,
                &x_bf16,
                &routes,
                &mut out_f32,
                out_bf16.as_mut_ptr(),
            );
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            if iter >= warmup {
                samples.push(dt);
            }
        }

        let (median_us, p95_us) = stats(samples);
        let l75_s = median_us * 75.0 / 1e6;
        let tok_s_75l = MAX_TOKENS as f64 / l75_s;

        println!(
            "prefill_T=256_R=2048  median_us={median_us:>8.1}  p95_us={p95_us:>8.1}  \
             75L_s={l75_s:>6.3}  75L_tok_s={tok_s_75l:>6.1}"
        );
    }
}
