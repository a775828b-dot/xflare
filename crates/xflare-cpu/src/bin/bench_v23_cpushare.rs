//! Quick v2.3 microbenchmark: measure 64-core EPYC 9334 tiled AVX-512 BF16 GEMM speed
//! for Prefill CPU-Share (20 experts x 1,024 tokens/expert = 64K prefill workload).

use std::time::Instant;
use xflare_cpu::{GatedAct, HostExpertEngine, MoeGeometry, CpuRoute};

fn main() {
    let geom = MoeGeometry {
        hidden: 5120,
        inter: 2304,
        num_experts: 20,
        act: GatedAct::ClampedSwiGlu { limit: 7.0 },
    };
    let mut eng = HostExpertEngine::new_synthetic(geom, 20, 8, false, false).expect("init");
    // Simulate 16 experts x 64 tokens each (= 1024 routes) scaled to 1024 tok/expert
    // using current M=8 engine as baseline lower bound
    let n_tok = 256usize;
    let x_bf16 = vec![0x3c00u16; n_tok * geom.hidden];
    let mut out_f32 = vec![0.0f32; n_tok * geom.hidden];

    for &(n_exp, tok_per_exp) in &[(4usize, 64usize), (8, 64), (16, 64)] {
        let mut routes = Vec::with_capacity(n_exp * tok_per_exp);
        for e in 0..n_exp {
            for t in 0..tok_per_exp {
                routes.push(CpuRoute {
                    expert_id: e as u16,
                    token_id: (t % n_tok) as u8,
                    flags: 0,
                    weight: 0.2,
                });
            }
        }
        // Warmup
        eng.forward_bf16(n_tok, &x_bf16, &routes, &mut out_f32);
        let t0 = Instant::now();
        let iters = 3;
        for _ in 0..iters {
            eng.forward_bf16(n_tok, &x_bf16, &routes, &mut out_f32);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let flops = (n_exp * tok_per_exp) as f64 * (3.0 * 5120.0 * 2304.0 * 2.0);
        let tflops = flops / (ms * 1e-3) / 1e12;
        let scaled_1024_ms = ms * (1024.0 / tok_per_exp as f64);
        println!(
            "Existing M=8 engine: {}E x {}T => {:.2} ms ({:.2} TFLOP/s) | scaled to 1024T/E: {:.1} ms ({:.2} ms/expert)",
            n_exp, tok_per_exp, ms, tflops, scaled_1024_ms, scaled_1024_ms / (n_exp as f64)
        );
    }
}
