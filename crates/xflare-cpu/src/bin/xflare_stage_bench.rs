//! Multi-Format Stage Repacker Benchmark & Bit-Exact Slab Dumper (`xflare_stage_bench`).
//!
//! Repacks experts from an 8-NUMA `XFW` (v1 or v2) weight pool into GPU format
//! (`b12x` MXFP4 or row-major `MiniExperts` NVFP4 / MXFP8), benchmarks 64-core streaming
//! throughput, and optionally dumps all tiles of a layer to disk for bit-exact `torch.equal`
//! verification against GPU weight loaders.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use xflare_cpu::stage::{STAGE_TILE_EXPERTS, StageSlabLayout};
use xflare_cpu::{ExpertFormat, GatedAct, HostExpertEngine, MoeGeometry, NumaBuffer};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pool = PathBuf::from(args.get(1).expect("Usage: xflare_stage_bench <manifest.json> [dump_path] [lanes] [layer_id] [--all-tiles]"));
    let dump_path = args.get(2).filter(|s| *s != "-").map(PathBuf::from);
    let lanes: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let layer_id: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let dump_all_tiles = args.iter().any(|s| s == "--all-tiles");

    let (manifest, mut engine) = HostExpertEngine::from_xfw_pool(&pool, lanes, false)?;
    let fmt = match manifest.layer_formats.get(layer_id).map(String::as_str) {
        Some("nvfp4") => ExpertFormat::Nvfp4Block16,
        Some("mxfp8") => ExpertFormat::Mxfp8Block32,
        _ => ExpertFormat::Mxfp4Block32,
    };
    let act = match manifest.act_kind.as_str() {
        "situ" => GatedAct::SiTU {
            gate_cap: manifest.act_limit,
            up_cap: if manifest.act_up_cap > 0.0 { manifest.act_up_cap } else { 25.0 },
        },
        "clamped_swiglu" => GatedAct::ClampedSwiGlu { limit: manifest.act_limit },
        _ => GatedAct::SwiGlu,
    };
    let geom = MoeGeometry {
        hidden: manifest.hidden,
        inter: manifest.inter,
        num_experts: manifest.num_experts,
        act,
    };
    let layout = StageSlabLayout::for_format(geom, fmt, STAGE_TILE_EXPERTS);
    let slab = NumaBuffer::alloc_on_node(0, layout.slab_bytes, false)?;
    let layer_base = (layer_id * manifest.num_experts) as u16;
    let num_tiles = (manifest.num_experts + STAGE_TILE_EXPERTS - 1) / STAGE_TILE_EXPERTS;

    let mut tiles: Vec<[u16; STAGE_TILE_EXPERTS]> = Vec::with_capacity(num_tiles);
    for t in 0..num_tiles {
        tiles.push(std::array::from_fn(|i| {
            let local_e = t * STAGE_TILE_EXPERTS + i;
            if local_e < manifest.num_experts {
                layer_base + local_e as u16
            } else {
                u16::MAX
            }
        }));
    }

    for _ in 0..2 {
        engine.stage_b12x_tile(&tiles[0], slab.ptr);
    }

    let t0 = Instant::now();
    for tile in &tiles {
        engine.stage_b12x_tile(tile, slab.ptr);
    }
    let dt_layer = t0.elapsed().as_secs_f64();
    let dt_tile_ms = dt_layer * 1e3 / (num_tiles as f64);
    let tile_bytes = (layout.w1_fp4_bytes
        + layout.w1_bs_bytes
        + layout.w2_fp4_bytes
        + layout.w2_bs_bytes
        + layout.g1_bytes
        + layout.g2_bytes) as f64;
    println!(
        "[STAGE BENCH] fmt={fmt:?} lanes={lanes}/node | 32 experts ({:.1} MB) = {:.2} ms ({:.1} GB/s effective output, {num_tiles} tiles = {:.2} ms/layer)",
        tile_bytes / 1e6,
        dt_tile_ms,
        (tile_bytes / 1e9) / (dt_tile_ms * 1e-3),
        dt_layer * 1e3,
    );

    if let Some(p) = dump_path {
        let mut f = File::create(&p)?;
        if dump_all_tiles {
            for tile in &tiles {
                engine.stage_b12x_tile(tile, slab.ptr);
                let slice = unsafe { std::slice::from_raw_parts(slab.ptr, layout.slab_bytes) };
                f.write_all(slice)?;
            }
            println!(
                "[STAGE BENCH] Dumped all {num_tiles} tiles ({} experts, {} B) -> {:?}",
                manifest.num_experts,
                layout.slab_bytes * num_tiles,
                p
            );
        } else {
            engine.stage_b12x_tile(&tiles[0], slab.ptr);
            let slice = unsafe { std::slice::from_raw_parts(slab.ptr, layout.slab_bytes) };
            f.write_all(slice)?;
            println!("[STAGE BENCH] Dumped tile 0 ({} B) -> {:?}", layout.slab_bytes, p);
        }
    }
    Ok(())
}
