//! P3.1 Verification & Benchmark: Repack 16 real DS4.1 experts from 8-NUMA XFW1 RAM into bit-exact
//! `b12x` W4A8 staging slab, measure latency/bandwidth, and dump slot 0..1 to disk for bit-exact
//! `torch.equal` verification against `DeepSeekWeightLoader.load_experts`.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use xflare_cpu::stage::{STAGE_TILE_EXPERTS, StageSlabLayout};
use xflare_cpu::{HostExpertEngine, NumaBuffer};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pool = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json"),
    );
    let dump_path = args.get(2).map(PathBuf::from);
    let lanes: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);

    let (manifest, mut engine) = HostExpertEngine::from_xfw_pool(&pool, lanes, false)?;
    let geom = xflare_cpu::MoeGeometry {
        hidden: manifest.hidden,
        inter: manifest.inter,
        num_experts: manifest.num_experts,
        act: xflare_cpu::GatedAct::ClampedSwiGlu { limit: 10.0 },
    };
    let layout = StageSlabLayout::for_geometry(geom, STAGE_TILE_EXPERTS);
    let slab = NumaBuffer::alloc_on_node(0, layout.slab_bytes, false)?;
    let eids: [u16; STAGE_TILE_EXPERTS] = std::array::from_fn(|i| i as u16);

    // Warmup
    for _ in 0..3 {
        engine.stage_b12x_tile(&eids, slab.ptr);
    }
    // Benchmark 20 tiles (all 320 cold experts of 1 full layer!)
    let mut layer_tiles: Vec<[u16; STAGE_TILE_EXPERTS]> = Vec::new();
    for t in 0..20 {
        layer_tiles.push(std::array::from_fn(|i| (64 + t * 16 + i) as u16));
    }
    let t0 = Instant::now();
    for tile in &layer_tiles {
        engine.stage_b12x_tile(tile, slab.ptr);
    }
    let dt_layer = t0.elapsed().as_secs_f64();
    let dt_tile_ms = dt_layer * 1e3 / 20.0;
    let payload_gb = (STAGE_TILE_EXPERTS * 18_800_640) as f64 / 1e9;
    println!(
        "[P3.1 STAGE BENCH] lanes={}/node | 16 experts ({:.1} MB) = {:.2} ms ({:.1} GB/s effective output, 20 tiles = {:.2} ms/layer)",
        lanes,
        payload_gb * 1e3,
        dt_tile_ms,
        payload_gb / (dt_tile_ms * 1e-3),
        dt_layer * 1e3,
    );

    // Repack experts 0..15 of layer 0 and optionally dump for bit-exact Python `torch.equal` verification
    engine.stage_b12x_tile(&eids, slab.ptr);
    if let Some(p) = dump_path {
        let mut f = File::create(&p)?;
        let slice = unsafe { std::slice::from_raw_parts(slab.ptr, layout.slab_bytes) };
        f.write_all(slice)?;
        println!("[P3.1] Dumped slab ({} B) -> {:?}", layout.slab_bytes, p);
    }
    Ok(())
}
