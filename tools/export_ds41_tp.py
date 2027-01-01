#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export SM120 Multi-GPU TP2 / TP4 Hybrid Cores for DeepSeek-V4.1-Flash-1214.

Uses upstream `hyperflare_recipes` (`deepseek41`) + `ignition` with XFlare's zero-intrusion
`deepseek41_tp` hook (NO modifications to upstream repos!), preserving:
- Vision (`--image-concurrency 2`)
- DSpark Speculative Decoding (`--mtp-draft-tokens 7`, `--vocabulary-parallel-sampling`)
- 1M Context (`1,048,576` tokens), native MLA BF16 + packed FP8 KV cache
- `W x PCIe 5.0` parallel Stage-DMA prefill + lockstep `W`-GPU dynamic hot-slot swap
- ABI v10.2 Mapped-Host mailbox (`6,521,472 B`, 100% backward-compatible with TP1 Cores!)

Example usage:
  # TP2 Ultra evenly split across Socket 0 + Socket 1 (GPUs 0,4):
  # S=129 aligns (384-129)+1_spare = 256 = 8x32 tiles cleanly to ring8 (0 extra DMA tiles).
  CUDA_VISIBLE_DEVICES=0,4 python3 tools/export_ds41_tp.py \\
      --world-size 2 --devices 0,4 --hot-slots 129 --max-concurrency 4 \\
      --prefill-chunk 12288 --stage-ring-bufs 8 --image-concurrency 2 \\
      --model /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \\
      --output /data/workspaces/xflare-env/cores/ds41-1214-tp2-s129-c4-12k-ring8-vl

  # TP4 Ultra (single-socket 4-GPU unit for 4+4 c=48) with Double-Bank ring8 (2x4 ping-pong):
  CUDA_VISIBLE_DEVICES=0,1,2,3 python3 tools/export_ds41_tp.py \\
      --world-size 4 --devices 0,1,2,3 --hot-slots 264 --max-concurrency 24 \\
      --prefill-chunk 16384 --stage-ring-bufs 8 --stage-double-bank --image-concurrency 2 \\
      --model /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \\
      --output /data/workspaces/xflare-env/cores/ds41-1214-tp4-s264-c24-16k-ring8db-vl
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Enable Blackwell SM120 PDL & DSMEM split env defaults BEFORE importing `xflare_recipes`
# (which installs the b12x SM110 split-lagged shim and triggers `b12x.norm.mhc._kernels` init,
# latching `_MHC_PDL` in `_codegen_snapshot()` for both parent and spawned compile workers).
os.environ.setdefault("B12X_SM120_CONSUMER_PDL", "1")
os.environ.setdefault("B12X_MHC_PDL", "1")
os.environ.setdefault("B12X_SM120_DSMEM_SPLIT", "1")
os.environ.setdefault("B12X_TC_GEMV_DSMEM_SPLIT", "1")
os.environ.setdefault("XFLARE_B12X_RACE_BATCH", "2")
os.environ.setdefault("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from xflare_recipes.deepseek41_tp import (
    DS41_DECODER_START,
    b12x_mxfp4_expert_bytes,
    enable_ds41_tp_hybrid_hook_global,
    estimate_ds41_hybrid_device_bytes,
    write_ds41_tp_hot_init_manifest,
)


def _ensure_flare_config(
    config_path: Path,
    cache_root: Path,
    *,
    kernel_cache_dir: str | None = None,
    core_cache_dir: str | None = None,
    staging_dir: str | None = None,
) -> tuple[Path, Path]:
    """Create or update a self-contained Ignition `config.toml` honoring explicit 4-disk split dirs."""
    has_explicit = any(x is not None for x in (kernel_cache_dir, core_cache_dir, staging_dir))
    core_cache = Path(core_cache_dir).resolve() if core_cache_dir else (cache_root / "cores")
    staging = Path(staging_dir).resolve() if staging_dir else (cache_root / "export_staging")
    kernel_cache = Path(kernel_cache_dir).resolve() if kernel_cache_dir else (cache_root / "kernels")
    hub_cache = cache_root / "hub"
    if has_explicit or not config_path.is_file():
        config_path.parent.mkdir(parents=True, exist_ok=True)
        for d in (core_cache, staging, hub_cache, kernel_cache):
            d.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            "[paths]\n"
            f'hub_cache = "{hub_cache}"\n'
            f'kernel_cache = "{kernel_cache}"\n'
            f'core_cache = "{core_cache}"\n'
            f'export_staging = "{staging}"\n',
            encoding="utf-8",
        )
    return config_path, core_cache


def main(cli_args: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="XFlare DeepSeek-V4.1-Flash TP2/TP4 Hybrid Core Exporter")
    ap.add_argument("--model", required=True, help="Path to local DeepSeek-V4.1-Flash-1214 checkpoint")
    ap.add_argument("--output", required=True, help="Output directory / symlink for exported Ignition Core")
    ap.add_argument("--world-size", type=int, choices=(2, 4), required=True)
    ap.add_argument(
        "--devices",
        default=None,
        help="Physical GPU IDs (e.g. 0,4 or 0,1,4,5) recorded in metadata; also sets CUDA_VISIBLE_DEVICES if unset",
    )
    ap.add_argument("--hot-slots", type=int, default=None, help="GPU-hot experts/layer (default: 120 TP2, 240 TP4)")
    ap.add_argument("--enc-hot-slots", type=int, default=None, help="Optional asymmetric hot slots for Encoder L0..19 (e.g. 256 -> exact 4 tiles)")
    ap.add_argument("--dec-hot-slots", type=int, default=None, help="Optional asymmetric hot slots for Decoder L20..39 (e.g. 216)")
    ap.add_argument("--hot-profile", default=None, help="Optional routing frequency seed JSON or knapsack safetensors")
    ap.add_argument("--max-concurrency", type=int, default=None, help="Max concurrent requests (default: 4 TP2, 16 TP4)")
    ap.add_argument("--prefill-chunk", type=int, default=16384, help="Prefill chunk size (default: 16384)")
    ap.add_argument("--stage-tile-experts", type=int, default=32, help="Double-buffered Stage-DMA tile size (default: 32)")
    ap.add_argument("--stage-ring-bufs", type=int, choices=(2, 3, 4, 8), default=None, help="GPU Stage-DMA ring buffers (2=legacy, 4=TP4 0-DMA norm_b, 8=TP2 0-DMA norm_b; default: XFLARE_STAGE_RING_BUFS or 2)")
    ap.add_argument("--stage-double-bank", action="store_true", help="Enable 2x(K/2) ping-pong GPU stage banks (requires --stage-ring-bufs 8; overlaps L+1 DMA across norm_b)")
    ap.add_argument("--stage-min-tokens", type=int, default=8192, help="Min tokens to engage Stage-DMA (default: 8192)")
    ap.add_argument("--stage-layer-end", type=int, default=DS41_DECODER_START, help="Stage-DMA layer end (default: 20)")
    ap.add_argument("--max-moe-chunk", type=int, default=16384, help="Max MoE chunk tokens (default: 16384)")
    ap.add_argument("--layer-major-prefill", action="store_true", default=False,
                    help="Enable Layer-Major superblock prefill for T > lm_sub_chunk (e.g. 64K chunk with ring2 double-buf)")
    ap.add_argument("--lm-sub-chunk", type=int, default=2048,
                    help="Attention/mHC/Engram/AllReduce micro-chunk size for --layer-major-prefill (default: 2048)")
    ap.add_argument("--draft-tokens", type=int, default=7, help="DSpark speculative draft tokens (default: 7)")
    ap.add_argument("--graph-budget", type=int, default=None, help="Speculative graph budget (default: 32 TP2, 64 TP4)")
    ap.add_argument("--token-capacity", type=int, default=None, help="Speculative token capacity (default: 64 TP2, 128 TP4)")
    ap.add_argument("--image-concurrency", type=int, default=2, help="Vision image concurrency (0 = omit vision)")
    ap.add_argument("--headroom-mib", type=int, default=None, help="Optional per-GPU headroom override in MiB")
    ap.add_argument("--config", default=None, help="Optional Ignition config.toml path")
    ap.add_argument("--kernel-cache-dir", default=None, help="Ignition compiled kernel-cache directory (recommended on 9100 PRO cold1)")
    ap.add_argument("--core-cache-dir", default=None, help="Ignition content-addressed core-cache directory (recommended on 9100 PRO cold3)")
    ap.add_argument("--staging-dir", default=None, help="Temporary export staging directory (recommended on 9100 PRO cold4)")
    ap.add_argument("--repo-id", default=None, help="Optional repo-id namespace to isolate Core cache entry")
    ap.add_argument("--autotune-effort", choices=("off", "default", "audit"), default="default")
    ap.add_argument("--compile-workers", type=int, default=None)
    ap.add_argument("--no-stage-prefill", action="store_true", default=False)
    ap.add_argument("--no-dyn-swap", action="store_true", default=False)
    ap.add_argument("--no-packed-prefill", action="store_true", default=False)
    ap.add_argument("--no-vp-sampling", action="store_true", default=False)
    ap.add_argument("--context-recall", dest="context_recall", action="store_true", default=True,
                    help="Attach lossless vocabulary-parallel GPU Context Recall v3.5 (default: on)")
    ap.add_argument("--no-context-recall", dest="context_recall", action="store_false",
                    help="Disable GPU Context Recall v3.5 for A/B baselines")
    ap.add_argument("--recall-tier", choices=("auto", "v3", "v4"), default="auto",
                    help="Context Recall tier: auto (resolves to v3 on TP>1 or c>=2), v3, or v4 (Fail-Closed on TP>1)")
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args(cli_args)

    ws = int(args.world_size)
    hot_slots = int(args.hot_slots if args.hot_slots is not None else (120 if ws == 2 else 240))
    max_conc = int(args.max_concurrency if args.max_concurrency is not None else (4 if ws == 2 else 16))
    graph_budget = int(args.graph_budget if args.graph_budget is not None else (32 if ws == 2 else 64))
    tok_cap = int(args.token_capacity if args.token_capacity is not None else (64 if ws == 2 else 128))
    phys_devices = (
        [int(x.strip()) for x in args.devices.split(",") if x.strip()]
        if args.devices
        else list(range(ws))
    )
    if len(phys_devices) != ws:
        raise SystemExit(f"--devices {phys_devices} length != --world-size {ws}")
    if args.layer_major_prefill:
        if args.lm_sub_chunk < 512 or args.lm_sub_chunk % 128 != 0:
            raise SystemExit(f"--lm-sub-chunk must be >= 512 and divisible by 128, got {args.lm_sub_chunk}")
        if args.prefill_chunk > args.lm_sub_chunk and args.prefill_chunk % args.lm_sub_chunk != 0:
            raise SystemExit(
                f"--prefill-chunk ({args.prefill_chunk}) must be divisible by --lm-sub-chunk ({args.lm_sub_chunk})"
            )

    if args.devices and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(d) for d in phys_devices)

    # Set spawn-safe env vars BEFORE importing torch / ignition so mp.spawn workers auto-install the hook!
    os.environ["XFLARE_DS41_TP_HYBRID"] = "1"
    os.environ["XFLARE_DS41_TP_WORLD_SIZE"] = str(ws)
    enc_hot = int(args.enc_hot_slots) if args.enc_hot_slots is not None else None
    dec_hot = int(args.dec_hot_slots) if args.dec_hot_slots is not None else None
    os.environ["XFLARE_DS41_TP_HOT_SLOTS"] = str(hot_slots)
    if enc_hot is not None:
        os.environ["XFLARE_DS41_TP_ENC_HOT_SLOTS"] = str(enc_hot)
    if dec_hot is not None:
        os.environ["XFLARE_DS41_TP_DEC_HOT_SLOTS"] = str(dec_hot)
    os.environ["XFLARE_DS41_TP_STAGE_PREFILL"] = "0" if args.no_stage_prefill else "1"
    os.environ["XFLARE_DS41_TP_STAGE_TILE"] = str(args.stage_tile_experts)
    if args.stage_ring_bufs is not None:
        os.environ["XFLARE_STAGE_RING_BUFS"] = str(args.stage_ring_bufs)
    if args.stage_double_bank:
        os.environ["XFLARE_STAGE_DOUBLE_BANK"] = "1"
    os.environ["XFLARE_DS41_TP_STAGE_MIN_TOKENS"] = str(args.stage_min_tokens)
    os.environ["XFLARE_DS41_TP_STAGE_LAYER_END"] = str(args.stage_layer_end)
    os.environ["XFLARE_DS41_TP_MAX_MOE_CHUNK"] = str(args.max_moe_chunk)
    os.environ["XFLARE_DS41_TP_DYN_SWAP"] = "0" if args.no_dyn_swap else "1"
    from xflare_recipes.recall import resolve_recall_tier
    resolved_recall_tier = (
        resolve_recall_tier(args.recall_tier, world_size=ws, max_active=max_conc)
        if args.context_recall
        else "v3"
    )
    os.environ["XFLARE_DS41_TP_CONTEXT_RECALL"] = "1" if args.context_recall else "0"
    os.environ["XFLARE_DS41_TP_RECALL_TIER"] = resolved_recall_tier
    os.environ["XFLARE_DS41_TP_LAYER_MAJOR_PREFILL"] = "1" if args.layer_major_prefill else "0"
    os.environ["XFLARE_DS41_TP_LM_SUB_CHUNK"] = str(args.lm_sub_chunk)
    if args.hot_profile:
        os.environ["XFLARE_DS41_TP_HOT_PROFILE"] = str(args.hot_profile)
    if args.headroom_mib is not None:
        os.environ["XFLARE_DS41_TP_HEADROOM_MIB"] = str(args.headroom_mib)

    # Enable Blackwell SM120 PDL & DSMEM split optimizations proven on PRO 5000 TP8
    os.environ.setdefault("B12X_SM120_CONSUMER_PDL", "1")
    os.environ.setdefault("B12X_MHC_PDL", "1")
    os.environ.setdefault("B12X_SM120_DSMEM_SPLIT", "1")
    os.environ.setdefault("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    # Bound b12x parallel race workspaces (default 32 can spike >14 GiB on prefill16384 WoProjection)
    os.environ.setdefault("XFLARE_B12X_RACE_BATCH", "2")

    out_path = Path(args.output).resolve()
    cache_root = out_path.parent / "_ignition_cache"
    cfg_path, core_cache_root = _ensure_flare_config(
        Path(args.config).resolve() if args.config else (cache_root / "flare_config.toml"),
        cache_root,
        kernel_cache_dir=args.kernel_cache_dir,
        core_cache_dir=args.core_cache_dir,
        staging_dir=args.staging_dir,
    )
    repo_id = args.repo_id or f"xflare/{out_path.name}"
    logical_gpus = ",".join(str(i) for i in range(ws))

    cli_argv = [
        "export",
        str(Path(args.model).resolve()),
        "--config", str(cfg_path),
        "--repo-id", repo_id,
        "--gpus", logical_gpus,
        "--max-concurrency", str(max_conc),
        "--prefill-chunk-size", str(args.prefill_chunk),
        "--expert-scale-compression", "native",
        "--mla-compute-mode", "bf16",
        "--mtp-draft-tokens", str(args.draft_tokens),
        "--speculative-graph-budget", str(graph_budget),
        "--speculative-token-capacity", str(tok_cap),
        "--draft-head-quantization", "nvfp4",
        "--markov-head-quantization", "fp8" if not args.no_vp_sampling else "nvfp4",
        "--native-dense-activations",
        "--autotune-effort", args.autotune_effort,
        "--verbose",
    ]
    if not args.no_vp_sampling:
        cli_argv.append("--vocabulary-parallel-sampling")
    if not args.no_packed_prefill:
        cli_argv.append("--packed-prefill")
    else:
        cli_argv.append("--no-packed-prefill")
    if args.image_concurrency > 0:
        cli_argv.extend(["--image-concurrency", str(args.image_concurrency)])
    if args.compile_workers is not None:
        cli_argv.extend(["--compile-workers", str(args.compile_workers)])

    per_exp = b12x_mxfp4_expert_bytes(ws)
    eff_enc_s = hot_slots if enc_hot is None else enc_hot
    eff_dec_s = hot_slots if dec_hot is None else dec_hot
    hot_gib = ((eff_enc_s * 20 + eff_dec_s * 20) * per_exp) / (1024**3)
    stage_ring_bufs = max(2, min(8, int(os.environ.get("XFLARE_STAGE_RING_BUFS", "2"))))
    stage_gib = (stage_ring_bufs * args.stage_tile_experts * per_exp) / (1024**3)
    tot_dev_bytes = estimate_ds41_hybrid_device_bytes(
        hot_slots=hot_slots,
        world_size=ws,
        stage_tile_experts=0 if args.no_stage_prefill else args.stage_tile_experts,
        stage_ring_bufs=stage_ring_bufs,
        enc_hot_slots=enc_hot,
        dec_hot_slots=dec_hot,
    )
    lm_desc = f"lm={args.lm_sub_chunk}" if args.layer_major_prefill else "lm=off"
    print(
        f"[export_ds41_tp] DS4.1-1214 TP{ws} (phys_gpus={phys_devices}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}) "
        f"| S={eff_enc_s}/{eff_dec_s} (avg {(eff_enc_s+eff_dec_s)/2:.0f}/384, {hot_gib:.2f} GiB/GPU hot + {stage_gib:.2f} GiB/GPU stage[ring{stage_ring_bufs}], est_total={tot_dev_bytes/1024**3:.1f} GiB) "
        f"| c={max_conc}, chunk={args.prefill_chunk}, {lm_desc}, vision={args.image_concurrency}, dspark={args.draft_tokens}, recall={args.context_recall}"
    )
    print("[export_ds41_tp] ignition argv:", " ".join(cli_argv), flush=True)

    if args.dry_run:
        return 0

    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(65536, hard if hard > 0 else 65536)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass

    info = enable_ds41_tp_hybrid_hook_global(
        world_size=ws,
        hot_slots=hot_slots,
        enc_hot_slots=enc_hot,
        dec_hot_slots=dec_hot,
        hot_profile_path=args.hot_profile,
        stage_prefill=not args.no_stage_prefill,
        stage_tile_experts=args.stage_tile_experts,
        stage_min_tokens=args.stage_min_tokens,
        stage_layer_end=args.stage_layer_end,
        max_moe_chunk_tokens=args.max_moe_chunk,
        dynamic_hot_swap=not args.no_dyn_swap,
        context_recall=bool(args.context_recall),
        recall_tier=resolved_recall_tier,
        layer_major_prefill=bool(args.layer_major_prefill),
        lm_sub_chunk=int(args.lm_sub_chunk),
        stage_ring_bufs=stage_ring_bufs,
    )

    # Track newly created core directory under `core_cache_root`
    models_root = core_cache_root / "models" / repo_id.replace("/", "--")
    before = set(models_root.iterdir()) if models_root.is_dir() else set()
    all_before = set(core_cache_root.rglob("manifest.json")) if core_cache_root.is_dir() else set()

    from hyperflare_recipes.cli import main as ignition_cli_main

    rc = int(ignition_cli_main(cli_argv) or 0)
    if rc != 0:
        print(f"[export_ds41_tp] ERROR: ignition CLI exited with rc={rc}", file=sys.stderr)
        return rc

    # Locate the newly exported Core directory
    target_core: Path | None = None
    if models_root.is_dir():
        new_entries = sorted(set(models_root.iterdir()) - before, key=lambda p: p.stat().st_mtime)
        if new_entries:
            target_core = new_entries[-1]
    if target_core is None and core_cache_root.is_dir():
        all_after = set(core_cache_root.rglob("manifest.json")) - all_before
        if all_after:
            target_core = sorted(all_after, key=lambda p: p.stat().st_mtime)[-1].parent
        else:
            # Also check `.safetensors` or `core.manifest`
            cands = sorted(core_cache_root.rglob("*.manifest"), key=lambda p: p.stat().st_mtime)
            if cands:
                target_core = cands[-1].parent
    if target_core is None and core_cache_root.is_dir():
        # Fallback: find newest directory containing `envelope` or `rank-0` under core_cache_root
        cands = sorted(
            (
                p.parent
                for p in core_cache_root.rglob("*")
                if p.is_file()
                and (
                    (p.name == "model.safetensors" and (p.parent / "deployments").is_dir())
                    or p.name in ("envelope.bin", "envelope", "core.json", "metadata.json")
                )
            ),
            key=lambda p: p.stat().st_mtime,
        )
        if cands:
            target_core = cands[-1]
    if target_core is None:
        print(f"[export_ds41_tp] WARNING: could not auto-locate cached core under {core_cache_root}; please inspect core_cache_root", file=sys.stderr)
        return 0

    meta_path = write_ds41_tp_hot_init_manifest(
        target_core,
        world_size=ws,
        hot_ids_per_layer=info["hot_ids_per_layer"],
        stage_tile_experts=0 if args.no_stage_prefill else args.stage_tile_experts,
        stage_min_tokens=int(args.stage_min_tokens),
        devices=phys_devices,
        context_recall=bool(args.context_recall),
        recall_tier=resolved_recall_tier,
        layer_major_prefill=bool(args.layer_major_prefill),
        lm_sub_chunk=int(args.lm_sub_chunk),
        cold_rank_order=info.get("cold_rank_order"),
    )
    if out_path.is_symlink() or out_path.exists():
        if out_path.is_symlink():
            out_path.unlink()
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.symlink_to(target_core)
    print(f"[export_ds41_tp] EXPORT_OK: core={target_core} (link={out_path}), meta={meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
