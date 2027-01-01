#!/usr/bin/env python3
"""T0.6a (Project Hard Go/No-Go) & T0.7 (VRAM Accounting):
Export a single-GPU SM120 TP1 DeepSeek-V4.1-Flash Core via Ignition (Option A: standard b12x path,
zero sm103_* kernels) and verify native export + exact memory_report.

Usage:
  # Minimal fast Go/No-Go spike (S=4 hot slots, context=4096, prefill=512, no-dspark):
  python tools/t06a_sm120_tp1_spike.py --mode spike

  # Full T0.7 VRAM accounting (S=60 hot slots, context=524288, prefill=4096, DSpark=7, bs=4):
  python tools/t06a_sm120_tp1_spike.py --mode full --hot-slots 60 --kv-pages 4096
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

os.environ.setdefault("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

_ENGRAM_REL_TARGETS = (
    Path("weights") / "engram-0-weights.safetensors",
    Path("weights") / "engram-1-weights.safetensors",
)
_PROC_MOUNTS_PATH = Path("/proc/mounts")


def _decode_proc_mount_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _read_proc_mount_targets(proc_mounts: Path = _PROC_MOUNTS_PATH) -> set[str]:
    targets: set[str] = set()
    try:
        if proc_mounts.is_file():
            for line in proc_mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    targets.add(os.path.abspath(_decode_proc_mount_path(parts[1])))
    except OSError:
        pass
    return targets


def _is_bind_mounted(target: Path, *, proc_targets: set[str] | None = None) -> bool:
    """Detect whether `target` itself is an active mountpoint (Optane Engram file bind mount)."""
    abs_target = os.path.abspath(str(target))
    mounts = _read_proc_mount_targets() if proc_targets is None else proc_targets
    if abs_target in mounts:
        return True
    if target.exists() and os.path.ismount(abs_target):
        return True
    if target.exists() and shutil.which("findmnt"):
        try:
            proc = subprocess.run(
                ["findmnt", "-rn", "-T", abs_target, "-o", "TARGET"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                for ln in proc.stdout.splitlines():
                    if os.path.abspath(ln.strip()) == abs_target:
                        return True
        except OSError:
            pass
    return False


def _find_active_mounts_under(export_path: Path) -> list[Path]:
    """Return all active bind mounts at or under `export_path` (deepest paths first)."""
    abs_root = os.path.abspath(str(export_path))
    prefix = abs_root.rstrip(os.sep) + os.sep
    proc_targets = _read_proc_mount_targets()
    found: set[str] = {
        mp for mp in proc_targets if mp == abs_root or mp.startswith(prefix)
    }
    for rel in _ENGRAM_REL_TARGETS:
        cand = export_path / rel
        if _is_bind_mounted(cand, proc_targets=proc_targets):
            found.add(os.path.abspath(str(cand)))
    return [Path(p) for p in sorted(found, key=lambda s: (-len(s), s))]


def unmount_core_bind_mounts(export_path: Path) -> list[Path]:
    """Unmount and verify any active Optane Engram bind mounts under `export_path` (Redline #4)."""
    export_path = Path(export_path)
    if not export_path.exists():
        return []
    active = _find_active_mounts_under(export_path)
    unmounted: list[Path] = []
    for mp in active:
        proc = subprocess.run(
            ["sudo", "-n", "umount", str(mp)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"Redline #4 guard: failed to unmount active bind mount {mp} under {export_path} "
                f"(rc={proc.returncode}): {err}"
            )
        if _is_bind_mounted(mp):
            raise RuntimeError(
                f"Redline #4 guard: bind mount {mp} under {export_path} is still mounted after sudo -n umount"
            )
        unmounted.append(mp)
    remaining = _find_active_mounts_under(export_path)
    if remaining:
        raise RuntimeError(
            f"Redline #4 guard: active bind mounts remain under {export_path}: {[str(p) for p in remaining]}"
        )
    return unmounted


def safe_remove_core_dir(export_path: Path | str) -> None:
    """Safely unmount and verify all Optane Engram bind mounts BEFORE removing `export_path` (Redline #4)."""
    target = Path(export_path)
    if not target.exists() and not target.is_symlink():
        return
    unmount_core_bind_mounts(target)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("spike", "full"), default="spike")
    ap.add_argument("--model", default="/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--weight-overlay", default=None, help="Optional safetensors overlay file overriding matching checkpoint tensors (e.g. 38 Uncensored wo_b weights)")
    ap.add_argument("--hot-slots", type=int, default=None)
    ap.add_argument("--elastic-hot-slots", type=int, default=0, help="Read-only DDR5-backed elastic GPU hot slots/layer aliasing Stage-DMA + Layer-Major workspace (0 extra VRAM)")
    ap.add_argument("--hot-profile", default="/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017/xtier-seed.json")
    ap.add_argument("--weighted-knapsack", action="store_true", help="Allocate variable per-layer hot slots via knapsack.layer_weights")
    ap.add_argument("--host-mode", choices=("stub", "mailbox"), default="stub")
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--kv-pages", type=int, default=None)
    ap.add_argument("--max-active", type=int, default=None)
    ap.add_argument("--dspark", action="store_true", default=None)
    ap.add_argument("--no-dspark", dest="dspark", action="store_false")
    ap.add_argument("--draft-tokens", type=int, default=7, help="DSpark speculative draft tokens per round (default 7; A/B 5 vs 7)")
    ap.add_argument("--graph-budget", type=int, default=64, help="Max packed speculative CUDA graph budget (default 64, matching upstream)")
    ap.add_argument("--served-name", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--export-dir", default="/data/fast/nvme1/xflare-env/cores/t06a-spike")
    ap.add_argument("--report-out", default="/data/fast/workspaces/xflare/bench/results/t06a-sm120-tp1-20261205.json")
    ap.add_argument("--autotune-effort", choices=("off", "default"), default="off")
    ap.add_argument("--headroom-mib", type=int, default=512, help="Tuning VRAM headroom in MiB (512 MiB for TP1; _TUNING_GROWTH_BYTES=1 GiB is added on top)")
    ap.add_argument("--draft-head-quant", choices=("none", "nvfp4", "mxfp8"), default="none")
    ap.add_argument("--markov-head-quant", choices=("none", "nvfp4", "fp8"), default="none")
    ap.add_argument("--native-dense", action="store_true", help="Enable SM120 native FP8/MXFP8 dense activations")
    ap.add_argument("--mla-compute-mode", choices=("bf16", "auto"), default="bf16")
    ap.add_argument("--stage-prefill", action="store_true", help="Enable Phase 3 double-buffered GPU PCIe 5.0 H2D cold-expert streaming for T>=1024 prefill")
    ap.add_argument("--stage-tile-experts", type=int, default=32, help="Experts per double-buffered Stage-DMA tile (32=1.12 GiB arena; 16=0.56 GiB arena, saves 574 MiB VRAM)")
    ap.add_argument("--stage-min-tokens", type=int, default=8192, help="Min tokens to engage Stage-DMA (default 4096: 512..2048 use ABI v10.4 single-shot batched CPU, >=4096 keeps Layer-Major Stage-DMA)")
    ap.add_argument("--extra-mid-buckets", default="1536", help="Comma-separated extra mid-size prefill buckets (default '1536', empty string disables)")
    ap.add_argument("--stage-ring-bufs", type=int, default=2, help="Number of contiguous GPU Stage-DMA ring buffers (2=1.12 GiB double-buf, 3=1.68 GiB ring3 inter-layer prefetch)")
    ap.add_argument("--max-moe-chunk", type=int, default=16384, help="Max tokens per Stage-DMA MoE sub-chunk (16384 default; 8192 saves ~144-416 MiB scratch VRAM)")
    ap.add_argument("--no-stage-dma", action="store_true", help="Disable ABI v6 direct Hardware Copy Engine DMA (fallback to legacy Mapped-Host slab)")
    ap.add_argument("--layer-major-prefill", action="store_true", help="Enable Phase 3.6 Option C Layer-Major superblock prefill for T>lm_sub_chunk (4K..64K)")
    ap.add_argument("--lm-sub-chunk", type=int, default=4096, help="Layer-Major Attention/mHC sub-chunk size (default 4096; 2048 halves graph_pool by ~1 GiB)")
    ap.add_argument("--mtp-only", action="store_true", help="Skip duplicate -no-mtp graphs (saves ~1.5 GiB CUDA Graph driver VRAM + 2x faster capture)")
    ap.add_argument("--dynamic-hot-swap", action="store_true", help="Enable Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swapping")
    ap.add_argument("--cpushare-prefill", action="store_true", help="Enable v2.3 zero-VRAM cooperative Prefill CPU-Share (offload last 2 cold tiles to 64 EPYC cores)")
    ap.add_argument("--context-recall", action="store_true", help="Enable 100%% lossless GPU Context Recall (auto selects v4 for TP1 c=1, v3 for c>=2)")
    ap.add_argument("--recall-tier", choices=("auto", "v3", "v4"), default="auto", help="Context Recall tier: auto (v4 if TP1 && max_active==1 else v3), v3, or v4 (Fail-Closed)")
    ap.add_argument("--vision", action="store_true", help="Enable native DeepSeek-V4.1 multimodal Vision encoder (ViT + aligner + image placeholder tokens)")
    ap.add_argument("--image-concurrency", type=int, default=None, help="Max concurrent in-flight image requests (default None -> min(4, max_active))")
    ap.add_argument("--prompt-logprobs", action="store_true", help="Capture scored_prefill graphs for exact prompt token NLL/PPL & top-k logprobs evaluation")
    ap.add_argument("--snapshot-budget-mib", type=int, default=4096, help="Continuation snapshot pool budget in MiB (default 4096; v2.2 Core-A uses 256)")
    ap.add_argument("--reserve-mib", type=int, default=1024, help="Exported server reserve_bytes in MiB (default 1024; v2.2 Core-A uses 512)")
    ap.add_argument("--kernel-cache-dir", default=None, help="Ignition compiled kernel-cache directory (recommended on 9100 PRO cold1)")
    ap.add_argument("--staging-dir", default="/data/fast/nvme1/xflare-env/export-staging", help="Temporary export staging directory (recommended on 9100 PRO cold4)")
    ap.add_argument("--core-cache-dir", default="/data/fast/nvme1/xflare-env/core-cache", help="Ignition content-addressed core-cache directory (recommended on 9100 PRO cold3)")
    ap.add_argument("--skip-export", action="store_true", help="Only run prepare_rank_tp1 + memory_report")
    args = ap.parse_args()

    import torch
    from ignition.cli.config import Configuration
    from ignition.development import publisher as dev_publisher
    from ignition.parameters import PromptLogprobsParameters, SpeculationParameters
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.model_core import export_core
    from ignition.preparation.module_images import ModuleImages
    from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
    from xflare_recipes.common import write_hot_init_manifest
    from xflare_recipes.deepseek41 import XFlareTP1Config, prepare_rank_tp1
    from xflare_recipes.storage import XFlareCoreStorage

    if not args.skip_export:
        pre_export_path = Path(args.export_dir)
        if pre_export_path.exists():
            # Pre-check & unmount any Optane Engram bind mounts BEFORE spending ~15 min preparing!
            unmounted = unmount_core_bind_mounts(pre_export_path)
            if unmounted:
                print(
                    f"[T0.6a] Pre-flight unmounted {len(unmounted)} active bind mount(s) under {pre_export_path}",
                    flush=True,
                )

    is_spike = args.mode == "spike"
    hot_slots = args.hot_slots if args.hot_slots is not None else (8 if is_spike else 60)
    context = args.context if args.context is not None else (4096 if is_spike else 524288)
    prefill_chunk = args.prefill_chunk if args.prefill_chunk is not None else (512 if is_spike else 4096)
    max_active = args.max_active if args.max_active is not None else (1 if is_spike else 4)
    use_dspark = args.dspark if args.dspark is not None else (not is_spike)

    env_root = Path(os.environ.get("XFLARE_ENV_ROOT", "/data/fast/nvme1/xflare-env"))
    kernel_cache = Path(args.kernel_cache_dir) if args.kernel_cache_dir else (env_root / "kernel-cache")
    core_cache = Path(args.core_cache_dir)
    staging_dir = Path(args.staging_dir)
    for d in (kernel_cache, core_cache, staging_dir):
        d.mkdir(parents=True, exist_ok=True)

    spec = (
        SpeculationParameters(
            draft_tokens=int(args.draft_tokens),
            max_draft_tokens=int(args.draft_tokens),
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=int(args.graph_budget),
            mtp_only=bool(args.mtp_only or args.layer_major_prefill),
        )
        if use_dspark
        else None
    )
    draft_q = replace(
        RECIPE.parameters.draft_quantization,
        draft_head_quantization=None if args.draft_head_quant == "none" else args.draft_head_quant,
        markov_head_quantization=None if args.markov_head_quant == "none" else args.markov_head_quant,
    )
    params = replace(
        RECIPE.parameters,
        max_concurrency=max_active,
        prefill_chunk=prefill_chunk,
        speculation=spec,
        vision=(
            replace(RECIPE.parameters.vision, image_concurrency=args.image_concurrency)
            if args.vision
            else None
        ),
        prompt_logprobs=PromptLogprobsParameters(enabled=True) if args.prompt_logprobs else None,
        compile_workers=16,
        autotune_effort=args.autotune_effort,
        draft_quantization=draft_q,
        native_dense_activations=replace(RECIPE.parameters.native_dense_activations, enabled=args.native_dense),
        mla_compute_mode=args.mla_compute_mode,
    )
    cfg = XFlareTP1Config(
        parameters=params,
        devices=(0,),
        context=context,
        minimum_pages=8,
        kv_pages=args.kv_pages,
        kernel_cache=kernel_cache,
        retain_graphs=not args.skip_export,
        hot_slots=hot_slots,
        elastic_hot_slots=max(0, int(args.elastic_hot_slots)),
        weight_overlay_path=args.weight_overlay,
        hot_profile_path=args.hot_profile if Path(args.hot_profile).is_file() else None,
        weighted_knapsack=args.weighted_knapsack,
        host_mode=args.host_mode,
        stage_prefill=args.stage_prefill,
        stage_dma=not args.no_stage_dma,
        stage_tile_experts=int(args.stage_tile_experts),
        stage_min_tokens=int(args.stage_min_tokens),
        stage_ring_bufs=int(args.stage_ring_bufs),
        max_moe_chunk_tokens=int(args.max_moe_chunk),
        layer_major_prefill=args.layer_major_prefill,
        lm_sub_chunk=args.lm_sub_chunk,
        extra_mid_buckets=tuple(int(x.strip()) for x in str(args.extra_mid_buckets).split(",") if x.strip()),
        dynamic_hot_swap=args.dynamic_hot_swap,
        cpushare_prefill=args.cpushare_prefill,
        context_recall=args.context_recall,
        recall_tier=args.recall_tier,
        snapshot_budget_bytes=args.snapshot_budget_mib << 20,
        headroom_bytes=args.headroom_mib << 20,
        include_vision=bool(args.vision),
    )

    t0 = time.monotonic()
    print(
        f"[T0.6a] Starting SM120 TP1 prepare: mode={args.mode}, hot_slots={hot_slots} (+{args.elastic_hot_slots} elastic), "
        f"context={context}, prefill_chunk={prefill_chunk}, max_active={max_active}, dspark={use_dspark}(d={args.draft_tokens}), "
        f"draft_q={args.draft_head_quant}/{args.markov_head_quant}, overlay={args.weight_overlay}",
        flush=True,
    )

    def progress(msg):
        print(f"  [{time.monotonic() - t0:6.1f}s] {msg}", flush=True)

    from ignition.preparation.source_identity import current_source_roots, source_roots
    xflare_py_root = Path(__file__).resolve().parents[1] / "python" / "xflare_recipes"
    xflare_csrc_root = Path(__file__).resolve().parents[1] / "csrc" / "hybrid_moe"
    extra_roots = list(current_source_roots())
    extra_roots.append(("xflare_recipes", xflare_py_root))
    if xflare_csrc_root.is_dir():
        extra_roots.append(("xflare_csrc", xflare_csrc_root))

    recorder = ModuleImages()
    torch.cuda.set_device(0)
    storage = XFlareCoreStorage(world=1, local_ranks=1)
    with source_roots(extra_roots):
        with recorder:
            with storage:
                prepared = prepare_rank_tp1(args.model, cfg, progress=progress, core_storage=storage)

    prep_s = round(time.monotonic() - t0, 2)
    report = dict(prepared.memory_report)
    report["prepare_elapsed_s"] = prep_s
    print(f"\n[T0.6a] PREPARE_OK in {prep_s}s!", flush=True)
    for k in (
        "weights_bytes", "kv_bytes", "continuation_bytes", "operator_scratch_bytes",
        "completion_output_bytes", "mapped_host_bytes", "allocated_bytes", "reserved_bytes",
        "free_device_bytes", "total_device_bytes", "graphs", "pages", "page_bytes",
    ):
        v = report.get(k)
        if isinstance(v, int) and k.endswith("_bytes"):
            print(f"  {k:26s} = {v / (1 << 30):7.3f} GiB ({v:,} B)", flush=True)
        else:
            print(f"  {k:26s} = {v}", flush=True)

    export_info = None
    if not args.skip_export:
        t_exp = time.monotonic()
        export_path = Path(args.export_dir)
        if export_path.exists() or export_path.is_symlink():
            safe_remove_core_dir(export_path)
        configuration = Configuration.load(None)
        pub = dev_publisher(configuration)
        options = {
            "model_id": Path(args.model).name,
            "served_names": [args.served_name],
            "reserve_bytes": args.reserve_mib << 20,
            "queue_capacity": 4 * max_active,
            "frontend_workers": max_active,
            "max_body_bytes": 64 << 20,
            "context_hint": "XFlare SM120 TP1",
            "capacity_hint": "XFlare SM120 TP1",
        }
        hot_ids_export = getattr(prepared, "xflare_hot_ids", None)
        cold_order_export = getattr(prepared, "xflare_cold_rank_order", None)
        eff_elas_export = int(report.get("elastic_hot_slots", 0) or 0)
        with export_options(core_cache, kernel_cache=kernel_cache):
            with prepared:
                res = export_core(
                    prepared,
                    recorder,
                    storage,
                    export_path,
                    options=options,
                    publisher=pub,
                    progress=progress,
                    staging=staging_dir,
                    form="directory",
                )
        hot_manifest_p = None
        if hot_ids_export is not None:
            hot_manifest_p = write_hot_init_manifest(
                export_path,
                hot_ids_export,
                model_name=args.served_name,
                layer_formats=["mxfp4"] * len(hot_ids_export),
                elastic_hot_slots=eff_elas_export,
                hot_slots=hot_slots,
                cold_rank_order=cold_order_export,
                cpushare_prefill=bool(args.cpushare_prefill),
                stage_tile_experts=int(args.stage_tile_experts),
                stage_min_tokens=int(args.stage_min_tokens),
                recall_tier=getattr(prepared, "xflare_recall_tier", None) or "v3",
            )
        exp_s = round(time.monotonic() - t_exp, 2)
        export_info = {
            "path": str(export_path),
            "entry_path": str(getattr(res, "entry_path", export_path)),
            "hot_init_manifest": str(hot_manifest_p) if hot_manifest_p is not None else None,
            "elapsed_s": exp_s,
            "result": str(res),
        }
        print(f"[T0.6a] EXPORT_OK in {exp_s}s -> {export_path} ({export_info['entry_path']})", flush=True)
    else:
        prepared.close()
        for region in storage.host_regions:
            region.close()

    out_payload = {"mode": args.mode, "memory_report": report, "export": export_info, "status": "PASS"}
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"[T0.6a] Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
