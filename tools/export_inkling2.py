#!/usr/bin/env python3
"""Export a single-GPU SM120 TP1 `Inkling-2-Small` Ignition Core for XFlare (`Stage 3.2 / 3.3`).

Supports:
- `--hot-slots 0` (`S=0` all-CPU correctness gate, skips reading 350 GiB routed experts during export)
- `--hot-slots 48` (production hybrid GPU-hot + 8-NUMA CPU + 4x9100 PRO `io_uring` cold tail)
- `--vision --image-concurrency 2` (native 23-layer ViT + padded-grid TMLv0 multimodal)
- `--dspark` (5-layer DSpark MTP `mtp.safetensors`, `draft_tokens=7`, verification widths `1..8`)
- `--context-recall` (lossless GPU Context Recall v3 on `PreparedParallelDraftRound`)
- `--stage-prefill --layer-major-prefill` (Stage 2b 64K full-stack block-residual Layer-Major runner)
- `--prompt-logprobs` (softcapped `scored_prefill` graphs for exact `6x4096` PPL evaluation)
- Automatically writes `<export_dir>/xflare_hot_init.json` for `xflare-serve --vram-exclusive`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
from hyperflare_recipes.parameters import DraftQuantizationParameters
from hyperflare_recipes.recipes.inkling2.recipe import RECIPE
from ignition.cli.config import Configuration
from ignition.development import publisher as dev_publisher
from ignition.parameters import PromptLogprobsParameters, SpeculationParameters, VisionParameters
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages

from xflare_recipes.common import write_hot_init_manifest
from xflare_recipes.inkling2 import XFlareInklingTP1Config, prepare_inkling2_tp1
from xflare_recipes.storage import XFlareCoreStorage


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/fast/cold1/models/Inkling-2-Small")
    ap.add_argument("--hot-slots", type=int, default=32)
    ap.add_argument("--elastic-hot-slots", type=int, default=13)
    ap.add_argument("--hot-profile", default="/data/fast/cold1/models/Inkling-2-Small/xtier-seed.json")
    ap.add_argument("--weighted-knapsack", action="store_true")
    ap.add_argument("--host-mode", choices=("stub", "mailbox"), default="mailbox")
    ap.add_argument("--context", type=int, default=546816)
    ap.add_argument("--prefill-chunk", type=int, default=67584)
    ap.add_argument("--kv-pages", type=int, default=1024, help="Initial GPU KV pages (1024 x 128 = 131,072 tok = 2.50 GiB)")
    ap.add_argument("--max-active", type=int, default=4)
    ap.add_argument("--decoder-layers", type=int, default=None)
    ap.add_argument("--dspark", action="store_true", default=False)
    ap.add_argument("--draft-tokens", type=int, default=7)
    ap.add_argument("--spec-token-capacity", type=int, default=64)
    ap.add_argument("--spec-graph-budget", type=int, default=32)
    ap.add_argument("--mtp-only", action="store_true", default=True)
    ap.add_argument("--include-no-mtp", dest="mtp_only", action="store_false")
    ap.add_argument("--draft-head-quant", choices=("none", "nvfp4", "mxfp8"), default="none")
    ap.add_argument("--markov-head-quant", choices=("none", "nvfp4", "mxfp8"), default="none")
    ap.add_argument("--draft-mlp-quant", choices=("none", "nvfp4", "mxfp8"), default="none")
    ap.add_argument("--vision", action="store_true", default=False)
    ap.add_argument("--image-concurrency", type=int, default=2)
    ap.add_argument("--max-vision-patches", type=int, default=16384)
    ap.add_argument("--stage-prefill", action="store_true", default=False)
    ap.add_argument("--no-stage-dma", action="store_true", default=False)
    ap.add_argument("--layer-major-prefill", action="store_true", default=False)
    ap.add_argument("--dynamic-hot-swap", action="store_true", default=False)
    ap.add_argument("--context-recall", action="store_true", default=False)
    ap.add_argument("--prompt-logprobs", action="store_true", default=False)
    ap.add_argument("--compile-forwards", action="store_true", default=True)
    ap.add_argument("--no-compile-forwards", dest="compile_forwards", action="store_false")
    ap.add_argument("--autotune-effort", choices=("off", "default"), default="default")
    ap.add_argument("--snapshot-budget-mib", type=int, default=256)
    ap.add_argument("--headroom-mib", type=int, default=512)
    ap.add_argument("--reserve-mib", type=int, default=512)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--report-out", required=True)
    ap.add_argument("--staging-dir", default="/data/fast/nvme1/xflare-env/export-staging")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    env_root = Path("/data/fast/nvme1/xflare-env")
    kernel_cache = env_root / "kernel-cache"
    core_cache = env_root / "core-cache"
    staging_dir = Path(args.staging_dir)
    for d in (kernel_cache, core_cache, staging_dir):
        d.mkdir(parents=True, exist_ok=True)

    spec = (
        SpeculationParameters(
            draft_tokens=args.draft_tokens,
            max_draft_tokens=args.draft_tokens,
            token_capacity=args.spec_token_capacity,
            packed_verification=True,
            graph_budget=args.spec_graph_budget,
            mtp_only=bool(args.mtp_only),
        )
        if args.dspark
        else None
    )
    vis_params = (
        VisionParameters(separable_encoder=True, image_concurrency=args.image_concurrency)
        if args.vision
        else VisionParameters(separable_encoder=True, language_model_only=True)
    )
    draft_q = None
    if args.dspark and (args.draft_head_quant != "none" or args.markov_head_quant != "none"):
        draft_q = DraftQuantizationParameters(
            draft_head_choices=("nvfp4", "mxfp8"),
            markov_head_choices=("nvfp4", "mxfp8"),
            draft_head_quantization=None if args.draft_head_quant == "none" else args.draft_head_quant,
            markov_head_quantization=None if args.markov_head_quant == "none" else args.markov_head_quant,
        )
    params = replace(
        RECIPE.parameters,
        max_concurrency=args.max_active,
        prefill_chunk=args.prefill_chunk,
        speculation=spec,
        draft_quantization=draft_q,
        vision=vis_params,
        prompt_logprobs=PromptLogprobsParameters(enabled=True) if args.prompt_logprobs else None,
        compile_workers=16,
        compiled_forwards=bool(args.compile_forwards),
        autotune_effort=args.autotune_effort,
    )
    cfg = XFlareInklingTP1Config(
        parameters=params,
        devices=(0,),
        context=args.context,
        kv_pages=args.kv_pages,
        decoder_layers=args.decoder_layers,
        kernel_cache=kernel_cache,
        retain_graphs=not args.skip_export,
        hot_slots=args.hot_slots,
        elastic_hot_slots=args.elastic_hot_slots,
        hot_profile_path=args.hot_profile if Path(args.hot_profile).is_file() else None,
        weighted_knapsack=args.weighted_knapsack,
        host_mode=args.host_mode,
        stage_prefill=args.stage_prefill,
        stage_dma=not args.no_stage_dma,
        layer_major_prefill=args.layer_major_prefill,
        dynamic_hot_swap=args.dynamic_hot_swap,
        context_recall=args.context_recall,
        max_vision_patches=args.max_vision_patches,
        draft_mlp_quantization=None if (not args.dspark or args.draft_mlp_quant == "none") else args.draft_mlp_quant,
        snapshot_budget_bytes=args.snapshot_budget_mib << 20,
        headroom_bytes=args.headroom_mib << 20,
    )

    t0 = time.monotonic()
    print(
        f"[Inkling2-TP1] Starting prepare: hot_slots={args.hot_slots} (+{args.elastic_hot_slots} elastic), "
        f"context={args.context}, "
        f"prefill_chunk={args.prefill_chunk}, kv_pages={args.kv_pages}, max_active={args.max_active}, "
        f"dspark={args.dspark}, vision={args.vision} (img_conc={args.image_concurrency}), "
        f"stage={args.stage_prefill}, layer_major={args.layer_major_prefill}, recall={args.context_recall}, "
        f"prompt_logprobs={args.prompt_logprobs}",
        flush=True,
    )

    def progress(msg: str) -> None:
        print(f"  [{time.monotonic() - t0:6.1f}s] {msg}", flush=True)

    recorder = ModuleImages()
    torch.cuda.set_device(0)
    storage = XFlareCoreStorage(world=1, local_ranks=1)
    with recorder:
        with storage:
            prepared, hot_ids, layer_fmts = prepare_inkling2_tp1(
                args.model, cfg, progress=progress, core_storage=storage
            )

    prep_s = round(time.monotonic() - t0, 2)
    report = dict(prepared.memory_report)
    report["prepare_elapsed_s"] = prep_s
    print(f"\n[Inkling2-TP1] PREPARE_OK in {prep_s}s! (graphs={report.get('graphs')})", flush=True)
    for k in (
        "weights_bytes",
        "kv_bytes",
        "continuation_bytes",
        "operator_scratch_bytes",
        "mapped_host_bytes",
        "recall_bytes",
        "allocated_tensor_bytes",
        "reserved_tensor_bytes",
        "free_device_bytes",
        "total_device_bytes",
        "graphs",
        "pages",
        "page_bytes",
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
        if export_path.exists():
            shutil.rmtree(export_path)
        configuration = Configuration.load(None)
        pub = dev_publisher(configuration)
        options = {
            "model_id": "Inkling-2-Small",
            "served_names": ["Inkling-2-Small"],
            "reserve_bytes": args.reserve_mib << 20,
            "queue_capacity": 4 * args.max_active,
            "frontend_workers": args.max_active,
            "max_body_bytes": 64 << 20,
            "context_hint": "XFlare SM120 TP1 Inkling-2-Small",
            "capacity_hint": "XFlare SM120 TP1 Inkling-2-Small",
        }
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
        eff_elas = (
            max(0, int(args.elastic_hot_slots))
            if (args.hot_slots > 0 and args.dynamic_hot_swap and args.host_mode == "mailbox")
            else 0
        )
        hot_manifest_p = write_hot_init_manifest(
            export_path,
            hot_ids,
            model_name="Inkling-2-Small",
            layer_formats=layer_fmts,
            elastic_hot_slots=eff_elas,
            hot_slots=args.hot_slots,
            cold_rank_order=getattr(prepared, "xflare_cold_rank_order", None),
        )
        exp_s = round(time.monotonic() - t_exp, 2)
        export_info = {
            "path": str(export_path),
            "entry_path": str(getattr(res, "entry_path", export_path)),
            "hot_init_manifest": str(hot_manifest_p),
            "elapsed_s": exp_s,
            "result": str(res),
        }
        print(f"[Inkling2-TP1] EXPORT_OK in {exp_s}s -> {export_path}", flush=True)
    else:
        prepared.close()
        for region in storage.host_regions:
            region.close()

    out_payload = {"memory_report": report, "export": export_info, "status": "PASS"}
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2, default=str) + "\n")
    print(f"[Inkling2-TP1] Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
