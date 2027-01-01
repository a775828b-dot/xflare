#!/usr/bin/env python3
"""Export a single-GPU SM120 TP1 GLM-5.4-NVFP4 (`GlmLoopForConditionalGeneration`) Core via Ignition.

Strictly splits build caches across all 4 Samsung 9100 PRO NVMe drives (`cold1..cold4`):
  - cold1: `--kernel-cache-dir` (+ TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR)
  - cold2: `--export-dir`
  - cold3: `--core-cache-dir`
  - cold4: `--staging-dir` (+ TMPDIR)
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
from hyperflare_recipes.recipes.glm54.recipe import RECIPE
from ignition.cli.config import Configuration
from ignition.development import publisher as dev_publisher
from ignition.parameters import PromptLogprobsParameters, SpeculationParameters
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from xflare_recipes.glm54 import (
    XFlareGlm54TP1Config,
    prepare_rank_tp1,
    write_glm54_hot_init_manifest,
)
from xflare_recipes.storage import XFlareCoreStorage as CoreStorage


def main() -> int:
    ap = argparse.ArgumentParser(description="Export SM120 TP1 GLM-5.4-NVFP4 Core for XFlare")
    ap.add_argument("--model", default="/data/fast/cold1/models/GLM-5.4-NVFP4")
    ap.add_argument("--hot-slots", type=int, default=12)
    ap.add_argument("--min-per-layer", type=int, default=None)
    ap.add_argument("--hot-profile", default=None)
    ap.add_argument("--weighted-knapsack", action="store_true")
    ap.add_argument("--loop-layer-weight", type=float, default=2.0)
    ap.add_argument("--mtp-weight", type=float, default=2.5)
    ap.add_argument("--host-mode", choices=("stub", "mailbox"), default="mailbox")
    ap.add_argument("--context", type=int, default=524288)
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--max-active", type=int, default=1)
    ap.add_argument("--mtp", action="store_true", default=True)
    ap.add_argument("--no-mtp", dest="mtp", action="store_false")
    ap.add_argument("--max-draft-tokens", type=int, default=3)
    ap.add_argument("--mtp-only", action="store_true")
    ap.add_argument("--draft-head-quant", choices=("nvfp4", "mxfp8", "bf16"), default="mxfp8")
    ap.add_argument("--draft-proj-quant", choices=("nvfp4", "mxfp8", "bf16"), default="nvfp4")
    ap.add_argument("--draft-expert-quant", choices=("nvfp4_w4a16", "bf16"), default="nvfp4_w4a16")
    ap.add_argument("--dflash2-checkpoint", default=None)
    ap.add_argument("--vision", action="store_true", default=True)
    ap.add_argument("--no-vision", dest="vision", action="store_false")
    ap.add_argument("--image-concurrency", type=int, default=2)
    ap.add_argument("--online-mxfp8", action="store_true", default=True)
    ap.add_argument("--no-online-mxfp8", dest="online_mxfp8", action="store_false")
    ap.add_argument("--host-embedding", action="store_true", default=True)
    ap.add_argument("--no-host-embedding", dest="host_embedding", action="store_false")
    ap.add_argument("--stream-overlap", action="store_true", default=True)
    ap.add_argument("--no-stream-overlap", dest="stream_overlap", action="store_false")
    ap.add_argument("--nvfp4-kv", action="store_true", help="Enable Stage 2a 368 B NVFP4 MLA KV + FP8 RoPE")
    ap.add_argument("--stage-prefill", action="store_true")
    ap.add_argument("--no-stage-dma", action="store_true")
    ap.add_argument("--stage-a4-token", action="store_true")
    ap.add_argument("--stage-min-tokens", type=int, default=8192, help="Min tokens to engage full Stage-DMA (default: 8192)")
    ap.add_argument("--max-moe-chunk-tokens", type=int, default=8192)
    ap.add_argument("--layer-major-prefill", action="store_true",
                    help="Enable Layer-Major superblock prefill (M_sub attention + single-pass Stage-DMA MoE up to 64K)")
    ap.add_argument("--lm-sub-chunk", type=int, default=4096)
    ap.add_argument("--compile-workers", type=int, default=0, help="Override TorchInductor compile workers (0=auto: 3 for layer-major else 16)")
    ap.add_argument("--dynamic-hot-swap", action="store_true")
    ap.add_argument("--cpushare-prefill", action="store_true")
    ap.add_argument("--context-recall", action="store_true")
    ap.add_argument("--recall-tier", choices=("auto", "v4", "v3"), default="auto")
    ap.add_argument("--prompt-logprobs", action="store_true")
    ap.add_argument("--autotune-effort", choices=("off", "default"), default="off")
    ap.add_argument("--snapshot-budget-mib", type=int, default=384)
    ap.add_argument("--max-state-rows", type=int, default=12)
    ap.add_argument("--headroom-mib", type=int, default=512)
    ap.add_argument("--reserve-mib", type=int, default=512)
    ap.add_argument("--kernel-cache-dir", default="/data/fast/cold1/xflare-build-cache/kernel-cache")
    ap.add_argument("--export-dir", default="/data/fast/cold2/xflare-build-cache/glm54-export")
    ap.add_argument("--core-cache-dir", default="/data/fast/cold3/xflare-build-cache/core-cache")
    ap.add_argument("--staging-dir", default="/data/fast/cold4/xflare-build-cache/staging-glm54")
    ap.add_argument("--report-out", default="/data/fast/cold4/xflare-build-cache/glm54-export-report.json")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    kernel_cache = Path(args.kernel_cache_dir)
    core_cache = Path(args.core_cache_dir)
    staging_dir = Path(args.staging_dir)
    for d in (kernel_cache, core_cache, staging_dir):
        d.mkdir(parents=True, exist_ok=True)

    use_spec = bool(args.mtp or args.dflash2_checkpoint)
    spec = (
        SpeculationParameters(
            draft_tokens=args.max_draft_tokens,
            max_draft_tokens=args.max_draft_tokens,
            token_capacity=max(16, args.max_active * (args.max_draft_tokens + 1)),
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=32,
            mtp_only=bool(args.mtp_only or (args.mtp and args.layer_major_prefill)),
        )
        if use_spec
        else None
    )
    draft_q = (
        replace(
            RECIPE.parameters.draft_quantization,
            draft_head_quantization=args.draft_head_quant,
        )
        if use_spec
        else RECIPE.parameters.draft_quantization.reset_speculation_fields()
    )
    eff_image_concurrency = max(1, min(int(args.image_concurrency), int(args.max_active)))
    vision_params = (
        replace(RECIPE.parameters.vision, image_concurrency=eff_image_concurrency)
        if args.vision
        else None
    )
    params = replace(
        RECIPE.parameters,
        max_concurrency=args.max_active,
        prefill_chunk=args.prefill_chunk,
        speculation=spec,
        vision=vision_params,
        prompt_logprobs=PromptLogprobsParameters(enabled=True) if args.prompt_logprobs else None,
        compile_workers=(int(args.compile_workers) if int(args.compile_workers) > 0 else (8 if args.layer_major_prefill else 16)),
        autotune_effort=args.autotune_effort,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=bool(args.online_mxfp8)),
        host_embedding=bool(args.host_embedding),
        compress_expert_scales=False,
        stream_overlap=replace(RECIPE.parameters.stream_overlap, enabled=bool(args.stream_overlap)),
        draft_quantization=draft_q,
        draft_expert_quantization=args.draft_expert_quant if use_spec else None,
        draft_projection_quantization=args.draft_proj_quant if use_spec else None,
    )
    cfg = XFlareGlm54TP1Config(
        parameters=params,
        devices=(0,),
        context=args.context,
        kernel_cache=kernel_cache,
        retain_graphs=not args.skip_export,
        snapshot_budget_bytes=args.snapshot_budget_mib << 20,
        headroom_bytes=args.headroom_mib << 20,
        hot_slots=args.hot_slots,
        min_per_layer=args.min_per_layer,
        hot_profile_path=args.hot_profile if (args.hot_profile and Path(args.hot_profile).is_file()) else None,
        weighted_knapsack=bool(args.weighted_knapsack),
        loop_layer_weight=float(args.loop_layer_weight),
        mtp_weight=float(args.mtp_weight),
        host_mode=args.host_mode,
        stage_prefill=bool(args.stage_prefill),
        stage_dma=not args.no_stage_dma,
        dynamic_hot_swap=bool(args.dynamic_hot_swap),
        cpushare_prefill=bool(args.cpushare_prefill),
        context_recall=bool(args.context_recall),
        recall_tier=args.recall_tier,
        nvfp4_kv=bool(args.nvfp4_kv),
        max_state_rows=args.max_state_rows,
        dflash2_checkpoint=args.dflash2_checkpoint,
        stage_a4_token=bool(args.stage_a4_token),
        max_moe_chunk_tokens=int(args.max_moe_chunk_tokens),
        stage_min_tokens=int(args.stage_min_tokens),
        layer_major_prefill=bool(args.layer_major_prefill),
        lm_sub_chunk=int(args.lm_sub_chunk),
    )

    t0 = time.monotonic()
    print(
        f"[export_glm54] Starting SM120 TP1 prepare: hot_slots={args.hot_slots} "
        f"context={args.context} prefill_chunk={args.prefill_chunk} max_active={args.max_active} "
        f"vision={args.vision}(c={eff_image_concurrency}) mtp={args.mtp}(d={args.max_draft_tokens},dflash2={bool(args.dflash2_checkpoint)}) "
        f"nvfp4_kv={args.nvfp4_kv} stage_prefill={args.stage_prefill} layer_major={args.layer_major_prefill}(sub={args.lm_sub_chunk}) max_state_rows={args.max_state_rows}",
        flush=True,
    )

    def progress(msg: str) -> None:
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
    storage = CoreStorage(world=1, local_ranks=1)
    with source_roots(extra_roots):
        with recorder:
            with storage:
                prepared = prepare_rank_tp1(args.model, cfg, progress=progress, core_storage=storage)

    prep_s = round(time.monotonic() - t0, 2)
    report = dict(prepared.memory_report)
    report["prepare_elapsed_s"] = prep_s
    print(f"\n[export_glm54] PREPARE_OK in {prep_s}s!", flush=True)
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
        if export_path.exists():
            shutil.rmtree(export_path)
        configuration = Configuration.load(None)
        pub = dev_publisher(configuration)
        options = {
            "model_id": Path(args.model).name,
            "served_names": ["GLM-5.4", "GLM-5.4-NVFP4", "XFLARE-GLM54-NVFP4-VL"],
            "reserve_bytes": args.reserve_mib << 20,
            "queue_capacity": max(4, 4 * args.max_active),
            "frontend_workers": max(1, args.max_active),
            "max_body_bytes": 128 << 20,
            "context_hint": "XFlare GLM-5.4 SM120 TP1",
            "capacity_hint": "XFlare GLM-5.4 SM120 TP1",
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
        hot_manifest_p = write_glm54_hot_init_manifest(
            export_path,
            prepared.xflare_hot_ids,
            model_name=Path(args.model).name,
            hot_slots=args.hot_slots,
            cold_rank_order=getattr(prepared, "xflare_cold_rank_order", None),
            stage_min_tokens=int(args.stage_min_tokens),
            recall_tier=getattr(prepared, "xflare_recall_tier", "v3"),
        )
        exp_s = round(time.monotonic() - t_exp, 2)
        export_info = {
            "path": str(export_path),
            "entry_path": str(getattr(res, "entry_path", export_path)),
            "hot_init_manifest": str(hot_manifest_p),
            "elapsed_s": exp_s,
            "result": str(res),
        }
        print(f"[export_glm54] EXPORT_OK in {exp_s}s -> {export_path}", flush=True)
    else:
        prepared.close()
        for region in storage.host_regions:
            region.close()

    out_payload = {"memory_report": report, "export": export_info, "status": "PASS"}
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"[export_glm54] Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
