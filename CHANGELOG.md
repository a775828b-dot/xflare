# Changelog

All notable changes to **XFlare** are documented in this file.

## [v0.9.0] - 2026-12-30

### Highlights — GLM-5.4-NVFP4 24L Vision + 512K + DFlash2 + Concurrent Hybrid Split Prefill + PR #6 & PR #7
- **GLM-5.4-NVFP4 Full Multimodal & 512K Single-GPU Flagship (`python/xflare_recipes/glm54.py`, `tools/export_glm54_tp1.py`, `scripts/run-xflare-glm54.sh`)**:
  - Extended `xflare_pack_glm` (`crates/xflare-cpu/src/bin/xflare_pack_glm.rs`) to auto-detect `model.language_model.layers.` / `config["text_config"]` and stripe native NVFP4 weights into balanced 4-drive `XFW2` pools (`--native-nvfp4 --xfw-v2 --include-mtp --num-nodes 8`).
  - Zero-offset physical layer IDs (`3..77` routed, `78` MTP), `2.0×` dual-loop hot-slot weighting on `L26..53`, `368 B` NVFP4 KV cache 7-module atomic runtime hook (zero upstream edits to `hyperflare-recipes @ 2bbdfb3`), 29-stage `CompiledStage` Layer-Major prefill pipeline, `1.88 GiB` MXFP8 `DFlash2 (d=7)` speculative draft with `ContinuationPool(maximum_rows=12)` & Host UVA embedding (`0 B` GPU), and `81.01 MiB` Full-1M GPU SAM `Context Recall v4`.
  - Delivers **`581,248` (`567K`) pure-VRAM NVFP4 KV tokens + `12 GiB` Host-RAM L2 KV** (`59.4×` cold reload speedup, `99.91%` hit ratio, `0 B` swap), **`64K/256K/500K` NIAH `3/3` PASS** (`838.7 / 783.2 / 730.0 tok/s` cold prefill), `ΔNLL = +0.004524 <= 0.015` vs 656B baseline, `Quality+Tools 9/9`, `Copy 28/28`, `Vision 6/6`, and `PNG lvl1->lvl9 100%` KV hit.
- **Concurrent Hybrid Split Prefill (`256..2048`), Zero-RFO AVX-512 Repack & `5/3 -> 8/0` Hardware-Disjoint Core Handoff**:
  - Dynamic per-bucket routing (`cur_tokens = source.shape[0]`) routes `T >= 4096` to full Layer-Major GPU `Stage-DMA` while splitting `T ∈ {256, 512, 1024, 2048}` concurrently across **GPU autonomous Stage-Ring (`hybrid_stage_ring_stream_start_pair_v9`) || CPU AVX-512 `BatchPrefillDma`**.
  - Added `pin_ram_slots` / `unpin_ram_slots` in `cold_tier.rs`, `disable_layer_ahead_repack` in `swap.rs`, zero-RFO 128-row-tile `_mm512_stream_si512` CUTLASS scale swizzle in `stage.rs` (`Stage-DMA` `49.8 -> 51.94 GB/s`, `3.3×` faster repack), and `TpRepackPool::new_numa_local_reversed` with `5/3 -> 8/0` physical-core handoff (`BatchPrefillDma` on `[0..4]` = `40` phys cores, `r0` on `[7,6,5]` = `24` phys cores while active, expanding immediately to all `64` phys cores `[7..0]` when idle).
  - Cuts GLM-5.4 incremental cached-prefix prefill TTFT by **`2.0×–3.0×`**: `256t: 4.18s`, `503t: 4.91s`, `732t: 6.14s` (vs `15.5s`), `1003t: 6.79s` (vs `20.2s`), `1513t: 9.62s` (vs `13.9s`), `1993t: 10.15s` (vs `14.2s`); 10-minute `real_agent_gate.py` `14/14` HTTP 200, `100.0%` prefix hit, `mid_band` P90 `20.97s -> 11.91s`, mean decode `21.6 tok/s` (peak `45.0 tok/s`).
  - Default `COLD_TAIL_PCT=8.5` (with `hostkv=12`) keeps host `MemAvailable >= 20 GiB > 16 GiB` `mem_guard` with `0 kB VmSwap` and `0 kB VmLck`.
- **Merged PR #6 (`fix/tp2-tp4-runtime-and-swap`, `58fcacad`)**:
  - Multi-GPU `TP2 / TP4` Stage-DMA deadlock & `store_stream_done` fixes, `TpRepackPool` rank-staggered spare-CPU selection (`pick_spare_cpus`), `BatchPrefillDma` & `adaptive_topk` TP1 gate (`tp_world_size <= 1`), `split_256` deterministic tie-breaking, and `DynamicHotSwapper` TP scaling.
- **Merged PR #7 (`fix/gateway-responses-messages-tool-compat`, `35aa028f`) + Community Standalone `xflare-gateway` Hardening**:
  - Added `ModelStreamProfile::Glm` / `GlmStreamFsm` (`<|tool_call|>` / `<tool_call>`), split-chunk lazy FSM engagement (`partial_suffix_len`), `[512k]` / `[1m]` model suffix stripping, `developer -> system` normalization, multimodal `/v1/responses` default `max_tokens=8192`.
  - Preserved all PR #7 fixes: Anthropic `/v1/messages` uncached `input_tokens = prompt_tokens.saturating_sub(cached_tokens)` (fixing `2×` double-counting), `thinking -> reasoning_content` & `tool_result.is_error` / contiguous ordering, `/v1/responses` plaintext `reasoning` folding (`pending_reasoning`) + parallel `function_call` / `custom_tool_call` coalescing, `normalize_openai_chat_request` missing `tool_call_id` backfill, and unambiguous 1-to-1 `ToolNameResolver` MCP tool-name canonicalization.
  - Added `scripts/run-xflare-gateway.sh` and optional `XFLARE_GATEWAY_PORT` integration in `run-xflare-{ds41,glm54}.sh` (off by default to stay zero-conflict with existing reverse proxies).
- **Zero-Regression Verification**:
  - DeepSeek-V4.1-Flash `v080` verified under `v0.9.0` binaries (`99.06 tok/s` prose decode, `4,543.8 tok/s` 16K prefill, `0 kB VmSwap`, `0 kB VmLck`).
  - `tools/check_upstream.py --strict --cargo-check` PASS (`90` Python symbols + `11` Rust tokens, `breaking=0, ast_drifts=0`), `xflare-cpu 53/53`, `xflare-gateway 22/22`, `pytest 57/57` + `test_recall_vp 6/6`.

## [v0.8.0] - 2026-12-29
- Lossless general port of `DS41-ASM` (P1–P5) with zero upstream source edits (`hyperflare-recipes @ 2bbdfb3` `dirty=0`, zero `libds41_asm.so`):
  - Inter-step `Op-2A/2B/2C` fused sampling & `W4A16TopKSumKernel` default, zero-`CE0` `cuStreamWriteValue32_v2` dynamic hot-swap, topology-adaptive `19:10` thread weights + `MPOL_INTERLEAVE` + `1M+256` `split_256`.
  - Dual-tier `Context Recall v3.6 / v4 (81.01 MiB Full-1M GPU SAM + 0-VmLck static REST)`.
  - New pure-Rust out-of-process gateway `crates/xflare-gateway` with OpenAI Chat / Anthropic Messages / true-streaming OpenAI Responses and `CanonicalImageLru` (`100%` KV hit across PNG re-encoding).
