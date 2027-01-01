# Changelog

All notable changes to **XFlare** are documented in this file.

## [v0.11.0] - 2027-01-01

### Highlights — `c=4` Rolling Prefill+Decode Interference Elimination, SM120 `Selective Top-K`, Anti-Bélády Whole-Layer Pinning & Symmetric `TP2` Readiness

1. **Anti-Secant-Poisoning Balanced Scheduler & Piecewise-Monotonic Cost Cache (`crates/xflare-runtime/src/main.rs`)**:
   - Eliminates the `v0.10.1` `c=4` Prefill/Decode mutual-stalling deadlock where Helios's default `balanced` policy (`decode_age_price = 0.1 > 0`, `estimate_ttl_ns = 30s`) suffered cold-start secant poisoning and sharded `4K/8K/16K` cold prefills down into tiny slow chunks (`22.1s / 43.7s / 108.7s` on `DS4.1` with `E=384, S=61` -> `323` cold experts).
   - Unifies `G0` production defaults (`policy=balanced`, `estimate_ttl_ns=3600s`, `decode_age_price=0.02`, `ttft_target_ms=200.0`, `ttft_max_chunk=0` [never caps `c=1 64K`], `ttft_decode_interleave=2`, `ttft_order=Shortest`, `prefill_tail_balance=true`, `prefill_tail_merge=true`; `GLM-5.4` scripts also document `G2: 0.08 / 400ms / ilv=8` as an optional low-background-latency preset).
   - Adds `enforce_piecewise_monotonic_buckets` (`cost-cache v3` persisted under `/var/tmp/xflare-cost-cache/*_sm{stage_min_tokens}.json`, `0.00s` warm reload + `~7.7s` cliff-edge anchor priming), high-entropy 240-word probe prompts, and `Cache-Control: no-store` on both `send_warmup_chat` & `send_warmup_chat_measured` so warmup probes consume zero GPU snapshot slots.

2. **Micro-Prefill Hot-Slot Isolation, Adaptive `pregate`, Clean-Page-Cache NUMA Slab Planning & `bench-ffi` Gate (`crates/xflare-cpu/src/{lib,stage}.rs`, `Cargo.toml`)**:
   - Replaces legacy `MAILBOX_FLAG_HOT_HITS` decode detection with strict `num_tokens <= max_decode_step_tokens (32)`, completely isolating `prefill64..256` micro-chunks from `DynamicHotSwapper` (eliminating ~29,000 false hot-slot evictions under rolling concurrency).
   - Fixes `v0.10.1` `c=4` `pregate` degradation where fixed `K=6` caused **`93.3%` (`388,476 / 416,223`) mid-step aborts (`aborts`)** and cold-tail L3 slot contention: skips `pregate` during non-decode prefill phases, dynamically scales `pg_cnt` by active decode tokens (`<=10 -> 6`, `11..20 -> 4`, `>20 -> 3`), and filters candidates to RAM-resident experts only (`XFLARE_PREGATE_COLD_LOOKAHEAD=0` verified optimal).
   - Compile-time monomorphizes 8 AVX-512 MXFP4/NVFP4 kernels over `const USE_NTA: bool` (default `XFLARE_BATCH_NTA_MIN_EXPERTS=0`, eliminating Zen 4 sibling-SMT L1D eviction).
   - Adds clean-file-cache-aware `parse_numa_node_avail_bytes` (`MemFree + 90% * clean_non_shmem_file_cache` with strict `3.5 GiB/node` reserve), preventing post-I/O Linux page cache from shrinking auto stage slabs (`68 -> 150` slabs under live WebUI launch, `0 B` Swap).
   - Gates test FFI exports behind `[features] bench-ffi = []` so production `xflare-serve` exports **`0`** `xflare_bench_*` symbols (`nm -D` & `nm` verified).

3. **SM120 Single-CTA `Selective Top-K` (`0 B` Spill), `stage_min_tokens=8192` & Unified `TP1/TP2` Hybrid Routing (`csrc/hybrid_moe/xflare_hybrid_ops.cu`, `python/xflare_recipes/{hybrid_moe,ops,common,deepseek41,deepseek41_tp,glm54}.py`)**:
   - Adds single-CTA SM120 kernel `xflare::hybrid_selective_topk_plan` (`0 B stack / 0 spill`, `__ldcg` L2-coherent `hot_slot_map` reads preventing `TP2` rank divergence, strict `my_key > 0u` gate eliminating zero-key rank collisions when fewer than `n_top` cold experts qualify).
   - Fixes `MXFP4` `stage_tensors_pair_v9` serialization bug and lifts the `tp_world_size <= 1` gate while protecting decode/speculative verification graphs from prefill-only paths.
   - Balanced `compute_adaptive_topk_plan` routing tables (`0 B` extra VRAM, `stage_min_tokens=8192` persisted in `xflare_hot_init.json`):
     - `DS4.1` (`EXPERT_FMT_B12X_MXFP4`): `T <= 2048` runs pure 112-thread `BatchPrefillDma`; `T = 4096` runs `Selective Top-K (64, 28)` (`2.185×` faster than full `Stage-DMA` in 20L real-weight SM120 sweep); under `TP2` (`_scale_tp` `1.5× / 0.75×`) `T = 4096` outputs **`(96, 10)`**.
     - `GLM-5.4` (`EXPERT_FMT_B12X_NVFP4`): `T = 64 / 128` returns `None` (pure `BatchPrefillDma` paired with `prefill128` graph), while `256 / 512 / 1024 / 2048 / 4096` map to **`16 / 48 / 80 / 112 / 160`**; under `TP2` (`_scale_tp` `1.5× / 0.75×`) `256..4096` map to **`24 / 72 / 120 / 168 / 240` (`min_me = 6/8/8/9/9`)**.

4. **Dynamic `Stage-Ring` Debubbling, 7-Point `Pin Zone` Isolation & Anti-Bélády Whole-Layer `2 MiB` THP Pinning (`crates/xflare-cpu/src/swap.rs`)**:
   - Overlaps dynamic-subset `Tile 2/3` repack with in-flight `Tile 0/1` PCIe H2D DMA in `execute_prefetch_ring_v9` (strictly protecting in-flight source slabs and keeping static `!is_dynamic_subset` path untouched).
   - Fixes `swap.rs` static layer-ahead prepack to use `pick_repack_slab_for_layer` with `2 MiB` THP-aligned `574 MiB` slab stride and whole-layer `Pin Zone` (`143 + 7` at `150` slabs = 13/20 Encoder layers permanently pinned, eliminating Bélády circular thrashing).
   - Isolates `is_dynamic_subset` across all 7 cache/commit points in `execute_prefetch_ring_v9` (eliminating post-`4K` `miss=40 [+537ms]` on `8K/16K` -> `miss=0`).
   - Adds process-wide `STAGE_NUMA_FAULT_LOCK` and rank-rotated NUMA allocation + symmetric `tp_world` slab budgeting in `plan_stage_slabs`.

5. **Symmetric `TP2` Launch & Export Scripts (`scripts/run-xflare-{ds41,glm54,ds41-tp2-ultra,glm54-tp2}.sh`, `scripts/export-v0110-ds41.sh`, `deploy/xflare_console_models.py`)**:
   - `scripts/run-xflare-glm54-tp2.sh` implements `COLD_TAIL_PCT=auto`: automatically sets **`cold_tail = 15.0%`** on `< 460 GiB` hosts (e.g. `384 GiB`) to prevent OOM and **`0%`** full-RAM on `>= 460 GiB` (`512 GiB+`) hosts, with cross-Socket `NCCL_P2P_LEVEL=SYS`.
   - `scripts/run-xflare-ds41.sh` & `deploy/xflare_console_models.py` align on `--vram-exclusive`, `XFLARE_STAGE_SLABS=auto` (`150` slabs), `XFLARE_SWAP_GPU_GUARD_US=0`, `XFLARE_ENGRAM_PIN_BASE=auto`, and `16 GiB` Host-KV.

### Real Hardware Benchmarks & Production Release Gates (`bench/results/c4_pd_track{5_ds41_results,6_release_gate}.json`, `bench/results/dsh_v0110_30min_e2e_summary.json`)
- **`DS4.1-1214u` (`v0110-ds41-1214u-s61-1m-gb32-lm2k-bp8k-1536-d7-nvfp4-vl`) `c=4` PD Interference vs `v0.10.1` Default**:
  - Pure `c=4` Decode (`Exp-0`): **`186.85 tok/s`** (vs `185.24`, `+0.9%`, `Burst ITL p50=41.7ms / p95=75.0ms / >200ms=0`).
  - `3D+1P` Incremental `+128 / +256`: `12,079 / 12,661 ms` -> **`512.5 / 697.0 ms` (`23.6× / 18.2×` faster, `0` `>500ms` decode stalls)**.
  - `3D+1P` Mid-Range Cold `512 / 1K / 2K`: `2,557 / 5,165 / 11,062 ms` -> **`790.7 / 1,090.8 / 1,764.4 ms` (`3.2× / 4.7× / 6.3×`)**.
  - `3D+1P` Large Cold `4K / 8K / 16K`: `22,080 / 43,688 / 108,732 ms` -> **`2,316 / 3,247 / 3,577 ms` (`9.5× / 13.5× / 30.4×`)**.
  - `45s` Rolling Mixed Agent (`Exp-5`): **`1,252.8 pf / 64.0–66.6 dec tok/s`**, **`19` turns (`+90%` vs `10`)**.
  - `c=1 64K` Cold Prefill: **`11,580.5 tok/s`** (peak `11,675.3`, `Stage-DMA 57.08 GB/s, miss=0`, surpassing `v0.10.1` `11,494`).
- **`GLM-5.4-NVFP4` (`v0110-glm54-nvfp4-vl-512k-kv368-dflash2-c4-bp8k-r2`) Cross-Architecture Generality**:
  - True `c=4` Decode **`27.39 tok/s (+116.0%)`**, `c=1 T=64/128/256` **`888 / 1,401 / 2,852 ms` (up to `2.39×`)**, `T=4096` **`17.64s -> 13.58s (-23.0%)`**, `12.3K NLL = 2.155167 (Δ=+0.001170 PASS)`, `Quality 9/9`, `Vision 6/6`, `Agent 5/5`, `MemAvail >= 20.3 GiB, 0 Swap`.
- **Full Un-Abridged Release Gates (`6-0 ~ 6-E`)**:
  - **`53,235-tok` P60 NLL**: **`1.20831`** (`PPL = 3.3478`, `74.65s` `+19.4%` faster; **`nll_diff = -0.001542`** strictly better than `v0.10.0` `1.20985` and closer to BF16 ref across all 3 corpora `KL = 0.044373 < 0.044798`); `Copy c=1/2/4` **`0/28 differ`**.
  - **`xflare-gateway v0.11.0`**: PNG `lvl=1->9` **`100%` KV hit (`1,937/1,929`, `rewrites=3`)** + OpenAI Chat / Anthropic Messages / OpenAI Responses streaming SSE PASS.
  - **`16 GiB` Host-KV**: `11×270K` (`3.11M > 2.67M` VRAM) **`11/11` host hits (`99.999%`, `0.2804s`, `~85×`, `0-NaN`, `VmSwap=0`)**.
  - **10-Min Un-Abridged `real_agent_gate.py` (with 2 mid-session images)**: **`64/64 PASS`**, `mid_band_ttft_p90 = 1.638s`, `prefix_hit = 99.94%`, `post_image_retention = 99.88%`, `VmSwap = 0 kB`.
  - **WebUI `:8090 -> :8000 -> :39504 -> /xtier-stop`**: `55.81s` switch, **`150` slabs**, `guard=0us`, math/echo/vision PASS, `7.23s` clean teardown (`GPU=2 MiB, HugePages=0, MemAvail=369.77 GiB`).
  - **Compile / Contracts / Unit Tests**: `xflare-cpu 74/74` (default & `bench-ffi`), `xflare-runtime 14/14`, `xflare-gateway 22/22`, `pytest 99/99`, `nm -D / nm == 0` bench symbols, `check_upstream.py --strict --cargo-check` `PASS (91 Py + 11 Rust, 0 breaking)`.
- **98.1-Minute (`5,888.3s`) Real `@deepseek-ai/dsh` End-to-End Validation (`bench/bench_dsh_v0110_30min_e2e.py`)**:
  - **Section 1 (Quality & Deep Reasoning)**: Exact math (`44/27`, `π·ln2/8`, `144`), 3-bug Rust+Python lock-free concurrency diagnosis/fix (`rustc --test 6/6` + Python `6/6` PASS), bilingual architecture survey (`9`-row table, `8/8` terms), `AffineCubeSegTree` (`200/200` independent brute-force oracle PASS), uncensored kernel security (`0` refusals, `9/10` hardware mechanisms), and read-only XFlare source audit (`6/6` exact function/line citations verified).
  - **Section 2 (`32L ViT` Physical Anti-Cheat `0->1->2->3` Images in 1 Session)**: Blind grouped bar OCR **`12/12` exact 2-decimal floats & `4/4` champions (`9.12s`)**, buggy chart layout defect diagnosis + code patch + re-inspection (`read_image=2`), blind `8×8` heatmap anomaly detection **`2/2` exact `(R0,C5)=96.4 & (R1,C3)=89.7`**, post-3-image pure-text KV retention **`99.65%`**.
  - **Section 3 (Long Single-Session `FluxKV` up to `198,388` ctx)**: **`42/42`** independent `unittest` PASS + `3` `read_image` visual audits (`0` subagents).
  - **Section 4 (`c=4` Concurrent Rolling PD + Multimodal across `MiniVM / MiniRaft / ColStore / H2Limiter`, `~50 min` pure `c=4`)**: All **`4/4`** workers reached `rc=0`, `4/4` `read_image >= 1`, `0` subagents, and **`113/113` (`37+22+22+32`)** independent `unittest` PASS.
  - **Server Reconciliation**: `208` proxy requests (`193` HTTP 200, `15` client-timeout 499 cancels, **`0` server errors in `vllm-api-errors.jsonl`**, **`metrics.failed = 0`**), `14.27M` input tokens (**`98.45%` KV cache hit**), `879,112` generated tokens, `+11` decoded PNGs, streaming first-byte `p50=430.2ms / p90=2.84s`, per-request decode `mean=96.4 / p90=145.4 / max=182.4 tok/s`, **`8,416,398` CPU calls (`timeouts=0`)**, `3.22 TB` Stage-DMA (`86.3%` lookahead), **`VmSwap = 0 kB`**, clean `/xtier-stop` teardown (`GPU = 2 MiB, HugePages = 0`).

## [v0.10.1] - 2026-12-31

### Highlights — Multi-GPU SM120 Production Hardening (PR #9 & PR #10)
- **SM120 Copy-Engine Deadlock Prevention & Bounded Non-Blocking DMA Query (`PR #9`, `crates/xflare-cpu/src/swap.rs`, `csrc/hybrid_moe/xflare_hybrid_ops.cu`)**:
  - Auto-detects Blackwell SM120 (`cc_major == 12`) to default `XFLARE_STREAM_MEM_OPS=0` when unset, preventing multi-H2D-stream `cuStreamWriteValue32_v2` + `cuMemcpyHtoDAsync` hardware copy-engine circular stalls under multi-instance `TP4` prefill/hot-swap overlap (explicit `XFLARE_STREAM_MEM_OPS=0|1` overrides remain honored).
  - Bounds all 5 `cuStreamQuery` wait loops across `StageDmaEngine` (`wait_slot_stream`, `flush_all_streams`) and `CpuShareEngine` (`wait_slot`, `flush`) with `XFLARE_DMA_QUERY_TIMEOUT_MS` (default `5000 ms`), raising `abort_flag` and latching a self-healing `stream_wedged` flag instead of spinning indefinitely on wedged streams.
  - Adds a `20 ms` (`20,000,000 ns`) `abort_flag` grace short-circuit in `hybrid_stage_wait_kernel` and `hybrid_stage_ring_wait_tile_v9_kernel` so GPU stage-wait kernels exit promptly instead of waiting out the full `5000 ms` safety timeout once host DMA aborts.
- **Preferred-NUMA `Stage-DMA` Cushion & `4x2` / `xflare-gateway` Production Launch Flags (`PR #10`, `crates/xflare-runtime/src/main.rs`, `scripts/run-xflare-ds41-4x2-ultra.sh`, `scripts/run-xflare-gateway.sh`)**:
  - Adds `XFLARE_STAGE_RESERVE_GIB` (`NumaStageReserve`) to hold a temporary `MPOL_PREFERRED` anonymous mapping on the rank's GPU-local NUMA node across `NativeModel::load()` and release it right before `StageDmaEngine` pinned allocation, guaranteeing local-NUMA `Stage-DMA` buffers under `numactl --preferred=<node>` without risking `OOM` under `--membind`.
  - Wires `NUMA_POLICY_MODE=preferred`, automatic `STAGE_RESERVE_GIB=44`, `XFLARE_STREAM_MEM_OPS=0`, `XFLARE_DMA_QUERY_TIMEOUT_MS=5000`, and `xflare-gateway` `--upstream-connect-timeout-ms` / `--max-inflight-per-backend` / `--ewma-decay-ms` / `--overload-retry-ms` tuning in `scripts/run-xflare-ds41-4x2-ultra.sh` and `scripts/run-xflare-gateway.sh`.

## [v0.10.0] - 2026-12-31

### Highlights — 0-ULP Lossless Speedup (`P1-1..P1-4`, `P2-1`, `P2-2`) & Cross-Topology Upgrade
- **P2-1 Fused Pre-Gate Stream Overlap (`csrc/hybrid_moe/op1_backend_fusions.cuh`, `python/xflare_recipes/{hybrid_moe,ops}.py`)**:
  - Launches `op1_pregate_start` on a dedicated `priority=-1` CUDA stream in parallel with Attention to publish top-8 predicted cold-expert routes into `XFlareMailbox` ahead of MoE dispatch (with `order_barrier` dependency anchoring, zero tensor clones, and `XFLARE_PREGATE=0` orthogonal rollback).
  - Hardened `decode_cpu_enabled(mb)` `TP>1` follower guard to run ONLY on the single last-arriving CTA `lane == 0` thread before publication (eliminating the `E×128` PCIe Mapped-Host `ld.acquire.sys` read storm: `1,518.3 us -> 18.01 us` [`84.3×`] on DS4.1 `E=384` and `1,014.2 us -> 19.14 us` [`53.0×`] on GLM-5.4 `E=256`, `0 B` stack/spill, guarded by real `cudaHostAllocMapped` latency test in `tests/test_v0100_p2_fusions.py`).
- **P2-2 Combine-Fused SM120 Persisting L2 MLA Prefetch (`P1-3` + `P2-2`)**:
  - Automatically reserves `60.0 MiB` hardware Persisting L2 cache (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, `XFLARE_PERSISTING_L2_MIB=auto`) on Blackwell SM120 in both export (`ops.py`) and pure-Rust runtime (`crates/xflare-runtime/src/main.rs`).
  - Fuses `hybrid_moe_combine_l2_prefetch` (`15.17 us/call`, `0 B` stack/spill, `XFLARE_COMBINE_L2_PREFETCH=0` rollback) across all decode combine exits to stream next-layer MLA weights (`qkv_a / q_b / output`) into Persisting L2 (`evict_last`).
- **P1-1 Cross-Topology Auto-Pinned Helios Engram Readers & P1-2 Zero-RFO Stage-DMA Repack**:
  - `XFLARE_ENGRAM_PIN_BASE=auto` dynamically selects spare SMT CPUs disjoint from MoE lanes, poll thread, Stage-DMA `r0`, and `xflare-sam` across arbitrary host topologies (`70,71,78,79` on 128T 8-NUMA).
  - Zero-RFO AVX-512 128-row tiled `_mm512_stream_si512` CUTLASS scale swizzle in `crates/xflare-cpu/src/stage.rs` sustains `53.0 GB/s` (`98.7%` lookahead hit) on DS4.1 Stage-DMA cold prefill.
- **P1-4 Dual `flock` `0-VmSwap` Page-Cache Guard**:
  - Pre-load and post-load exclusive `flock(LOCK_EX|LOCK_NB)` `POSIX_FADV_DONTNEED` eviction on `core_dir` and `cold_tier_pool` (hard-skipping Optane/Engram mounts and multi-instance shared locks).
- **Dual-Flagship Real Hardware Verification (`bench/v0100_empirical_results.json`)**:
  - **GLM-5.4-NVFP4 (`v0100-glm54-nvfp4-vl-512k-kv368-dflash2-r4`) vs `v0.9.0`**: `12.3K NLL = 2.155951` (`Δ = +0.001954 <= 0.015`, better than `v0.9.0` `2.158522`), `quality9 9/9`, `unbiased_swa PASS`, `vision6 6/6`, `PNG lvl1->9 100% KV (1.27s)`, `gateway3 PASS`; `text_decode` **`17.25 tok/s (+11.7%)`**, `code_refactor` **`12.14 (+2.4%)`**, `stream_code16k` **`21.21 (+5.9%)`**, `real_agent_gate` `5/5 PASS` (`pure_decode 19.4 [+7.8%]`, `mid_band p50 9.40s [-17.8%] / p90 11.14s [-11.7%]`, `prefix_hit 100%`); `gpu_inter_layer` `286.2 -> 247.7 us (-13.5%)`, `est_step` `108.28 -> 101.14 ms (-6.6%)`, `timeouts = 0`.
  - **DeepSeek-V4.1-Flash-1214 (`v0100-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3`) vs `v0.8.0`**: `53,235-tok NLL = 1.20985` (`|ΔNLL vs v0.8.0| = 0.000592 <= 0.001`, `|ΔNLL vs v2.10| = 0.000181 <= 0.001`), `copy_test 0/28`, `32L ViT 6/6`, `Gateway PNG 100% KV + 3-proto PASS`, `NIAH 3/3 (64K 11,159 / 256K 11,604 / 512K 11,223 tok/s)`; **`c=2` `147.12 agg_wall (+7.6%) / 153.64 sum_net (+9.7%)`**, **`c=4` `183.45 agg_wall (+7.3%) / 198.57 sum_net (+7.1%)`**, **`Recall v4 20K SAM 154.24 (+33.4%)`**, **`64K` cold prefill `11,397.9 (+29.9%)`**, **`128K` `11,799.0 (+14.5%)`**, `1K..2K +5.5%..+6.2%`, `VmLck = 0 kB`, `VmSwap = 0 kB`, `timeouts = 0`.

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
