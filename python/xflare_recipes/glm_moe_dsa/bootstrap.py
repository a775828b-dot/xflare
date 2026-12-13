# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""Prepare GLM-5.3 (``glm_moe_dsa``) tensor-parallel graphs with complete cache continuations.

This is the single-GPU (TP1) path: MLA attention over the packed 576-record cache, 3 dense
layers, 75 routed layers whose experts are NVFP4, and an optional MTP speculative serving
catalog. Vision, Engram and the context-parallel collectives of the DeepSeek/Kimi recipes are
intentionally absent.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity, serving_modes
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.collectives import create_all_gather_runtime
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
)

from .config import ModelConfig
from .contract import prepare as prepare_contract
from .decoder import Scratch
from .frontend import prepare_frontend, runtime_assets
from .model import PreparedGlmModel
from .pool import PAGE_TOKENS, ContinuationPool, continuation_layout, page_bytes
from .weights import ModelWeights, hybrid_mailbox_bytes, hybrid_mailbox_view


def _default_parameters():
    from .recipe import RECIPE

    return RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: object = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    stream_overlap: bool = True
    kv_nvfp4: bool = False
    host_embed: bool = False
    head_quant: str | None = None
    native_nvfp4: bool = False
    shared_nvfp4: bool = False

    @property
    def native_dense_activations(self) -> bool:
        return bool(self.parameters.native_dense_activations.enabled)

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes
        return speculative_shapes(self.max_active, self.speculative_widths,
                                  self.speculative_token_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.mtp else 1

    def __post_init__(self):
        if len(self.devices) != 1 or len(set(self.devices)) != 1 or self.devices[0] < 0:
            raise ValueError("GLM-5.3 preparation serves a single GPU (TP1)")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("GLM-5.3 context must be 64-aligned in [64,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("GLM-5.3 prefill chunk must be 64-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        # The base defaults carry speculative widths; this recipe only builds speculative graphs
        # when ``parameters.speculation`` is set.

    @property
    def decode_tokens(self) -> int:
        return max(
            request_capacity(self.max_active),
            max((b * w for b, w in self.speculative_shapes), default=1) if self.mtp else 1,
        )

    @property
    def decode_samples(self) -> int:
        return max(
            request_capacity(self.max_active),
            max((b * w for b, w in self.speculative_shapes), default=1) if self.mtp else 1,
        )


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        from hyperflare_recipes.components.model import validate_max_position_embeddings

        validate_max_position_embeddings(manifest.metadata_path, config.context, recipe="GLM-5.3")

    weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                core_storage=core_storage, include_mtp=config.mtp,
                                host_embed=config.host_embed, head_quant=config.head_quant,
                                shared_nvfp4=config.shared_nvfp4)
    config_model = weights.config
    del manifest
    release_unused()

    # The hybrid expert runtime retains per-layer slot maps and mailbox views for serving, so this
    # path prepares outside CoreStorage's transient pool (the pool asserts on retained blocks).
    transient = contextlib.ExitStack()
    kv_nvfp4 = bool(config.kv_nvfp4)
    layout = continuation_layout(config_model, shard, mtp=config.mtp, kv_nvfp4=kv_nvfp4)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold one complete GLM continuation")
    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, config.decode_tokens)
    state_rows = slots + snapshots
    pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)

    with phase(progress, "Allocate model state"):
        p_bytes = page_bytes(config_model, shard, mtp=config.mtp, kv_nvfp4=kv_nvfp4)
        pool = ContinuationPool.allocate(
            config_model, shard, state_rows + 1, pages, device, storage=core_storage,
            maximum_pages=total_memory // p_bytes,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots), mtp=config.mtp,
            kv_nvfp4=kv_nvfp4)
        vocabulary = config_model.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)

        kv_dtype_str = "nvfp4_e4m3_fp8rope" if kv_nvfp4 else "float8_e4m3fn"
        use_context_recall = bool(getattr(config, "context_recall", False) and config.mtp)
        identity = hashlib.sha256(json.dumps(dict(
            config=config.text if hasattr(config, "text") else {},
            geometry=config_model.text, kv_dtype=kv_dtype_str, head_quant=config.head_quant,
            native_nvfp4=bool(config.native_nvfp4), shared_nvfp4=bool(config.shared_nvfp4),
            context_recall=use_context_recall,
            world_size=shard.world_size, mtp=config.mtp, contract="glm_moe_dsa.text.v3"),
            sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica, native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
            workload_schema="glm_moe_dsa", numerical_policy="default",
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        graph_buffers, private_buffers = (GraphBufferPool(device, chunk_bytes=2 << 20) for _ in range(2))
        with core_storage.scratch_pool():
            prefill_storage = Scratch.allocate(config_model, config.prefill_chunk_size, device,
                                               samples=1, buffers=graph_buffers.cursor())
            decode_storage = Scratch.allocate(config_model, config.decode_tokens, device,
                                              samples=config.decode_samples,
                                              buffers=graph_buffers.cursor())

        buffers = dict(inputs.buffers(), **commands.buffers(),
                       **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                       state_pool=pool.backing, memory_capacity=pool.memory_capacity,
                       request_pending_token=requests.pending_token,
                       sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
                       submission_sequence=sequence, **completion.buffers())
        # The CPU expert engine reaches the GPU through this mapped-host mailbox; publish it so the
        # Core manifest carries a buffer the runtime can map at its recorded address.
        mailbox = hybrid_mailbox_view()
        if mailbox is not None:
            buffers["xflare_mailbox"] = mailbox

        # ``--prompt-logprobs`` adds scored_prefill graphs and their prompt-target/output buffers.
        scoring = PromptScoring.allocate(
            config, device, buffers, frame=frame, group=None, ipc=None,
            runtime=None, coordinator=None,
        )
        if scoring is not None:
            buffers.update(scoring.outputs.buffers())
            with core_storage.scratch_pool():
                scored_storage = Scratch.allocate(
                    config_model, config.prefill_chunk_size, device,
                    samples=1, buffers=graph_buffers.cursor(),
                )
        else:
            scored_storage = None

    # TP1: PreparedAllGather/PreparedBroadcast treat runtime=None as a single-rank copy, so the
    # collectives need no channel (and create_all_gather_runtime requires world_size >= 2).
    vocabulary_runtime = None

    forwards, signatures, metadata = {}, {}, {}
    prefills, batches = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    model_cache = {}

    speculation = None
    prefill_feedback = None
    recall_state = None
    if config.mtp:
        from .speculative import PreparedPrefill, PreparedRound, SpeculativePreparation

        if use_context_recall:
            from ..recall import RecallState

            recall_state = RecallState(device)
        speculation = SpeculativePreparation(
            weights, pool, requests, inputs, decode_storage, session=session,
            workspace=arena, completion=completion, frame=frame, sequence=sequence,
            context=config.context, graph_buffers=graph_buffers,
            private_buffers=private_buffers, prefill_tokens=config.prefill_chunk_size,
            decode_tokens=config.decode_tokens, recall_state=recall_state)
        buffers["draft_page_tables"] = speculation.draft_tables
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask", "draft_page_tables")
        # Alias `prefill_feedback` to `prefill_storage.down` whenever strictly disjoint from
        # `speculation.draft_scratch["prefill"]` (guaranteed for >=32K chunks because `draft_scratch`
        # packs into `hidden_buf` chunk[0] while `down` lives in its own chunk[3]): saves 384–768 MiB!
        def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
            a0, a1 = a.data_ptr(), a.data_ptr() + a.nbytes
            b0, b1 = b.data_ptr(), b.data_ptr() + b.nbytes
            return a.nbytes > 0 and b.nbytes > 0 and a0 < b1 and b0 < a1

        def _collect_tensors(obj):
            if isinstance(obj, torch.Tensor):
                yield obj
            elif hasattr(obj, "__dataclass_fields__"):
                for f in obj.__dataclass_fields__:
                    yield from _collect_tensors(getattr(obj, f))

        down_buf = prefill_storage.down
        absorb_scratch = speculation.draft_scratch.get("prefill")
        if absorb_scratch is not None and not any(
            _tensors_overlap(down_buf, t) for t in _collect_tensors(absorb_scratch)
        ):
            prefill_feedback = down_buf
        else:
            with core_storage.scratch_pool():
                prefill_feedback = torch.empty(
                    (config.prefill_chunk_size, config_model.hidden),
                    dtype=torch.bfloat16, device=device)
    else:
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")

    def build(mode, capacity, rows, name, private, feedback=None, *, scored=False):
        """One prepared model instance per (mode, capacity); the layer stack is rebuilt per graph."""
        if name in model_cache:
            return model_cache[name]
        m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device, buffers=private)
        storage = scored_storage if scored else (prefill_storage if mode == "prefill" else decode_storage)
        scratch = storage.rows(capacity, samples=rows)
        model = PreparedGlmModel(weights, scratch, m, pool, mode=mode, session=session, name=name,
                                 workspace=arena, buffers=private, caps=None,
                                 capacity=rows, context=config.context, feedback=feedback,
                                 scoring=scoring if scored else None)
        model_cache[name] = model
        return model

    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, token_rows, fields, *, enabled=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, token_rows, tuple(fields),
                                              speculation_enabled=enabled)

        for enabled in serving_modes(config.mtp, config.mtp_only):
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_inputs = tuple(f for f in forward_inputs
                                if enabled or f != "draft_page_tables")
            for kind, mode, sizes in prefill_modes(prefills, () if enabled else batches, scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}{suffix}"
                    private = private_buffers.cursor()
                    feedback = (prefill_feedback[:capacity]
                                if (enabled and mode == "prefill" and kind != "scored_prefill") else None)
                    model = build(mode, capacity, rows, name, private, feedback=feedback,
                                  scored=kind == "scored_prefill")
                    batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard,
                                          pool=pool, page_tokens=PAGE_TOKENS)
                    forward = PreparedGeneration(model, batch, completion, frame, sequence,
                                                 runtime=None, coordinator=None, session=session,
                                                 name=name + ".generation", workspace=arena,
                                                 context_factory=None)
                    if recall_state is not None and enabled:
                        from ..recall import wrap_recall_prefill

                        forward = wrap_recall_prefill(forward, recall_state, kind)
                    if enabled and mode == "prefill":
                        forward = PreparedPrefill(speculation, forward, name)
                    if mode == "decode":
                        fields = tuple(f for f in mode_inputs
                                       if f not in ("token_ids", "query_lengths"))
                    else:
                        fields = mode_inputs
                    add(name, forward, kind, rows, capacity if mode == "prefill" else 1, fields,
                        enabled=enabled if config.mtp else None)

            row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
            for capacity in reversed(batches):
                name = f"resume{capacity}{suffix}"
                forward = PreparedResume(weights, requests, pool, inputs, completion, frame, sequence,
                                         rows=capacity, runtime=None, vocabulary_runtime=None,
                                         coordinator=None, session=session, name=name, workspace=arena)
                add(name, forward, "resume", capacity, 1,
                    (*row_inputs, "sampling_grammar_mask"),
                    enabled=enabled if config.mtp else None)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}{suffix}"
                    forward = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion,
                        frame, sequence, runtime=None, coordinator=None,
                        session=session, name=name, capacity=capacity,
                        admission_buffers=admission, draft_state=enabled,
                        page_tokens=PAGE_TOKENS,
                        trailing_pages=pool.draft_pages() if enabled else (),
                        trailing_tables=speculation.draft_tables if enabled else None)
                    fields = (row_inputs if mode == "snapshot"
                              else ("request_state_rows", *admission.__dataclass_fields__))
                    add(name, forward, mode, capacity, 1,
                        (*fields, "page_tables",
                         *(("draft_page_tables",) if enabled else ()),
                         *commands.buffers()),
                        enabled=enabled if config.mtp else None)

        if speculation is not None:
            for batch, width in sorted(config.speculative_shapes,
                                       key=lambda s: s[0] * s[1], reverse=True):
                name = f"speculative{batch}x{width}"
                op = PreparedRound(speculation, batch, width, name)
                op.prepare()
                spec_fields = tuple(f for f in forward_inputs if f != "token_ids")
                add(name, op, "speculative", batch, width, spec_fields, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient(allow_pinned=True):
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    release_unused()

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id

    def materialize():
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards, signatures, session=session, device=device, stream=stream, pool=graph_pool,
        collective=None, coordinator=None, compile_decoder=config.compile_decoder, progress=progress,
        cache_root=config.kernel_cache, retain_graphs=config.retain_graphs, materialize=materialize,
        warmup_storage=core_storage,
        # Mirrors the DS4.1 recipe's kind list; kinds without captured forwards
        # (scored_prefill without --prompt-logprobs) are skipped by the capture.
        compile_kinds=("prefill", "scored_prefill", "decode", "resume", "speculative"))
    session.freeze()
    pool.clear_for_preparation()
    if recall_state is not None:
        recall_state.reset_for_export()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend(snapshot, eos_token_ids=config_model.text.get("eos_token_id"))
    server_config = dict(
        identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows,
        snapshots=snapshots, page_tokens=PAGE_TOKENS, frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(), assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, vocabulary=vocabulary,
                                        draft_lag=1 if config.mtp else None))
    if config.mtp:
        from ignition.components.capacity import speculative_token_capacity
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width,
        )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank, world_size=shard.world_size, device=config.devices[rank],
        weights_bytes=weights.allocated_bytes, mapped_host_bytes=hybrid_mailbox_bytes(),
        offloaded_bytes=sum(r.extent for r in core_storage.host_regions if not r.closed),
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=p_bytes,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * p_bytes,
        kv_dtype=kv_dtype_str,
        context_recall=recall_state is not None,
        recall_bytes=0 if recall_state is None else recall_state.nbytes,
        completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs), graph_buffer_bytes=graph_buffers.nbytes,
        private_buffer_bytes=private_buffers.nbytes, prefill_capacities=prefills,
        free_device_bytes=free, total_device_bytes=total, headroom_bytes=config.headroom_bytes,
        tuning=tuning, compiled_decoder=config.compile_decoder)

    disposable = [prefill_storage, decode_storage, arena.tensor, metadata, graph_buffers.chunks,
                  private_buffers.chunks]
    if scored_storage is not None:
        disposable.append(scored_storage)
    if speculation is not None:
        disposable.append(speculation.scratch_tensors())
    if prefill_feedback is not None and prefill_feedback is not prefill_storage.down:
        disposable.append(prefill_feedback)
    for forward in forwards.values():
        if hasattr(forward, "scratch_tensors"):
            disposable.append(forward.scratch_tensors())
        if hasattr(forward, "decoder") and hasattr(forward.decoder, "scratch_tensors"):
            disposable.append(forward.decoder.scratch_tensors())
    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=("embedding", "norm", "head")),
        device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        resources=(weights, pool, requests, inputs, admission, commands, speculation, recall_state, arena, forwards,
                   prefill_storage, decode_storage, metadata, compiled, stream, graph_pool,
                   session, graph_buffers, private_buffers),
        close_resources=())
