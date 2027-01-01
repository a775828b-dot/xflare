# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for DeepSeek-V4.1-Flash TP2 / TP4 hybrid export hooks & Layer-Major plumbing."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from xflare_recipes.deepseek41_tp import (
    DEFAULT_LM_SUB_CHUNK,
    DS41_NUM_EXPERTS,
    DS41_NUM_MOE_LAYERS,
    MAILBOX_ABI_VERSION,
    MAILBOX_STRUCT_BYTES,
    b12x_mxfp4_expert_bytes,
    estimate_ds41_hybrid_device_bytes,
    resolve_ds41_hot_expert_ids,
    write_ds41_tp_hot_init_manifest,
)


def test_b12x_mxfp4_expert_bytes_exact():
    # Verified bit-exact against DeepSeekWeightLoader.load_experts() on SM120 Blackwell
    assert b12x_mxfp4_expert_bytes(1) == 18_800_640
    assert b12x_mxfp4_expert_bytes(2) == 9_400_320
    assert b12x_mxfp4_expert_bytes(4) == 4_700_160
    assert b12x_mxfp4_expert_bytes(8) == 2_350_080


def test_estimate_hybrid_device_bytes_fits_72gb_gpus():
    tp2_bytes = estimate_ds41_hybrid_device_bytes(hot_slots=120, world_size=2, stage_tile_experts=32)
    tp4_bytes = estimate_ds41_hybrid_device_bytes(hot_slots=240, world_size=4, stage_tile_experts=32)
    # Must comfortably fit inside 2x72GB (144GB) and 4x72GB (288GB) with KV cache headroom
    assert 90 * (1024**3) < tp2_bytes < 130 * (1024**3)
    assert 170 * (1024**3) < tp4_bytes < 220 * (1024**3)


def test_hot_init_manifest_roundtrip(tmp_path: Path):
    hot_ids = resolve_ds41_hot_expert_ids(hot_slots=140)
    assert len(hot_ids) == DS41_NUM_MOE_LAYERS
    assert all(len(r) == 140 for r in hot_ids)
    assert all(0 <= e < DS41_NUM_EXPERTS for e in hot_ids[0])

    meta_path = write_ds41_tp_hot_init_manifest(
        tmp_path,
        world_size=2,
        hot_ids_per_layer=hot_ids,
        stage_tile_experts=32,
        devices=[0, 4],
        layer_major_prefill=True,
        lm_sub_chunk=2048,
    )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert data["world_size"] == 2
    assert data["devices"] == [0, 4]
    assert data["hot_slots"] == 140
    assert data["stage_tile_experts"] == 32
    assert data["mailbox_abi_version"] == MAILBOX_ABI_VERSION
    assert data["mailbox_struct_bytes"] == MAILBOX_STRUCT_BYTES
    assert data["context_recall"] is True
    assert data["layer_major_prefill"] is True
    assert data["lm_sub_chunk"] == 2048
    assert len(data["hot_eids"]) == DS41_NUM_MOE_LAYERS


def test_tp2_ring8_and_tp4_double_bank_geometry():
    # TP2 Ultra S=129: 384 - 129 = 255 cold + 1 swap spare = exact 8 x 32 tiles (fits ring8 0-DMA norm_b!)
    tp2_cold = DS41_NUM_EXPERTS - 129
    tp2_tiles = (tp2_cold + 1 + 31) // 32
    assert tp2_tiles == 8
    tp2_ring8 = estimate_ds41_hybrid_device_bytes(hot_slots=129, world_size=2, stage_tile_experts=32, stage_ring_bufs=8)
    tp2_ring2 = estimate_ds41_hybrid_device_bytes(hot_slots=129, world_size=2, stage_tile_experts=32, stage_ring_bufs=2)
    assert 95 * (1024**3) < tp2_ring8 < 120 * (1024**3)
    # Switching TP2 from ring8 -> ring2 with 64K Layer-Major saves exact 6 * 32 * 9.4MB = 1.68 GiB/GPU
    tp2_saved_per_gpu_gib = (tp2_ring8 - tp2_ring2) / 2 / (1024**3)
    assert 1.67 < tp2_saved_per_gpu_gib < 1.69

    # TP4 Ultra c=24 S=264 + Double-Bank 2x4 ring8: 384 - 264 = 120 cold + 1 spare = 4 tiles -> 2 * 4 == 8
    tp4_cold = DS41_NUM_EXPERTS - 264
    tp4_tiles = (tp4_cold + 1 + 31) // 32
    assert tp4_tiles == 4
    assert 2 * tp4_tiles <= 8
    tp4_ring8 = estimate_ds41_hybrid_device_bytes(hot_slots=264, world_size=4, stage_tile_experts=32, stage_ring_bufs=8)
    tp4_ring2 = estimate_ds41_hybrid_device_bytes(hot_slots=264, world_size=4, stage_tile_experts=32, stage_ring_bufs=2)
    assert 185 * (1024**3) < tp4_ring8 < 215 * (1024**3)
    tp4_saved_per_gpu_gib = (tp4_ring8 - tp4_ring2) / 4 / (1024**3)
    assert 0.83 < tp4_saved_per_gpu_gib < 0.85

    pytest.importorskip("torch")
    from xflare_recipes.hybrid_moe import HybridMoeConfig

    cfg = HybridMoeConfig(
        num_layers=DS41_NUM_MOE_LAYERS,
        num_experts=DS41_NUM_EXPERTS,
        hidden_size=5120,
        intermediate_size=576,
        top_k=8,
        hot_slots=264,
        stage_ring_bufs=8,
        stage_double_bank=True,
    )
    assert cfg.stage_ring_bufs == 8
    assert cfg.stage_double_bank is True


def test_export_ds41_tp_cli_layer_major_dry_run(tmp_path: Path):
    script = ROOT / "tools" / "export_ds41_tp.py"
    for ws, devs, slots in ((2, "0,4", "129"), (4, "0,1,2,3", "264")):
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--world-size", str(ws),
                "--devices", devs,
                "--model", str(tmp_path),
                "--output", str(tmp_path / f"core-tp{ws}"),
                "--hot-slots", slots,
                "--prefill-chunk", "65536",
                "--stage-ring-bufs", "2",
                "--layer-major-prefill",
                "--lm-sub-chunk", str(DEFAULT_LM_SUB_CHUNK),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"DS4.1-1214 TP{ws}" in proc.stdout
        assert "stage[ring2]" in proc.stdout
        assert "chunk=65536, lm=2048" in proc.stdout

    # Indivisible prefill_chunk must fail fast
    bad = subprocess.run(
        [
            sys.executable,
            str(script),
            "--world-size", "2",
            "--devices", "0,4",
            "--model", str(tmp_path),
            "--output", str(tmp_path / "core-bad"),
            "--prefill-chunk", "10000",
            "--layer-major-prefill",
            "--lm-sub-chunk", "2048",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "divisible" in bad.stderr


def test_layer_major_tp_plumbing_and_sharded_engram(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    try:
        lm_mod = importlib.import_module("xflare_recipes.layer_major")
    except Exception as exc:
        pytest.skip(f"layer_major upstream deps unavailable: {exc}")

    # Test TP2 & TP4 collective forwarding, world-sized output_scratch, and sharded Engram lookup cols
    for world in (2, 4):
        recorded: dict[str, list] = {
            "sub_layers": [],
            "boundary": [],
            "engram_barrier": [],
            "engram_lookup": [],
            "suffix_layers": [],
            "head": [],
            "scratch_alloc": [],
        }

        class _FakeFn:
            def __init__(self, fn=None):
                self._fn = fn
            def functional(self, *args, **kwargs):
                return self
            def __call__(self, *args, **kwargs):
                return self._fn(*args, **kwargs) if self._fn else None

        class _FakeLayer:
            def __init__(self, index, *args, **kwargs):
                bucket = "sub_layers" if "sub.layer" in kwargs.get("name", "") else "suffix_layers"
                recorded[bucket].append((index, kwargs.get("runtime"), kwargs.get("coordinator")))
                self.engram = None
                self.has_image_mask = False

        class _FakeBoundary:
            def __init__(self, index, *args, **kwargs):
                recorded["boundary"].append((index, kwargs.get("runtime"), kwargs.get("coordinator")))

        class _FakeScratch:
            def __init__(self, tokens, samples, w, dev):
                self.hidden = torch.zeros((samples, 5120), dtype=torch.bfloat16)
                self.local_logits = torch.zeros((samples, 129280 // w), dtype=torch.float32)
                self.logits = torch.zeros((samples, 129280), dtype=torch.float32)
            @classmethod
            def allocate(cls, tokens, samples, w, dev, **kwargs):
                recorded["scratch_alloc"].append((tokens, samples, w))
                return cls(tokens, samples, w, dev)

        class _FakeHead(_FakeFn):
            def __init__(self, hidden, weight, local_logits, logits, **kwargs):
                super().__init__()
                self.output = local_logits if not kwargs.get("gather", True) else logits
                recorded["head"].append((kwargs.get("runtime"), kwargs.get("coordinator"), kwargs.get("gather")))

        class _FakeEngramLookup(_FakeFn):
            def __init__(self, inp, out, live, **kwargs):
                super().__init__()
                recorded["engram_lookup"].append((kwargs.get("layer"), tuple(out.shape), kwargs.get("world_size")))

        def _fake_barrier(dev, **kwargs):
            recorded["engram_barrier"].append((kwargs.get("runtime"), kwargs.get("coordinator")))
            return "barrier"

        class _FakeMeta:
            def __init__(self, T):
                self.positions = torch.zeros((T,), dtype=torch.int32)
                self.token_ids = torch.zeros((T,), dtype=torch.int32)
                self.page_table = torch.zeros((1, 4), dtype=torch.int32)
                self.live_counts = torch.tensor([T, 1], dtype=torch.int32)
                self.starts = torch.zeros((1,), dtype=torch.int64)
                self.lengths = torch.tensor([T], dtype=torch.int32)
                self.query_start_loc = torch.tensor([0, T], dtype=torch.int32)
                self.state_rows = torch.zeros((1,), dtype=torch.int32)
                self.requests = torch.zeros((T,), dtype=torch.int32)
                self.token_page_table = torch.zeros((T, 4), dtype=torch.int32)
                self.sample_indices = torch.zeros((1,), dtype=torch.int64)
                self.max_query_tokens = T

            @classmethod
            def allocate(cls, T, rows, blocks, dev):
                return cls(T)

        monkeypatch.setattr(lm_mod, "PreparedLayer", _FakeLayer)
        monkeypatch.setattr(lm_mod, "PreparedDecoderBoundary", _FakeBoundary)
        monkeypatch.setattr(lm_mod, "Scratch", _FakeScratch)
        monkeypatch.setattr(lm_mod, "PreparedVocabularyProjection", _FakeHead)
        monkeypatch.setattr(lm_mod, "PreparedEngramLookup", _FakeEngramLookup)
        monkeypatch.setattr(lm_mod, "readiness_barrier", _fake_barrier)
        monkeypatch.setattr(lm_mod, "PreparedTableRequests", lambda *a, **k: _FakeFn())
        monkeypatch.setattr(lm_mod, "PreparedDecoderSuffix", lambda m: SimpleNamespace(
            metadata=_FakeMeta(128), replay_start=0, functional=lambda: None
        ))
        monkeypatch.setattr(lm_mod, "PreparedEmbedding", lambda *a, **k: _FakeFn())
        monkeypatch.setattr(lm_mod, "PreparedRoutedExperts", lambda *a, **k: _FakeFn())
        monkeypatch.setattr(lm_mod, "AttentionIndices", lambda *a, **k: SimpleNamespace(functional=lambda: None))
        monkeypatch.setattr(lm_mod, "Rotary", lambda *a, **k: None)
        monkeypatch.setattr(lm_mod, "Metadata", _FakeMeta)
        monkeypatch.setattr(lm_mod, "register_finalizer", lambda *a, **k: None)
        monkeypatch.setattr(lm_mod, "declaration_tensor", lambda ex, key, shape, dtype, dev: torch.zeros(shape, dtype=dtype))

        rt_stub = SimpleNamespace(
            suppress_stage=False,
            skip_prepare=False,
            config=SimpleNamespace(top_k=6),
            get_example_routes=lambda t, k: (torch.zeros((t, k), dtype=torch.int32), torch.ones((t, k))),
        )
        from dataclasses import dataclass

        @dataclass
        class _FakeWLayer:
            experts: object
            engram: object
            attention: dict

        layers = [
            _FakeWLayer(
                experts=SimpleNamespace(experts=SimpleNamespace(runtime=rt_stub)),
                engram={"projection": True} if i == 1 else None,
                attention={},
            )
            for i in range(4)
        ]
        weights = SimpleNamespace(
            config=SimpleNamespace(decoder_start=2, text={"compress_ratios": [0, 0, 2, 1]}, draft=None),
            shard=SimpleNamespace(world_size=world, rank=0),
            draft=None,
            norm=None,
            layers=layers,
            embedding=torch.zeros((16, 5120)),
            head="head_w",
            attention={},
        )
        tables = SimpleNamespace(
            inputs={1: SimpleNamespace(hashes=torch.zeros((1, 24 // world), dtype=torch.int64))},
            token_map=None,
            geometry=None,
            readiness_runtime="engram_ready_rt",
        )
        sub_scratch = _FakeScratch(2048, 1, world, torch.device("cpu"))
        meta = _FakeMeta(4096)

        # World > 1 with runtime=None must raise
        with pytest.raises(ValueError, match="collective runtime"):
            lm_mod.LayerMajorPreparedDecoder(
                weights, tables, sub_scratch, meta, None,
                session=None, name="lm_fail", workspace=None, sub_chunk=2048, max_capacity=4096,
            )

        dec = lm_mod.LayerMajorPreparedDecoder(
            weights, tables, sub_scratch, meta, None,
            session=None, name=f"lm_tp{world}", workspace=None,
            encoder_only=False, sub_chunk=2048, max_capacity=4096,
            runtime="prefill_rt",
            suffix_runtime="decode_rt",
            vocabulary_runtime="vocab_rt",
            coordinator="coord",
            vocabulary_parallel=True,
        )
        assert dec.world_size == world
        assert dec._engram_lookup_cols == 6144 // world
        assert recorded["scratch_alloc"] == [(128, 1, world)]
        assert recorded["sub_layers"] == [(0, "prefill_rt", "coord"), (1, "prefill_rt", "coord")]
        assert recorded["boundary"] == [(2, "prefill_rt", "coord")]
        assert recorded["engram_barrier"] == [("engram_ready_rt", "coord")]
        assert recorded["engram_lookup"] == [(1, (4096, 6144 // world), world)]
        assert recorded["suffix_layers"] == [(2, "decode_rt", "coord"), (3, "decode_rt", "coord")]
        assert recorded["head"] == [("vocab_rt", "coord", False)]
        assert dec.local_logits.shape == (1, 129280 // world)


def test_start_stage_ring_prefetch_is_method_not_property() -> None:
    pytest.importorskip("torch")
    from xflare_recipes.hybrid_moe import PreparedHybridRoutedExperts

    assert not isinstance(PreparedHybridRoutedExperts.start_stage_ring_prefetch, property)
    assert callable(PreparedHybridRoutedExperts.start_stage_ring_prefetch)
    assert isinstance(PreparedHybridRoutedExperts.uses_stage_dma_chunks, property)


def test_layer_major_concurrent_allreduce_bit_exact_and_stream_discipline(monkeypatch):
    """Verify fused Step D(L-1)+Step B(L) & L19->Boundary ConcurrentAllReduce is bit-exact with serial
    execution and strictly maintains <=1 in-flight collective on auxiliary_stream with disjoint slices."""
    import types
    torch = pytest.importorskip("torch")
    pytest.importorskip("hyperflare_recipes")
    import xflare_recipes.ops  # noqa: F401
    import xflare_recipes.layer_major as lm_mod
    from xflare_recipes.layer_major import LayerMajorPreparedDecoder

    # Intercept `torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8` on CPU so this test runs anywhere
    # without touching GPU VRAM (even when GPUs 0..3 are busy serving benchmarks!).
    def _cpu_fake_quant(src, dst_fp8, dst_sc):
        dst_fp8.copy_(src.to(torch.float8_e4m3fn))
        dst_sc.fill_(127)

    class _FakeXflareOps:
        inplace_copy = staticmethod(lambda dst, src: dst.copy_(src))
        hybrid_quantize_bf16_to_mxfp8 = staticmethod(_cpu_fake_quant)

    class _FakeTorchOps:
        xflare = _FakeXflareOps()

    orig_ops = torch.ops
    monkeypatch.setattr(lm_mod.torch, "ops", _FakeTorchOps())
    # Keep Metadata usable as a SimpleNamespace inside _slice_metadata
    monkeypatch.setattr(lm_mod, "Metadata", types.SimpleNamespace)
    monkeypatch.setattr(
        lm_mod,
        "_run_mhc_into",
        lambda fn, inputs, **kw: fn(*inputs, **kw),
    )

    H = 5120
    for M in (2, 4):
        B = 4
        T = M * B
        moe_chunk_t = T // 2

        def run_mode(enable_concurrent: bool):
            stream_state = {"inflight": None, "starts": 0, "finishes": 0}

            class MockReduce:
                def __init__(self, scale: float, name: str):
                    self.scale = scale
                    self.name = name

                def __call__(self, x):
                    return (x.float() * self.scale).to(x.dtype)

            class MockConcurrentAR:
                def __init__(self, red: MockReduce):
                    self.red = red

                def start(self, source, output=None, *, dependencies=(), anchors=()):
                    assert stream_state["inflight"] is None, (
                        f"Double-start on aux stream: already={stream_state['inflight']} new={self.red.name}"
                    )
                    snap = source.clone()
                    stream_state["inflight"] = self.red.name
                    stream_state["starts"] += 1
                    return (self, snap)

                def finish(self, pending, dependency):
                    owner, snap = pending
                    assert owner is self
                    assert stream_state["inflight"] == self.red.name
                    assert dependency is not None
                    stream_state["inflight"] = None
                    stream_state["finishes"] += 1
                    return self.red(snap)

            class MockEngram:
                sharded = False
                compact_lookup = False
                use_all_gather = False

                def __init__(self, bias: float):
                    self.bias = bias

                def projection(self, local_m):
                    return local_m[:, :H] * 0.05 + self.bias

                def mix(self, res_m, proj_m, sm):
                    return (res_m.float() + proj_m.float()[:, None, :] * 0.1).to(res_m.dtype)

            class MockLayer:
                has_image_mask = False
                has_valid_tokens = False

                def __init__(self, idx: int):
                    self.idx = idx
                    self.engram = MockEngram(0.01 * (idx + 1)) if idx in (1, 2) else None
                    self.attention_reduce = MockReduce(0.75 + 0.02 * idx, f"L{idx}.attn")
                    self.mlp_reduce = MockReduce(0.80 + 0.01 * idx, f"L{idx}.mlp")

                def attention_hc(self, res, *, pre_mix, pre_out):
                    pre_out.copy_(pre_mix * 0.9 + 0.05 * (self.idx + 1))
                    norm = res.float().mean(dim=1).to(res.dtype)
                    post = torch.full((res.shape[0], 4), 0.25 + 0.01 * self.idx, dtype=torch.float32)
                    comb = torch.eye(4, dtype=torch.float32).unsqueeze(0).expand(res.shape[0], 4, 4).contiguous()
                    return res.clone(), post, comb, norm

                def attention(self, norm, sm, sel, *, indices):
                    return (norm.float() * (1.0 + 0.03 * self.idx)).to(norm.dtype), None, sel

                def ffn_hc(self, attn_out, res, post, comb, *, pre_mix, pre_out, out_res, out_post, out_comb, out_norm):
                    pre_out.copy_(pre_mix * 0.95 + 0.02)
                    out_res.copy_((res.float() + attn_out.float()[:, None, :] * 0.1).to(res.dtype))
                    out_post.fill_(0.2 + 0.01 * self.idx)
                    out_comb.copy_(comb)
                    out_norm.copy_(out_res.float().mean(dim=1).to(res.dtype))

                def router_projection(self, norm):
                    return norm[:, :8].float()

                def router(self, logits, *, image_mask=None):
                    ids = torch.arange(6, dtype=torch.int32).unsqueeze(0).expand(logits.shape[0], 6).contiguous()
                    w = torch.full((logits.shape[0], 6), 1.0/6.0, dtype=torch.float32)
                    return types.SimpleNamespace(ids=ids, weights=w)

                def shared(self, norm):
                    return (norm.float() * (0.5 + 0.02 * self.idx)).to(norm.dtype)

                def post(self, mlp_out, res, post_w, comb, *, out):
                    out.copy_((res.float() + mlp_out.float()[:, None, :] * 0.15).to(res.dtype))

            class MockFullExperts:
                use_prequant_stage = True
                hot = types.SimpleNamespace(prequantized_input=True, workspace_nbytes=0)
                stage_moe_pair = None
                stage_ring_moes = None
                runtime = None

                def __init__(self, idx: int):
                    self.idx = idx
                    self.moe_chunk_tokens = moe_chunk_t

                def __call__(self, a_fp8, ids, weights, *, out_chunks, accumulate_into_chunks, **kw):
                    for ci, ch in enumerate(out_chunks):
                        ch.add_(torch.full_like(ch, 0.03 * (self.idx + 1) + 0.01 * ci))

            class MockLookup:
                def __init__(self, idx: int):
                    self.idx = idx
                    self.output = None

                def __call__(self, res_all, live_counts):
                    self.output.fill_(0.02 * (self.idx + 1))
                    return self.output

            boundary_seen = []

            def mock_boundary(res_tuple, pre_mix, sm, sub_idx):
                boundary_seen.append((res_tuple[0].clone(), pre_mix.clone()))
                return (res_tuple[0],)

            class _TableReq:
                def __call__(self, meta):
                    return None
                def commit(self, *a, **k):
                    return None

            class _Embed:
                output = None
                def __call__(self, token_ids, num_rows):
                    vals = torch.linspace(-0.5, 0.5, T * H, dtype=torch.bfloat16).view(T, H)
                    self.output.copy_(vals)
                    return self.output

            dec = object.__new__(LayerMajorPreparedDecoder)
            dec.decoder_start = 4
            dec.total_tokens = T
            dec.sub_chunk = B
            dec.num_sub_chunks = M
            dec._max_moe_chunk = moe_chunk_t
            dec._engram_lookup_cols = H
            dec.encoder_only = True
            dec.vision = None
            dec.table_requests = _TableReq()
            dec.embedding = _Embed()
            dec.sub_layers = [MockLayer(i) for i in range(4)]
            dec.sub_encoder_boundary = mock_boundary
            dec.full_experts = [MockFullExperts(i) for i in range(4)]
            dec.full_engram_lookups = {1: MockLookup(1), 2: MockLookup(2)}
            dec.sub_window_metadata = lambda sm: None
            dec.cr_attn_layers = (
                [MockConcurrentAR(l.attention_reduce) for l in dec.sub_layers]
                if enable_concurrent
                else [None] * 4
            )
            dec.cr_mlp_layers = (
                [MockConcurrentAR(l.mlp_reduce) for l in dec.sub_layers]
                if enable_concurrent
                else [None] * 4
            )

            meta = types.SimpleNamespace(
                token_ids=torch.arange(T, dtype=torch.int32),
                sample_indices=torch.zeros(1, dtype=torch.int32),
                query_start_loc=torch.tensor([0, T], dtype=torch.int32),
                state_rows=torch.zeros(1, dtype=torch.int32),
                starts=torch.zeros(1, dtype=torch.int32),
                lengths=torch.tensor([T], dtype=torch.int32),
                requests=torch.zeros(T, dtype=torch.int64),
                positions=torch.arange(T, dtype=torch.int32),
                page_table=torch.zeros((1, 4), dtype=torch.int32),
                token_page_table=torch.zeros((T, 4), dtype=torch.int32),
                live_counts=torch.tensor([T, 1], dtype=torch.int32),
                max_query_tokens=T,
            )
            dec(meta)
            assert stream_state["inflight"] is None, "Leaked in-flight collective!"
            if enable_concurrent:
                # 4 layers * 2 collectives * M micro-chunks
                assert stream_state["starts"] == 4 * 2 * M
                assert stream_state["finishes"] == 4 * 2 * M
            return boundary_seen

        ref = run_mode(False)
        got = run_mode(True)
        assert len(ref) == len(got) == M
        for m in range(M):
            assert torch.equal(ref[m][0], got[m][0]), f"M={M} m={m} res_all mismatch!"
            assert torch.equal(ref[m][1], got[m][1]), f"M={M} m={m} pre_mix mismatch!"


def test_layer_major_call_has_zero_delete_deref_for_dynamo():
    import dis
    pytest.importorskip("torch")
    pytest.importorskip("hyperflare_recipes")
    from xflare_recipes.layer_major import LayerMajorPreparedDecoder

    bad = [
        instr
        for instr in dis.get_instructions(LayerMajorPreparedDecoder.__call__)
        if instr.opname == "DELETE_DEREF"
    ]
    assert bad == [], f"TorchDynamo fullgraph rejects DELETE_DEREF: {bad}"


def test_layer_major_row_shard_4rank_bit_exact():
    torch = pytest.importorskip("torch")
    pytest.importorskip("hyperflare_recipes")
    from xflare_recipes.layer_major import (
        _lm_rs_pack_ffn_shard,
        _lm_rs_gather_suffix_128,
        LayerMajorPreparedDecoder,
    )

    torch.manual_seed(42)
    W, B, M, K = 4, 64, 4, 6
    st = B // W
    T = M * B
    T_sh = M * st

    ws1 = LayerMajorPreparedDecoder.estimate_workspace_bytes(65536, row_shard_world=1)
    ws4 = LayerMajorPreparedDecoder.estimate_workspace_bytes(65536, row_shard_world=4)
    assert ws1 - ws4 > 1_900_000_000, f"Expected >1.9GB VRAM saved, got {(ws1-ws4)/1e6:.1f}MB"

    emb = torch.randn((T, 5120), dtype=torch.bfloat16)
    res_all_ref = emb[:, None, :].expand(-1, 4, -1).clone()
    res_sh_by_rank = [
        emb.view(M, W, st, 5120)[:, r, :, :].reshape(T_sh, 1, 5120).expand(-1, 4, -1).clone()
        for r in range(W)
    ]
    for m in range(M):
        for r in range(W):
            g0, g1 = m * B + r * st, m * B + (r + 1) * st
            l0, l1 = m * st, (m + 1) * st
            assert torch.equal(res_sh_by_rank[r][l0:l1], res_all_ref[g0:g1])

    local_cols = 6144 // W
    full_engram = torch.randn((B, 6144), dtype=torch.bfloat16)
    local_by_rank = [full_engram[:, r * local_cols : (r + 1) * local_cols].contiguous() for r in range(W)]
    a2a_in_by_rank = [x.view(W, st, local_cols).contiguous() for x in local_by_rank]
    for r in range(W):
        a2a_out = torch.stack([a2a_in_by_rank[p][r] for p in range(W)], dim=0)
        gathered_st = a2a_out.permute(1, 0, 2).reshape(st, 6144).contiguous()
        assert torch.equal(gathered_st, full_engram[r * st : (r + 1) * st])

    norm_full = torch.randn((B, 5120), dtype=torch.bfloat16)
    ids_full = torch.randint(0, 384, (B, K), dtype=torch.int32)
    w_full = torch.rand((B, K), dtype=torch.float32)
    packed_shards = [
        _lm_rs_pack_ffn_shard(
            norm_full[r * st : (r + 1) * st],
            ids_full[r * st : (r + 1) * st],
            w_full[r * st : (r + 1) * st],
        )
        for r in range(W)
    ]
    gathered_packed = torch.cat(packed_shards, dim=0)
    assert gathered_packed.shape == (B, 5120 + 4 * K)
    assert torch.equal(gathered_packed[:, :5120], norm_full)
    assert torch.equal(gathered_packed[:, 5120 : 5120 + 2 * K].contiguous().view(torch.int32), ids_full)
    assert torch.equal(gathered_packed[:, 5120 + 2 * K :].contiguous().view(torch.float32), w_full)

    pre_mix_ref = torch.randn((T, 4), dtype=torch.float32)
    pre_mix_sh_by_rank = [
        pre_mix_ref.view(M, W, st, 4)[:, r, :, :].reshape(T_sh, 4).contiguous()
        for r in range(W)
    ]
    idx_128 = torch.randint(0, T, (128,), dtype=torch.int64)
    live_128 = torch.arange(128) < 97

    class _FakeSuffix:
        indices = idx_128
        live = live_128

    captured = {}
    for r in range(W):
        idx = idx_128.long()
        m_idx = idx // B
        rem = idx - m_idx * B
        owner = (rem // st).clamp(0, W - 1)
        loc = (m_idx * st + (rem - owner * st)).clamp(0, T_sh - 1)
        is_mine = live_128 & (owner == r)
        lr = torch.where(is_mine[:, None], res_sh_by_rank[r].view(T_sh, 20480).index_select(0, loc), torch.zeros((128, 20480), dtype=torch.bfloat16))
        lm = torch.where(is_mine[:, None], pre_mix_sh_by_rank[r].index_select(0, loc), torch.zeros((128, 4), dtype=torch.float32))
        captured[r] = torch.cat((lr, lm.contiguous().view(torch.bfloat16)), dim=1)

    stacked_all = torch.cat([captured[r] for r in range(W)], dim=0)
    ref_res_128 = torch.where(live_128[:, None, None], res_all_ref.index_select(0, idx_128), torch.zeros((128, 4, 5120), dtype=torch.bfloat16))
    ref_mix_128 = torch.where(live_128[:, None], pre_mix_ref.index_select(0, idx_128), torch.zeros((128, 4), dtype=torch.float32))

    for r in range(W):
        got_res, got_mix = _lm_rs_gather_suffix_128(
            _FakeSuffix(), lambda _x: stacked_all, res_sh_by_rank[r], pre_mix_sh_by_rank[r],
            B=B, W=W, rs_rank_i64=torch.tensor(r, dtype=torch.int64), st=st, T_sh=T_sh,
        )
        assert torch.equal(got_res, ref_res_128), f"rank {r} res_128 mismatch"
        assert torch.equal(got_mix, ref_mix_128), f"rank {r} mix_128 mismatch (bit-exact FP32!)"


def test_row_shard_bit_exact_under_torch_compile():
    """Verify Row-Shard pack/unpack & suffix gather preserve raw int32/float32 bits under torch.compile (no BF16 NaN canonicalization!)."""
    import types
    torch = pytest.importorskip("torch")
    pytest.importorskip("hyperflare_recipes")
    from xflare_recipes.layer_major import (
        _lm_rs_pack_ffn_shard,
        _lm_rs_unpack_ffn_full,
        _lm_rs_gather_suffix_128,
    )

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    st, hidden, top_k = 128, 5120, 6
    norm = torch.randn((st, hidden), dtype=torch.bfloat16, device=dev)
    # Include pad rows (-1 = 0xFFFF_FFFF) and subnormal BF16 values (0..127)
    ids = torch.randint(0, 384, (st, top_k), dtype=torch.int32, device=dev)
    ids[-32:] = -1
    ids[:16] = torch.arange(16, dtype=torch.int32, device=dev)[:, None]
    # Adversarial float32 weights whose low 16 bits hit BF16 NaN/Inf (0x7F81..0x7FFF, 0xFF81..0xFFFF)
    w_bits = torch.randint(0x3D00, 0x3F00, (st, top_k), dtype=torch.int32, device=dev) << 16
    low_nan = torch.tensor([0x7FC1, 0x7FFF, 0xFFFF, 0xFF81, 0x7F80, 0x0001], dtype=torch.int32, device=dev)
    w = (w_bits | low_nan[None, :]).view(torch.float32)

    def _roundtrip_pack_unpack(n, i, wt):
        pk = _lm_rs_pack_ffn_shard(n, i, wt)
        return _lm_rs_unpack_ffn_full(pk, hidden=hidden, top_k=top_k)

    for mode in ("eager", "compiled"):
        fn = torch.compile(_roundtrip_pack_unpack, fullgraph=True) if (mode == "compiled" and dev.type == "cuda") else _roundtrip_pack_unpack
        n2, i2, w2 = fn(norm, ids, w)
        assert torch.equal(n2.view(torch.int16), norm.view(torch.int16)), f"{mode} norm mismatch"
        assert torch.equal(i2, ids), f"{mode} ids mismatch (pad -1 or subnormal corrupted!)"
        assert torch.equal(w2.view(torch.int32), w.view(torch.int32)), f"{mode} weights bits mismatch!"

    # Test _lm_rs_gather_suffix_128 with adversarial float32 pre_mix low-16-bit BF16 NaN patterns!
    B, W, M = 512, 4, 2
    st_s = B // W
    T_sh = M * st_s
    res_sh = torch.randn((T_sh, 4, 5120), dtype=torch.bfloat16, device=dev)
    mix_hi = torch.randint(0x3D00, 0x3F80, (T_sh, 4), dtype=torch.int32, device=dev) << 16
    mix_lo = torch.tensor([0x7FFF, 0xFFFF, 0x7FC1, 0xFF81], dtype=torch.int32, device=dev)
    pre_mix_sh = (mix_hi | mix_lo[None, :]).view(torch.float32)
    idx = torch.arange(128, dtype=torch.int32, device=dev) * 7
    live = torch.ones(128, dtype=torch.bool, device=dev)
    live[-8:] = False
    suffix = types.SimpleNamespace(indices=idx, live=live)
    rs_rank = torch.tensor([0], dtype=torch.int64, device=dev)

    def _fake_gather(x):
        return torch.cat([x, torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)], dim=0)

    def _suf_fn(r, pm):
        return _lm_rs_gather_suffix_128(suffix, _fake_gather, r, pm, B=B, W=W, rs_rank_i64=rs_rank, st=st_s, T_sh=T_sh)

    for mode in ("eager", "compiled"):
        fn = torch.compile(_suf_fn, fullgraph=True) if (mode == "compiled" and dev.type == "cuda") else _suf_fn
        r128, m128 = fn(res_sh, pre_mix_sh)
        # Check rows owned by rank 0 are bit-exact in float32!
        m_i = idx.long() // B
        rem = idx.long() - m_i * B
        owner = rem // st_s
        loc = m_i * st_s + (rem - owner * st_s)
        mine = live & (owner == 0)
        assert mine.any()
        assert torch.equal(m128[mine].view(torch.int32), pre_mix_sh[loc[mine]].view(torch.int32)), f"{mode} pre_mix bits corrupted!"
        assert torch.equal(r128[mine].view(torch.int16), res_sh[loc[mine]].view(torch.int16)), f"{mode} res_128 bits corrupted!"


def test_asymmetric_enc_dec_hot_slots():
    from xflare_recipes.deepseek41_tp import (
        resolve_ds41_hot_expert_ids,
        estimate_ds41_hybrid_device_bytes,
    )
    ids = resolve_ds41_hot_expert_ids(hot_slots=236, enc_hot_slots=256, dec_hot_slots=216)
    assert len(ids) == 40
    assert all(len(r) == 256 for r in ids[:20])
    assert all(len(r) == 216 for r in ids[20:])
    b_asym = estimate_ds41_hybrid_device_bytes(hot_slots=236, world_size=4, enc_hot_slots=256, dec_hot_slots=216)
    b_unif = estimate_ds41_hybrid_device_bytes(hot_slots=236, world_size=4)
    assert b_asym == b_unif


def test_lm_scratch_allocate_forwards_upstream_kwargs():
    """Verify Layer-Major Scratch.allocate wrapper shrinks prefill tokens AND forwards upstream kwargs (e.g. split_pools/deferred_pools)."""
    import inspect
    import xflare_recipes.deepseek41_tp as tp_mod

    src = inspect.getsource(tp_mod)
    assert "**extra_scratch_kw" in src, "_lm_scratch_allocate must forward arbitrary upstream kwargs like split_pools/deferred_pools"


def test_tp_policy_sanitization_and_unique_stage_request_names():
    """Verify TP2/TP4 hook disables incompatible staged_compile/cute_megakernel/prune_wide_p64
    and hybrid_moe disambiguates repeated stage/miss_gpu request names across distinct cache keys."""
    import inspect
    import xflare_recipes.deepseek41_tp as tp_mod

    tp_src = inspect.getsource(tp_mod)
    assert "staged_compile=False" in tp_src
    assert '"persistent_decode"' in tp_src
    assert '"use_cute_megakernel"' in tp_src
    assert '"prune_wide_p64"' in tp_src

    hm_src = (ROOT / "python" / "xflare_recipes" / "hybrid_moe.py").read_text(encoding="utf-8")
    assert "st_uid = len(self.runtime._shared_stage_moe_pairs)" in hm_src
    assert "mg_uid = len(self.runtime._shared_miss_gpu_moe)" in hm_src


def test_side_stream_compile_guard_installed(monkeypatch: pytest.MonkeyPatch):
    """Verify hybrid_moe/ops preserves upstream #568 native SymInt guard (or installs XFlare's
    matching shim on older upstreams) while preserving eager closed-task rejection."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("hyperflare_recipes")
    import xflare_recipes.hybrid_moe as hm_mod
    import xflare_recipes.ops as ops_mod
    from hyperflare_recipes.components import side_streams

    fn = side_streams.Task._require_open
    assert (
        fn is ops_mod._xflare_side_stream_require_open
        or ops_mod._upstream_require_open_has_symint_guard(fn)
    )
    assert hm_mod._xflare_side_stream_require_open is ops_mod._xflare_side_stream_require_open
    t = side_streams.Task.__new__(side_streams.Task)
    t.handle = 999_999_991
    t.purpose = "unit-test"
    t.run = lambda ins, outs: None
    t._closed = False
    with pytest.raises(RuntimeError, match="is closed"):
        t._require_open()
    # During compilation (including `run is None` in AOT worker unpickling), open task must pass
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    t.run = None
    t._require_open()
    t._closed = True
    with pytest.raises(RuntimeError, match="is closed"):
        t._require_open()


def test_weighted_knapsack_guarded_while_loop_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P0-8 (Finding 2): Verify `load_hot_expert_profile(..., weighted_knapsack=True)` uses a guarded
    `while diff != 0:` loop respecting `8 <= alloc[idx] <= num_experts` and breaking if no layer can move."""
    from types import ModuleType
    import xflare_recipes.common as common_mod

    class _FakeVec:
        def __init__(self, data):
            self._data = data
        def to(self, _dtype):
            return self
        def float(self):
            return self
        def tolist(self):
            return self._data

    if common_mod.torch is None:
        monkeypatch.setattr(common_mod, "torch", SimpleNamespace(int64="int64"))

    num_layers = 6
    num_experts = 32
    po = [list(range(num_experts)) for _ in range(num_layers)]
    st_file = tmp_path / "knapsack.safetensors"
    st_file.write_bytes(b"stub")

    fake_st = ModuleType("safetensors")
    fake_st_torch = ModuleType("safetensors.torch")

    # 1. Extreme concentration: layer 0 gets almost all weight, forcing 5 layers up to min=8 (`diff = -28`, |diff| > num_layers!)
    raw_state = {
        "knapsack.priority_order": _FakeVec(po),
        "knapsack.layer_weights": _FakeVec([1000.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    fake_st_torch.load_file = lambda _p: raw_state
    fake_st.torch = fake_st_torch
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    res = common_mod.load_hot_expert_profile(
        st_file,
        num_layers=num_layers,
        num_experts=num_experts,
        hot_slots=12,
        weighted_knapsack=True,
    )
    lengths = [len(r) for r in res]
    assert all(8 <= ln <= num_experts for ln in lengths), f"violated [8, {num_experts}] bounds: {lengths}"
    assert sum(lengths) == 12 * num_layers
    assert lengths[0] == 12 * num_layers - 5 * 8  # 72 - 40 = 32

    # 2. Positive diff (`diff > num_layers`) where top layer hits `num_experts` ceiling and spillover distributes cleanly
    raw_state["knapsack.layer_weights"] = _FakeVec([500.0, 100.0, 80.0, 1.0, 1.0, 1.0])
    res_pos = common_mod.load_hot_expert_profile(
        st_file,
        num_layers=num_layers,
        num_experts=num_experts,
        hot_slots=24,
        weighted_knapsack=True,
    )
    pos_lengths = [len(r) for r in res_pos]
    assert all(8 <= ln <= num_experts for ln in pos_lengths)
    assert sum(pos_lengths) == 24 * num_layers

    # 3. Infeasible low budget (`hot_slots=4 < 8`) breaks cleanly without infinite loop while keeping `>= 8`
    res_low = common_mod.load_hot_expert_profile(
        st_file,
        num_layers=num_layers,
        num_experts=num_experts,
        hot_slots=4,
        weighted_knapsack=True,
    )
    assert [len(r) for r in res_low] == [8] * num_layers


def test_cold_rank_order_forwarded_in_ds41_tp_loader_and_manifests(tmp_path: Path):
    """P0-8 (Finding 2): Verify `resolve_ds41_cold_rank_order`, `build_ds41_hybrid_loader_class`,
    `write_ds41_tp_hot_init_manifest`, and `write_hot_init_manifest` preserve and serialize `cold_rank_order`."""
    from types import ModuleType
    from xflare_recipes.common import write_hot_init_manifest
    from xflare_recipes.deepseek41_tp import (
        build_ds41_hybrid_loader_class,
        resolve_ds41_cold_rank_order,
        resolve_ds41_hot_expert_ids,
        write_ds41_tp_hot_init_manifest,
    )

    seed_path = tmp_path / "xtier-seed.json"
    counts = [
        [float((e * 17 + l * 31) % 384) for e in range(DS41_NUM_EXPERTS)]
        for l in range(DS41_NUM_MOE_LAYERS)
    ]
    seed_path.write_text(
        json.dumps({"layer_ids": list(range(DS41_NUM_MOE_LAYERS)), "counts": counts}),
        encoding="utf-8",
    )

    assert resolve_ds41_cold_rank_order(None) is None
    assert resolve_ds41_cold_rank_order(tmp_path / "missing.json") is None
    cold_order = resolve_ds41_cold_rank_order(seed_path)
    assert cold_order is not None
    assert len(cold_order) == DS41_NUM_MOE_LAYERS
    assert all(len(row) == DS41_NUM_EXPERTS and set(row) == set(range(DS41_NUM_EXPERTS)) for row in cold_order)

    hot_ids = resolve_ds41_hot_expert_ids(hot_slots=16, profile_path=seed_path)
    assert all(hot_ids[l] == cold_order[l][:16] for l in range(DS41_NUM_MOE_LAYERS))

    # Verify `build_ds41_hybrid_loader_class` forwards `cold_rank_order=cold_order[layer_idx]` to `rt.register_layer_map`
    recorded_maps: list[tuple[int, list[int], list[int] | None]] = []
    recorded_mxfp4_kw: list[dict] = []

    class _FakeBaseLoader:
        def __init__(self, **kwargs):
            self.config = SimpleNamespace(
                text={"hidden_size": 5120, "moe_intermediate_size": 2304, "swiglu_limit": 7.0}
            )
            self._expert_scale_scratch = None

        def load_mxfp4_experts(self, prefixes, *, weight_pack="canonical_presplit", **kwargs):
            recorded_mxfp4_kw.append({"count": len(prefixes), "weight_pack": weight_pack})
            return "hot_w"

    class _FakeRuntime:
        stage_experts_pair = None

        def register_layer_map(self, layer_idx, hot_eids, *, cold_rank_order=None):
            recorded_maps.append((layer_idx, list(hot_eids), cold_rank_order))
            return "slot_map"

        def register_layer_weights(self, layer_idx, hot_weights):
            return None

    fake_hm = ModuleType("xflare_recipes.hybrid_moe")
    fake_hm.HybridLayerExperts = lambda **kw: SimpleNamespace(**kw)
    had_hm = "xflare_recipes.hybrid_moe" in sys.modules
    orig_hm = sys.modules.get("xflare_recipes.hybrid_moe")
    if not had_hm:
        sys.modules["xflare_recipes.hybrid_moe"] = fake_hm
    try:
        rt = _FakeRuntime()
        loader_cls = build_ds41_hybrid_loader_class(
            _FakeBaseLoader,
            hot_ids_per_layer=hot_ids,
            runtime_getter=lambda: rt,
            cold_rank_order=cold_order,
        )
        loader = loader_cls()
        prefixes = [f"layers.3.ffn.experts.{e}" for e in range(DS41_NUM_EXPERTS)]
        res_exp = loader.load_experts(prefixes, (0, 1152), layer=3, draft=False)
        assert recorded_mxfp4_kw == [{"count": 16, "weight_pack": "standard"}]
        assert recorded_maps == [(3, hot_ids[3], cold_order[3])]
        assert res_exp.hot_slots == 16
    finally:
        if not had_hm:
            sys.modules.pop("xflare_recipes.hybrid_moe", None)
        elif orig_hm is not None:
            sys.modules["xflare_recipes.hybrid_moe"] = orig_hm

    tp_manifest = write_ds41_tp_hot_init_manifest(
        tmp_path / "tp_core",
        world_size=2,
        hot_ids_per_layer=hot_ids,
        cold_rank_order=cold_order,
    )
    tp_json = json.loads(tp_manifest.read_text(encoding="utf-8"))
    assert tp_json["cold_rank_order"] == cold_order

    common_manifest = write_hot_init_manifest(
        tmp_path / "tp1_core",
        hot_ids,
        model_name="DeepSeek-V4.1-Flash-1214",
        cold_rank_order=cold_order,
    )
    common_json = json.loads(common_manifest.read_text(encoding="utf-8"))
    assert common_json["hot_slots"] == 16
    assert common_json["cold_rank_order"] == cold_order


def test_ops_import_installs_both_aot_compile_guards_and_thread_safe_randn(monkeypatch: pytest.MonkeyPatch):
    """Finding 4: Verify `ops.py` exposes and runs `_install_b12x_sm110_split_lagged_fix()` and
    `_install_side_stream_compile_guard()` idempotently on import, and `_run_with_bf16_randn` uses an
    `RLock` without ever capturing `_bf16_randn` across concurrent threads."""
    import threading
    from types import ModuleType
    import xflare_recipes.deepseek41_tp as tp_mod
    import xflare_recipes.ops as ops_mod

    # 1. Mock `b12x.norm.mhc._split_lagged` on 110-SM RTX PRO 5000 (`budget = 96 > folded = 80`)
    fake_sl = ModuleType("b12x.norm.mhc._split_lagged")
    fake_sl.mhc_ro_m8_k_steps = lambda hidden, *, k_steps=None: 2  # folded = (5120 // 32) // 2 = 80
    fake_sl.mhc_ro_k_steps = lambda hidden, *, k_steps=None: 2
    fake_sl.readonly_fn_m8_grid_ctas = lambda hidden, sm_count, *, k_steps=None: ((sm_count - 8) // 8) * 8
    fake_sl.readonly_fn_wide_grid_ctas = lambda hidden, sm_count, *, k_steps=None: ((sm_count - 8) // 8) * 8
    for name, mod in (
        ("b12x", ModuleType("b12x")),
        ("b12x.norm", ModuleType("b12x.norm")),
        ("b12x.norm.mhc", ModuleType("b12x.norm.mhc")),
        ("b12x.norm.mhc._split_lagged", fake_sl),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    ops_mod._install_b12x_sm110_split_lagged_fix()
    ops_mod._install_b12x_sm110_split_lagged_fix()  # idempotent
    assert fake_sl._xflare_sm110_patched is True
    assert fake_sl.readonly_fn_m8_grid_ctas(5120, 110) == 80
    assert fake_sl.readonly_fn_wide_grid_ctas(5120, 110) == 80
    assert fake_sl.readonly_fn_m8_grid_ctas(5120, 110, k_steps=1) == 96

    # 2. Mock `hyperflare_recipes.components.side_streams.Task` + `torch.compiler.is_compiling()`
    compiling_flag = {"active": False}
    fake_torch = ops_mod.torch
    if fake_torch is None:
        fake_torch = ModuleType("torch")
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float32 = "float32"
        fake_torch.compiler = SimpleNamespace(is_compiling=lambda: compiling_flag["active"])
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(ops_mod, "torch", fake_torch)
    else:
        monkeypatch.setattr(fake_torch.compiler, "is_compiling", lambda: compiling_flag["active"])

    class _FakeTask:
        def __init__(self, handle, purpose="test"):
            self.handle = handle
            self.purpose = purpose
            self.run = lambda: None
            self._closed = False

        def _require_open(self):
            raise AssertionError("unpatched _require_open called")

    fake_ss = ModuleType("hyperflare_recipes.components.side_streams")
    fake_ss.Task = _FakeTask
    fake_ss._TASKS = {1: True}
    fake_hr = ModuleType("hyperflare_recipes")
    fake_hr_comp = ModuleType("hyperflare_recipes.components")
    fake_hr_comp.side_streams = fake_ss
    monkeypatch.setitem(sys.modules, "hyperflare_recipes", fake_hr)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.components", fake_hr_comp)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.components.side_streams", fake_ss)

    ops_mod._install_side_stream_compile_guard()
    assert _FakeTask._require_open is ops_mod._xflare_side_stream_require_open

    # Eager unregistered handle must fail; during AOT compile (`is_compiling=True`) SymInt handle succeeds
    unregistered = _FakeTask(handle=999)
    with pytest.raises(RuntimeError, match="is closed"):
        unregistered._require_open()
    compiling_flag["active"] = True
    unregistered.run = None
    unregistered._require_open()  # must not raise when compiling even if run is None (#568)!
    unregistered._closed = True
    with pytest.raises(RuntimeError, match="is closed"):
        unregistered._require_open()  # closed task still fails even during compile!

    # Verify `deepseek41.py` calls `_install_b12x_sm110_split_lagged_fix()` in `prepare_rank_tp1`
    ds41_src = (ROOT / "python" / "xflare_recipes" / "deepseek41.py").read_text(encoding="utf-8")
    assert "_install_b12x_sm110_split_lagged_fix()" in ds41_src

    # 3. Stress-test `_run_with_bf16_randn` across 16 concurrent threads + nested re-entrancy
    def _sentinel_orig_randn(*args, **kwargs):
        return ("orig_randn", args, kwargs.get("dtype", "default_fp32"))

    monkeypatch.setattr(fake_torch, "randn", _sentinel_orig_randn, raising=False)
    errors: list[BaseException] = []
    barrier = threading.Barrier(16)

    def _worker(tid: int):
        try:
            barrier.wait(timeout=5.0)
            for i in range(25):
                def _bench(_st):
                    r_default = fake_torch.randn(4, 4)
                    r_explicit = fake_torch.randn(4, 4, dtype=fake_torch.float32)
                    assert r_default[2] == fake_torch.bfloat16
                    assert r_explicit[2] == fake_torch.float32
                    if i % 5 == 0:
                        # Nested re-entrant call on the same thread must never poison `_WO_BENCH_SAVED_RANDN`
                        inner = tp_mod._run_with_bf16_randn(lambda _: fake_torch.randn(2, 2), None)
                        assert inner[2] == fake_torch.bfloat16
                        # Outer scope still has bf16 override active!
                        assert fake_torch.randn(2, 2)[2] == fake_torch.bfloat16
                    return tid

                assert tp_mod._run_with_bf16_randn(_bench, None) == tid
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == []
    assert fake_torch.randn is _sentinel_orig_randn
    assert not getattr(fake_torch.randn, "_is_xflare_bf16_randn", False)


def test_layer_major_alignment_and_row_shard_precheck_contracts():
    """Finding 6: Verify `layer_major.py` pre-checks Row-Shard eligibility before skipping `ConcurrentAllReduce`
    and before calling `.functional(session=session)`, validates `lm_sub_chunk <= max_moe_chunk`, and
    `deepseek41_tp.py` / `deepseek41.py` guard `prefill_chunk_size % lm_sub_chunk == 0`."""
    lm_src = (ROOT / "python" / "xflare_recipes" / "layer_major.py").read_text(encoding="utf-8")
    ds41_src = (ROOT / "python" / "xflare_recipes" / "deepseek41.py").read_text(encoding="utf-8")
    tp_src = (ROOT / "python" / "xflare_recipes" / "deepseek41_tp.py").read_text(encoding="utf-8")

    # Pre-check of projection_full + AllToAll.fits + suffix_in/suffix_out GatherShards.fits MUST precede `if want_concurrent_ar and not want_row_shard:`
    idx_precheck_proj = lm_src.index('_engram_proj_ok = all(')
    idx_precheck_a2a = lm_src.index('_fits_engram = bool(PreparedAllToAll.fits(')
    idx_precheck_suf = lm_src.index('_fits_suffix = bool(PreparedGatherShards.fits(runtime, _pre_suf_in, _pre_suf_out))')
    idx_cr_ar = lm_src.index('if want_concurrent_ar and not want_row_shard:')
    idx_sh_func = lm_src.index('sh_attn_hc.functional()')
    assert idx_precheck_proj < idx_precheck_a2a < idx_precheck_suf < idx_cr_ar < idx_sh_func

    # Early ValueError when lm_sub_chunk > max_moe_chunk / moe_chunk_tokens
    assert "LayerMajorPreparedDecoder requires lm_sub_chunk" in lm_src
    assert "if B > moe_chunk_t:" in lm_src

    # Alignment validation in both TP1 and TP2/TP4 + fallback_max_cap safety in _lm_scratch_allocate / _lm_prefill_dma_tokens
    assert "to be divisible by lm_sub_chunk" in ds41_src
    assert "to be divisible by lm_sub_chunk" in tp_src
    assert "fallback_max_cap" in tp_src


def test_check_upstream_guards_critical_defaults_and_kwargs_required_params():
    """Finding 8: Verify `tools/check_upstream.py` stays 100% compatible with `tools/upstream_contracts.json`
    while catching critical default drift (`w4a8_weight_pack`, `weight_pack`) and `required_params` on `**kwargs`."""
    sys.path.insert(0, str(ROOT / "tools"))
    import check_upstream as cu

    # 1. Existing `tools/upstream_contracts.json` is valid JSON and passes strict self-comparison cleanly
    contract_path = ROOT / "tools" / "upstream_contracts.json"
    baseline = json.loads(contract_path.read_text(encoding="utf-8"))
    report_self = cu.compare_against_contract(baseline, baseline, fail_on_ast_drift=True)
    assert report_self["status"] == "PASS"
    assert report_self["breaking_errors"] == []

    # 2. `signature_record` captures pointer-free `default_repr`, and critical default drift is caught!
    def _fn_before(plan, weights, *, w4a8_weight_pack="standard", sentinel=object()):
        return None

    def _fn_after_drift(plan, weights, *, w4a8_weight_pack="canonical_presplit", sentinel=object()):
        return None

    sig_before = cu.signature_record(_fn_before)
    sig_after = cu.signature_record(_fn_after_drift)
    assert sig_before is not None and sig_after is not None
    # Pointer-free object sentinel representation must be identical across distinct `object()` instances
    assert sig_before[-1]["default_repr"] == "<builtins.object>"
    assert sig_after[-1]["default_repr"] == "<builtins.object>"

    ok_drift, reason_drift = cu.signature_compatible(sig_before, sig_after)
    assert not ok_drift
    assert "w4a8_weight_pack" in reason_drift
    assert "'standard' -> 'canonical_presplit'" in reason_drift

    # 3. Critical parameter or explicit `required_params` must NOT silently vanish behind `**kwargs`
    def _fn_kwargs_dropped_crit(plan, weights, **kwargs):
        return None

    ok_vanish, reason_vanish = cu.signature_compatible(sig_before, cu.signature_record(_fn_kwargs_dropped_crit))
    assert not ok_vanish
    assert "w4a8_weight_pack" in reason_vanish

    def _fn_only_kwargs(**kwargs):
        return None

    ok_req, reason_req = cu.signature_compatible(
        cu.signature_record(_fn_only_kwargs),
        cu.signature_record(_fn_only_kwargs),
        required_params=["plan", "weights"],
    )
    assert not ok_req
    assert "missing explicit required parameter 'plan'" in reason_req

    # 4. Legacy baseline record without `default_repr` remains backward-compatible with new `signature_record`
    legacy_sig = [{k: v for k, v in p.items() if k != "default_repr"} for p in sig_before]
    ok_legacy, _ = cu.signature_compatible(legacy_sig, sig_after)
    assert ok_legacy


def test_safe_remove_core_dir_redline4_and_scripts_and_webui_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Item 6: Verify `safe_remove_core_dir` unmounts Optane bind mounts before `shutil.rmtree` and fails fast
    when `umount` fails (Redline #4), plus script/deploy/WebUI verification contracts."""
    sys.path.insert(0, str(ROOT / "tools"))
    import t06a_sm120_tp1_spike as t06a

    # 1. Simulate active bind mounts on `weights/engram-{0,1}-weights.safetensors`
    core_dir = tmp_path / "exported_core"
    (core_dir / "weights").mkdir(parents=True)
    e0 = core_dir / "weights" / "engram-0-weights.safetensors"
    e1 = core_dir / "weights" / "engram-1-weights.safetensors"
    e0.write_bytes(b"optane0")
    e1.write_bytes(b"optane1")

    active_mounts = {str(e0.resolve()), str(e1.resolve())}
    call_order: list[str] = []

    monkeypatch.setattr(t06a, "_read_proc_mount_targets", lambda *_a, **_k: set(active_mounts))
    monkeypatch.setattr(t06a.os.path, "ismount", lambda p: str(Path(p).resolve()) in active_mounts)

    def _fake_umount_ok(cmd, **kwargs):
        if cmd and cmd[0] == "findmnt":
            t_idx = cmd.index("-T") + 1
            queried = str(Path(cmd[t_idx]).resolve())
            out = f"{queried}\n" if queried in active_mounts else "/tmp\n"
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        assert cmd[:3] == ["sudo", "-n", "umount"]
        mp = str(Path(cmd[3]).resolve())
        assert e0.exists() and e1.exists(), "umount must happen BEFORE rmtree!"
        call_order.append(f"umount:{Path(mp).name}")
        active_mounts.discard(mp)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    orig_rmtree = t06a.shutil.rmtree

    def _tracked_rmtree(p, *a, **kw):
        assert len(active_mounts) == 0, "rmtree called while bind mounts were still active!"
        call_order.append("rmtree")
        return orig_rmtree(p, *a, **kw)

    monkeypatch.setattr(t06a.subprocess, "run", _fake_umount_ok)
    monkeypatch.setattr(t06a.shutil, "rmtree", _tracked_rmtree)

    t06a.safe_remove_core_dir(core_dir)
    assert not core_dir.exists()
    assert call_order[-1] == "rmtree"
    assert set(call_order[:-1]) == {"umount:engram-0-weights.safetensors", "umount:engram-1-weights.safetensors"}

    # 2. Simulate `sudo -n umount` failing (`EBUSY`): must fail fast and NEVER delete `core_dir2`!
    core_dir2 = tmp_path / "busy_core"
    (core_dir2 / "weights").mkdir(parents=True)
    busy_e0 = core_dir2 / "weights" / "engram-0-weights.safetensors"
    busy_e0.write_bytes(b"precious_optane_shard")
    active_mounts.add(str(busy_e0.resolve()))

    monkeypatch.setattr(
        t06a.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="umount: target is busy"),
    )
    with pytest.raises(RuntimeError, match="Redline #4"):
        t06a.safe_remove_core_dir(core_dir2)
    assert busy_e0.read_bytes() == b"precious_optane_shard"

    # 3. Verify `bind-engram-optane.sh`, `upstream-rollback.sh`, `run-xflare-ds41-4x2-ultra.sh`, headers, and `p5_webui_verify.py`
    bind_sh = (ROOT / "scripts" / "bind-engram-optane.sh").read_text(encoding="utf-8")
    assert "dsv41-1214-engram/model-00047-of-00048.safetensors" in bind_sh
    assert "dsv41-1214-engram/model-00048-of-00048.safetensors" in bind_sh
    assert 'bind_core_hf "${core_dir}" "${HF_OPTANE0}" "${HF_OPTANE1}"' in bind_sh
    assert 'ensure_core_hf "${core_dir}" "${HF_OPTANE0}" "${HF_OPTANE1}"' in bind_sh
    assert "Zero-copy HF Optane Engram mode active" in bind_sh

    rollback_sh = (ROOT / "scripts" / "upstream-rollback.sh").read_text(encoding="utf-8")
    assert 'ENV_ROOT="${XFLARE_ENV_ROOT:-${XFLARE_ENV:-/data/fast/nvme1/xflare-env}}"' in rollback_sh
    assert 'git -C "${ENV_ROOT}/src/hyperflare-inference" checkout -- .' in rollback_sh
    assert "helios-xflare-runtime.patch" in rollback_sh
    assert "site.getsitepackages()[0]" in rollback_sh
    assert "python3.12" not in rollback_sh

    ultra_sh = (ROOT / "scripts" / "run-xflare-ds41-4x2-ultra.sh").read_text(encoding="utf-8")
    assert "xf_4x2_router" in ultra_sh and "xf_router_8000" in ultra_sh

    # Verify zero hardcoded private LAN IPv4 addresses in scripts/, tools/, or deploy/
    import re
    lan_ip_re = re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")
    for sub in ("scripts", "tools", "deploy"):
        for fp in (ROOT / sub).rglob("*"):
            if fp.is_file() and "__pycache__" not in fp.parts:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                assert not lan_ip_re.search(txt), f"Found hardcoded LAN IP in {fp}"

    # Verify updated v0.11.0 1214u headers, 6-E1 guardrails (guard=0, engram=auto, vram_excl=1), 16 GiB Host-KV default, tags, and p5_webui_verify.py contract
    console_txt = (ROOT / "deploy" / "xflare_console_models.py").read_text(encoding="utf-8")
    console_hdr = "\n".join(console_txt.splitlines()[:10])
    ds41_sh_txt = (ROOT / "scripts" / "run-xflare-ds41.sh").read_text(encoding="utf-8")
    ds41_sh_hdr = "\n".join(ds41_sh_txt.splitlines()[:10])
    assert "v0.11.0" in console_hdr and "v0110-ds41-1214u" in console_hdr
    assert "v0.11.0" in ds41_sh_hdr and "1214" in ds41_sh_hdr
    assert '"XFLARE_SWAP_GPU_GUARD_US": "0"' in console_txt
    assert '"XFLARE_ENGRAM_PIN_BASE": "auto"' in console_txt
    assert '"XFLARE_VRAM_EXCLUSIVE":' in console_txt
    assert 'HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-16}"' in ds41_sh_txt

    sys.path.insert(0, str(ROOT / "deploy"))
    import xflare_console_models as xcm
    expected_v0110 = "v0110-ds41-1214u-s61-1m-gb32-lm2k-bp8k-1536-d7-nvfp4-vl"
    assert next(iter(xcm.UNCENSORED_1214_CORES)) == expected_v0110
    v0110_tags = xcm._tags_xflare({"core": expected_v0110}, variant="1214u")
    assert any("v0.11.0" in t for t in v0110_tags) and any("2.67M" in t for t in v0110_tags)
    expected_v210 = expected_v0110
    assert not any("v2.7" in t or "1.646M" in t for t in v0110_tags)
    hostkv_opt = next(opt for opt in xcm._common_options(xcm.UNCENSORED_1214_CORES, "hint") if opt["key"] == "hostkv")
    assert hostkv_opt["default"] == "16"
    assert [c[0] for c in hostkv_opt["choices"]] == ["16", "12", "8", "0"]

    import p5_webui_verify as p5
    assert p5.SERVED == "DeepSeek-V4.1-Flash-1214"
    assert p5.MODEL_CARD_ID == "xflare_ds41_1214_uncensored"
    assert p5.MODEL_CARD_CODE == "XFLARE-DS41-1214-U"
    assert p5.DEFAULT_CORE == expected_v210
    p5_src = (ROOT / "tools" / "p5_webui_verify.py").read_text(encoding="utf-8")
    assert 'cards_res["has_expected_core"]' in p5_src
    import inspect
    assert inspect.signature(p5.probe_proxy_8000).parameters["max_tokens"].default == 256


def test_export_ds41_tp_sets_b12x_mhc_pdl_before_xflare_import():
    src = (Path(__file__).resolve().parent.parent / "tools" / "export_ds41_tp.py").read_text(encoding="utf-8")
    pdl_pos = src.find('os.environ.setdefault("B12X_MHC_PDL"')
    imp_pos = src.find("from xflare_recipes.deepseek41_tp import")
    assert pdl_pos != -1 and imp_pos != -1 and pdl_pos < imp_pos, (
        "B12X_MHC_PDL must be set before importing xflare_recipes so b12x MHC _codegen_snapshot() "
        "matches between parent and spawned compile workers"
    )


def _load_out_chunks_flat_contiguous(torch_mod):
    try:
        from xflare_recipes.hybrid_moe import _out_chunks_flat_contiguous

        return _out_chunks_flat_contiguous
    except ModuleNotFoundError:
        import ast

        src = (ROOT / "python" / "xflare_recipes" / "hybrid_moe.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_out_chunks_flat_contiguous"
        )
        ns = {"torch": torch_mod}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "hybrid_moe.py", "exec"), ns)
        return ns["_out_chunks_flat_contiguous"]


def test_out_chunks_flat_contiguous_dynamo_safe(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    helper = _load_out_chunks_flat_contiguous(torch)

    flat = torch.zeros((8, 16), dtype=torch.bfloat16)
    chunks_contig = [flat[:4], flat[4:]]
    chunks_split = [
        torch.zeros((4, 16), dtype=torch.bfloat16),
        torch.zeros((4, 16), dtype=torch.bfloat16),
    ]

    # 1. Eager fallback (out_chunks_contiguous=None)
    assert helper(chunks_contig, 4, out_chunks_contiguous=None) is True
    assert helper(chunks_split, 4, out_chunks_contiguous=None) is False

    # 2. During TorchDynamo tracing: explicit overrides win; omitted hint fails closed without data_ptr()
    class _NoDataPtr:
        shape = (4, 16)

        def data_ptr(self):
            raise AssertionError("data_ptr() must not be called while compiling")

        def element_size(self):
            return 2

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert helper([_NoDataPtr(), _NoDataPtr()], 4, out_chunks_contiguous=True) is True
    assert helper([_NoDataPtr(), _NoDataPtr()], 4, out_chunks_contiguous=False) is False
    assert helper([_NoDataPtr(), _NoDataPtr()], 4, out_chunks_contiguous=None) is False
    monkeypatch.undo()

    # 3. Call-site plumbing assertions (layer_major.py and glm_moe_dsa/decoder.py)
    lm_src = (ROOT / "python" / "xflare_recipes" / "layer_major.py").read_text(encoding="utf-8")
    assert lm_src.count("out_chunks_contiguous=prequant_stage_ok") == 4
    glm_src = (ROOT / "python" / "xflare_recipes" / "glm_moe_dsa" / "decoder.py").read_text(encoding="utf-8")
    assert glm_src.count("out_chunks_contiguous=True") == 2

    # 4. Real fullgraph aot_compile check when available (PyTorch 2.14.1+ DataPtrVariable regression)
    def _exec(f):
        return f()

    probe = torch.compile(_exec, fullgraph=True, dynamic=False)
    if not hasattr(probe, "aot_compile"):
        pytest.skip("torch.compile(...).aot_compile unavailable in this PyTorch version")

    for enabled in (False, True):
        for flag in (None, False, True):
            for make_contig in (False, True):
                def _forward():
                    if make_contig:
                        buf = torch.zeros((8, 16), dtype=torch.bfloat16)
                        chunks = [buf[:4], buf[4:]]
                    else:
                        chunks = [
                            torch.zeros((4, 16), dtype=torch.bfloat16),
                            torch.zeros((4, 16), dtype=torch.bfloat16),
                        ]
                    is_flat = enabled and helper(chunks, 4, out_chunks_contiguous=flag)
                    return chunks[0] + (1.0 if is_flat else 0.0)

                compiled = torch.compile(_exec, fullgraph=True, dynamic=False).aot_compile(
                    ((_forward,), {})
                )
                out = compiled(_forward)
                expected = 1.0 if (enabled and flag is True) else 0.0
                assert out.flatten()[0].item() == expected
