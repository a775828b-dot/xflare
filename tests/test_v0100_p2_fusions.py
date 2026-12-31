# SPDX-License-Identifier: Apache-2.0
"""Unit tests for XFlare v0.10.0 `[P1-3]`, `[P2-1]`, and `[P2-2]` CUDA/Python fusions."""

from __future__ import annotations

import os
import struct
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p1_3_persisting_l2_and_pregate_stream():
    from xflare_recipes.ops import (
        configure_persisting_l2,
        get_pregate_stream,
        load_hybrid_ops,
    )

    ext = load_hybrid_ops()
    assert hasattr(ext, "op1_pregate_start")
    assert hasattr(ext, "hybrid_moe_combine_l2_prefetch")
    st1 = get_pregate_stream(0)
    st2 = get_pregate_stream(torch.device("cuda:0"))
    assert st1 is st2
    # Idempotent call succeeds without error
    configure_persisting_l2(0)


def _make_ready_mailbox(device: torch.device) -> torch.Tensor:
    """Create a 8 MiB synthetic XFlareMailbox on GPU with valid magic=0x58464C52 & abi=10."""
    mb = torch.zeros((8 * 1024 * 1024,), dtype=torch.uint8, device=device)
    # AbortLine starts at offset 128 (DoorbellLine=64, DoneLine=64):
    # [0]=abort_flag, [1]=magic (0x58464C52), [2]=abi_version (10)
    hdr = struct.pack("<III", 0, 0x58464C52, 10)
    mb[128 : 128 + 12].copy_(torch.tensor(list(hdr), dtype=torch.uint8, device=device))
    return mb


def _unpack_abort_pad(mb: torch.Tensor) -> tuple[list[int], int, int, int]:
    """Read AbortLine._pad[0..8] at byte offset 128 + 32 = 160."""
    raw = bytes(mb[160 : 160 + 32].cpu().tolist())
    words = struct.unpack("<8I", raw)
    top8 = []
    for j in range(8):
        w = words[j >> 1]
        eid = (w & 0xFFFF) if (j & 1) == 0 else ((w >> 16) & 0xFFFF)
        top8.append(eid)
    layer_id = words[4]
    found = words[5]
    seq = words[7]
    return top8, layer_id, found, seq


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "T,H,E,hot_count",
    [
        (1, 5120, 384, 61),
        (4, 5120, 384, 61),
        (8, 6144, 256, 48),
        (16, 5120, 384, 32),
    ],
)
def test_p2_1_pregate_exact_top8_and_graph_replay(T: int, H: int, E: int, hot_count: int):
    from xflare_recipes.ops import ensure_custom_ops_registered, load_hybrid_ops

    load_hybrid_ops()
    ensure_custom_ops_registered()
    dev = torch.device("cuda:0")
    torch.manual_seed(42 + T + E)

    mb = _make_ready_mailbox(dev)
    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    w_gate = torch.randn((E, H), dtype=torch.bfloat16, device=dev) * 0.25
    hot_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
    hot_indices = torch.randperm(E, device=dev)[:hot_count]
    hot_map[hot_indices] = torch.arange(hot_count, dtype=torch.int32, device=dev)

    scores = torch.zeros((max(E, 512),), dtype=torch.float32, device=dev)
    arrive_ctr = torch.zeros((1,), dtype=torch.int32, device=dev)
    pregate_seq = torch.zeros((1,), dtype=torch.int32, device=dev)
    layer_id = 27

    # Reference float32 max_t(x_t @ w_e) over cold experts only
    dots = torch.matmul(x.float(), w_gate.float().t())  # [T, E]
    ref_scores = dots.max(dim=0).values
    ref_scores[hot_map >= 0] = -1.0e30
    ref_top8 = torch.topk(ref_scores, k=8, largest=True, sorted=True).indices.cpu().tolist()

    torch.ops.xflare.op1_pregate_start(mb, x, w_gate, hot_map, scores, arrive_ctr, pregate_seq, layer_id)
    torch.ops.xflare.op1_pregate_join(pregate_seq)
    torch.cuda.synchronize()

    top8, got_layer, got_found, got_seq = _unpack_abort_pad(mb)
    assert got_layer == layer_id
    assert got_found == 8
    assert got_seq == 1
    hot_set = set(hot_indices.cpu().tolist())
    assert all(e not in hot_set for e in top8)
    assert top8 == ref_top8, f"got {top8}, expected {ref_top8}"

    # Verify self-healing barrier across 10 consecutive CUDA Graph replays (0 reset race, 0 deadlock!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.xflare.op1_pregate_start(mb, x, w_gate, hot_map, scores, arrive_ctr, pregate_seq, layer_id)
        torch.ops.xflare.op1_pregate_join(pregate_seq)
    for step in range(1, 11):
        g.replay()
    torch.cuda.synchronize()
    top8_r, got_layer_r, got_found_r, got_seq_r = _unpack_abort_pad(mb)
    assert got_layer_r == layer_id
    assert got_found_r == 8
    assert got_seq_r == 1 + 10
    assert top8_r == ref_top8

    # Verify TP>1 follower early-exit guard (`tp_coop.world_size > 1 && (flags & TP_COOP_FLAG_DECODE_CPU) == 0`)
    mb_tp = _make_ready_mailbox(dev)
    tp_coop_off = 6519360  # static_assert(offsetof(XFlareMailbox, tp_coop) == 6519360u)
    tp_hdr_follower = struct.pack("<III", 2, 1, 0)  # world_size=2, rank_id=1, flags=0
    mb_tp[tp_coop_off : tp_coop_off + 12].copy_(
        torch.tensor(list(tp_hdr_follower), dtype=torch.uint8, device=dev)
    )
    seq_tp = torch.zeros((1,), dtype=torch.int32, device=dev)
    ctr_tp = torch.zeros((1,), dtype=torch.int32, device=dev)
    torch.ops.xflare.op1_pregate_start(mb_tp, x, w_gate, hot_map, scores, ctr_tp, seq_tp, layer_id)
    torch.ops.xflare.op1_pregate_join(seq_tp)
    torch.cuda.synchronize()
    _, tp_layer, tp_found, tp_seq = _unpack_abort_pad(mb_tp)
    assert (tp_layer, tp_found, tp_seq) == (0, 0, 0), (
        f"TP>1 follower should skip Pre-Gate publish, got {(tp_layer, tp_found, tp_seq)}"
    )
    assert int(ctr_tp.item()) % E == 0

    # TP>1 owner with TP_COOP_FLAG_DECODE_CPU=1 still publishes normally
    tp_hdr_owner = struct.pack("<III", 2, 0, 1)  # world_size=2, rank_id=0, flags=TP_COOP_FLAG_DECODE_CPU
    mb_tp[tp_coop_off : tp_coop_off + 12].copy_(
        torch.tensor(list(tp_hdr_owner), dtype=torch.uint8, device=dev)
    )
    torch.ops.xflare.op1_pregate_start(mb_tp, x, w_gate, hot_map, scores, ctr_tp, seq_tp, layer_id)
    torch.ops.xflare.op1_pregate_join(seq_tp)
    torch.cuda.synchronize()
    top8_tp, tp_layer2, tp_found2, tp_seq2 = _unpack_abort_pad(mb_tp)
    assert (tp_layer2, tp_found2, tp_seq2) == (layer_id, 8, 1)
    assert top8_tp == ref_top8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p2_1_pregate_pcie_mapped_host_latency_guard():
    """Regression guard: Pre-Gate must never issue per-CTA/per-warp PCIe `ld.acquire.sys` loads."""
    import ctypes
    from xflare_recipes.ops import ensure_custom_ops_registered, load_hybrid_ops

    load_hybrid_ops()
    ensure_custom_ops_registered()

    cudart = None
    for lib in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            cudart = ctypes.CDLL(lib)
            break
        except OSError:
            continue
    if cudart is None:
        pytest.skip("libcudart unavailable")

    host_ptr = ctypes.c_void_p()
    dev_ptr = ctypes.c_void_p()
    assert cudart.cudaHostAlloc(ctypes.byref(host_ptr), 8 * 1024 * 1024, 2) == 0
    try:
        assert cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, 0) == 0

        class _DevBuf:
            def __init__(self, ptr: int, n: int):
                self.__cuda_array_interface__ = {
                    "shape": (n,),
                    "typestr": "|u1",
                    "data": (ptr, False),
                    "version": 3,
                }

        mb_pcie = torch.as_tensor(_DevBuf(dev_ptr.value, 8 * 1024 * 1024), device="cuda:0")
        mb_pcie.zero_()
        hdr = struct.pack("<III", 0, 0x58464C52, 10)
        mb_pcie[128 : 128 + 12].copy_(torch.tensor(list(hdr), dtype=torch.uint8, device="cuda:0"))

        dev = torch.device("cuda:0")
        E, H, T = 384, 5120, 8
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
        w_gate = torch.randn((E, H), dtype=torch.bfloat16, device=dev) * 0.25
        hot_map = torch.full((E,), -1, dtype=torch.int32, device=dev)
        hot_map[:61] = torch.arange(61, dtype=torch.int32, device=dev)
        scores = torch.zeros((512,), dtype=torch.float32, device=dev)
        ctr = torch.zeros((1,), dtype=torch.int32, device=dev)
        seq = torch.zeros((1,), dtype=torch.int32, device=dev)

        for _ in range(5):
            torch.ops.xflare.op1_pregate_start(mb_pcie, x, w_gate, hot_map, scores, ctr, seq, 7)
            torch.ops.xflare.op1_pregate_join(seq)
        torch.cuda.synchronize()

        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(50):
            torch.ops.xflare.op1_pregate_start(mb_pcie, x, w_gate, hot_map, scores, ctr, seq, 7)
            torch.ops.xflare.op1_pregate_join(seq)
        ev1.record()
        torch.cuda.synchronize()
        us_per_call = ev0.elapsed_time(ev1) * 1000.0 / 50.0
        assert us_per_call < 120.0, f"Pre-Gate PCIe Mapped-Host regression: {us_per_call:.1f} us/call (>= 120 us)"
    finally:
        cudart.cudaFreeHost(host_ptr)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("with_extra", [False, True])
@pytest.mark.parametrize("has_cpu", [False, True])
@pytest.mark.parametrize("T,H", [(1, 5120), (8, 6144), (16, 5120)])
def test_p2_2_combine_l2_prefetch_0ulp(with_extra: bool, has_cpu: bool, T: int, H: int):
    from xflare_recipes.ops import ensure_custom_ops_registered, load_hybrid_ops

    load_hybrid_ops()
    ensure_custom_ops_registered()
    dev = torch.device("cuda:0")
    torch.manual_seed(123 + T + H)

    mb_ref = _make_ready_mailbox(dev)
    mb_new = _make_ready_mailbox(dev)

    # XFlareMailbox::out_bf16 offset: Doorbell(64)+Done(64)+Abort(64)+x_bf16(256*6144*2)+routes(1536*8)
    out_bf16_off = 192 + 256 * 6144 * 2 + 1536 * 8
    cpu_vals = (torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    cpu_u8 = cpu_vals.view(-1).view(torch.uint8)
    mb_ref[out_bf16_off : out_bf16_off + cpu_u8.numel()].copy_(cpu_u8)
    mb_new[out_bf16_off : out_bf16_off + cpu_u8.numel()].copy_(cpu_u8)

    # Active token mask: test sparse mask (even tokens active)
    mask0 = 0
    for t in range(T):
        if (t % 2) == 0:
            mask0 |= 1 << t
    # DoorbellLine: flags at byte 28, active_tok_mask[0] at byte 32
    door_patch = struct.pack("<IQ", 2, mask0)
    patch_t = torch.tensor(list(door_patch), dtype=torch.uint8, device=dev)
    mb_ref[28:40].copy_(patch_t)
    mb_new[28:40].copy_(patch_t)

    # DoneLine: done_seq at byte 64 = 7 if has_cpu else 0
    seq_val = 7 if has_cpu else 0
    done_t = torch.tensor(list(struct.pack("<Q", seq_val)), dtype=torch.uint8, device=dev)
    mb_ref[64:72].copy_(done_t)
    mb_new[64:72].copy_(done_t)

    seq_ref = torch.zeros((16,), dtype=torch.int64, device=dev)
    seq_new = torch.zeros((16,), dtype=torch.int64, device=dev)
    seq_ref[0] = seq_val
    seq_ref[1] = seq_val
    seq_new[0] = seq_val
    seq_new[1] = seq_val

    out_init = torch.randn((T, H), dtype=torch.bfloat16, device=dev)
    out_ref = out_init.clone()
    out_new = out_init.clone()
    extra = torch.randn((T, H), dtype=torch.bfloat16, device=dev) if with_extra else None

    # Synthetic contiguous next-layer MLA weight views (4 MiB total)
    w0 = torch.randint(0, 255, (1024 * 1024,), dtype=torch.uint8, device=dev)
    w1 = torch.randint(0, 255, (2 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 255, (1024 * 1024,), dtype=torch.uint8, device=dev)
    sink = torch.zeros((1,), dtype=torch.int32, device=dev)

    if with_extra:
        assert extra is not None
        torch.ops.xflare.hybrid_moe_combine_elastic(mb_ref, seq_ref, out_ref, extra, 50_000_000)
    else:
        torch.ops.xflare.hybrid_moe_combine(mb_ref, seq_ref, out_ref, 50_000_000)

    torch.ops.xflare.hybrid_moe_combine_l2_prefetch(
        mb_new, seq_new, out_new, extra, w0, w1, w2, sink, 50_000_000
    )
    torch.cuda.synchronize()

    # Strict 0-ULP bitwise equality!
    assert torch.equal(out_new.view(torch.uint16), out_ref.view(torch.uint16)), (
        f"0-ULP mismatch for with_extra={with_extra}, has_cpu={has_cpu}, T={T}, H={H}"
    )
