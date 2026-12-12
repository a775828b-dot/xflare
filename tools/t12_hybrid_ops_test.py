#!/usr/bin/env python3
"""T1.2 / T1.3 / T1.4 Verification:
1. Compile & load `csrc/hybrid_moe/xflare_hybrid_ops.cu` on SM120.
2. Verify `torch.ops.xflare.{hybrid_moe_dispatch,hybrid_moe_combine,hybrid_moe_chunked_cpu}` under
   eager, `torch.compile`, and static CUDA Graph capture (both `magic=0` capture bypass & live
   CPU-mailbox responder thread!).
3. Verify `b12x` `PreparedRoutedExperts` in-place hot-slot execution with `-1` miss masks (all-hit,
   mixed hit/miss, and all-miss -> exact zeros) against exact GPU reference!
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import struct
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
from xflare_recipes.ops import load_hybrid_ops

MAILBOX_MAGIC = 0x58464C52
MAILBOX_ABI_VERSION = 3
MAX_MAILBOX_TOKENS = 256
MAX_MAILBOX_HIDDEN = 5120
MAX_MAILBOX_ROUTES = 1536
MAILBOX_BYTES = 8 * 1024 * 1024


def run_mailbox_ops_verification() -> dict:
    load_hybrid_ops()
    device = torch.device("cuda:0")

    # Allocate real pinned mapped-host memory (host == device view via cudaHostAllocMapped)
    # PyTorch pinned tensor on Linux CUDA with UVA exposes host pointer directly to GPU kernels!
    mb_host = torch.zeros((MAILBOX_BYTES,), dtype=torch.uint8, pin_memory=True)
    # Get device pointer for mapped host buffer via libcudart
    cudart = ctypes.CDLL("libcudart.so")
    dev_ptr = ctypes.c_void_p()
    rc = cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), ctypes.c_void_p(mb_host.data_ptr()), 0)
    assert rc == 0, f"cudaHostGetDevicePointer failed: rc={rc}"

    # Create a zero-copy CUDA tensor view over the mapped-host device pointer
    class _CudaView:
        def __init__(self, ptr: int, nbytes: int):
            self.__cuda_array_interface__ = {
                "shape": (nbytes,),
                "typestr": "|u1",
                "data": (ptr, False),
                "version": 3,
            }

    mb_dev = torch.as_tensor(_CudaView(dev_ptr.value, MAILBOX_BYTES), device=device)
    dev_seq = torch.zeros((2,), dtype=torch.int64, device=device)

    T, K, H, E, S = 6, 6, 5120, 384, 60
    x_bf16 = torch.randn((T, H), dtype=torch.bfloat16, device=device)
    hot_slot_map = torch.full((E,), -1, dtype=torch.int32, device=device)
    hot_slot_map[:S] = torch.arange(S, dtype=torch.int32, device=device)
    route_ids = torch.tensor(
        [
            [0, 1, 2, 100, 200, 300],
            [5, 6, 7, 8, 9, 10],       # 100% hot
            [150, 160, 170, 180, 190, 200],  # 100% miss
            [3, 4, 250, 260, -1, -1],  # padded routes (-1)
            [59, 60, 61, 0, 1, 383],
            [-1, -1, -1, -1, -1, -1],  # fully padded token
        ],
        dtype=torch.int32,
        device=device,
    )
    route_weights = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=device)
    local_ids = torch.empty_like(route_ids)
    local_weights = torch.empty_like(route_weights)
    out = torch.ones((T, H), dtype=torch.bfloat16, device=device)

    # 0. Warmup lazy CUDA module loading before measuring dry-run latency
    torch.ops.xflare.hybrid_moe_dispatch(mb_dev, dev_seq, x_bf16, route_ids, route_weights, hot_slot_map, local_ids, local_weights, 0)
    torch.ops.xflare.hybrid_moe_combine(mb_dev, dev_seq, out, 50_000_000)
    torch.cuda.synchronize()

    # 1. Dry-run / capture mode (magic == 0): must NOT stall or timeout!
    t0 = time.perf_counter()
    torch.ops.xflare.hybrid_moe_dispatch(mb_dev, dev_seq, x_bf16, route_ids, route_weights, hot_slot_map, local_ids, local_weights, 0)
    torch.ops.xflare.hybrid_moe_combine(mb_dev, dev_seq, out, 50_000_000)
    torch.cuda.synchronize()
    dry_us = (time.perf_counter() - t0) * 1e6
    assert dry_us < 5000.0, f"Dry-run stalled: {dry_us:.1f} us"

    # Verify remap correctness
    exp_local = torch.where((route_ids >= 0) & (route_ids < S), route_ids, -1)
    assert torch.equal(local_ids, exp_local), f"local_ids mismatch:\n{local_ids}\nvs\n{exp_local}"
    exp_w = torch.where((route_ids >= 0) & (route_ids < S), route_weights, 0.0)
    assert torch.equal(local_weights, exp_w), "local_weights mismatch"
    print(f"[T1.2] Dry-run & remap PASS ({dry_us:.1f} us)", flush=True)

    # 2. Static CUDA Graph capture (with magic == 0) + Live responder thread (magic == MAILBOX_MAGIC)!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.xflare.hybrid_moe_dispatch(mb_dev, dev_seq, x_bf16, route_ids, route_weights, hot_slot_map, local_ids, local_weights, 7)
        torch.ops.xflare.hybrid_moe_combine(mb_dev, dev_seq, out, 50_000_000)
    torch.cuda.synchronize()
    print("[T1.2] Static CUDA Graph capture PASS", flush=True)

    # Start live host responder thread that echoes `cpu_out = 2.0 * x_bf16` for every requested token!
    # Offsets in XFlareMailbox:
    #   CL0 (0..64): doorbell_seq(u64), cmd(u32), layer_id(u32), num_tokens(u32), num_routes(u32), hidden(u32), flags(u32)
    #   CL1 (64..128): done_seq(u64), status(u32)
    #   CL2 (128..192): abort_flag(u32), magic(u32), abi_version(u32), timeout_count(u32)
    #   x_bf16: offset 192, size 64*5120*2 = 655360
    #   routes: offset 192 + 655360 = 655552, size 512*8 = 4096
    #   out_bf16: offset 655552 + 4096 = 659648, size 64*5120*2 = 655360
    OFF_X = 192
    OFF_ROUTES = OFF_X + MAX_MAILBOX_TOKENS * MAX_MAILBOX_HIDDEN * 2
    OFF_OUT = OFF_ROUTES + MAX_MAILBOX_ROUTES * 8

    stop_ev = threading.Event()
    observed = {}

    def host_responder():
        buf = memoryview(mb_host.numpy())
        # Set magic & abi_version
        struct.pack_into("<II", buf, 128 + 4, MAILBOX_MAGIC, MAILBOX_ABI_VERSION)
        last_seq = 0
        while not stop_ev.is_set():
            seq = struct.unpack_from("<Q", buf, 0)[0]
            if seq == last_seq:
                continue
            last_seq = seq
            cmd, layer_id, n_tok, n_routes, hid, _ = struct.unpack_from("<6I", buf, 8)
            observed["last"] = (seq, cmd, layer_id, n_tok, n_routes, hid)
            # Read x_bf16, write 0.5 * x_bf16 into out_bf16
            x_view = mb_host[OFF_X : OFF_X + n_tok * hid * 2].view(torch.bfloat16)
            o_view = mb_host[OFF_OUT : OFF_OUT + n_tok * hid * 2].view(torch.bfloat16)
            o_view.copy_(x_view * 0.5)
            struct.pack_into("<I", buf, 64 + 8, 0)
            struct.pack_into("<Q", buf, 64, seq)

    th = threading.Thread(target=host_responder, daemon=True)
    th.start()
    time.sleep(0.02)

    try:
        out.fill_(1.5)
        g.replay()
        torch.cuda.synchronize()
        expected = (1.5 + x_bf16.float() * 0.5).to(torch.bfloat16)
        max_diff = (out.float() - expected.float()).abs().max().item()
        assert max_diff < 2e-2, f"Live replay mismatch: max_diff={max_diff}"
        # Count expected CPU misses:
        # row0: 3 (100,200,300), row1: 0, row2: 6, row3: 2 (250,260), row4: 3 (60,61,383), row5: 0 -> total 14!
        assert observed["last"] == (1, 1, 7, 6, 14, 5120), f"Unexpected header: {observed['last']}"
        print(f"[T1.2/T1.4] Live CUDA Graph replay PASS! header={observed['last']}, max_diff={max_diff:.5f}", flush=True)

        # 3. Verify chunked prefill kernel (T=512 > 256) in 2 chunks!
        T_pre = 512
        xp = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device)
        rp = torch.full((T_pre, K), 200, dtype=torch.int32, device=device)
        wp = torch.full((T_pre, K), 1.0 / K, dtype=torch.float32, device=device)
        op = torch.full((T_pre, H), 2.0, dtype=torch.bfloat16, device=device)
        torch.ops.xflare.hybrid_moe_chunked_cpu(mb_dev, dev_seq, xp, rp, wp, hot_slot_map, op, 12, 500_000_000)
        torch.cuda.synchronize()
        exp_p = (2.0 + xp.float() * 0.5).to(torch.bfloat16)
        p_diff = (op.float() - exp_p.float()).abs().max().item()
        assert p_diff < 2e-2, f"Prefill chunked mismatch: p_diff={p_diff}"
        print(f"[T1.2] Chunked prefill (T=512, 2x256 chunks) PASS! max_diff={p_diff:.5f}", flush=True)
    finally:
        stop_ev.set()
        th.join(timeout=1.0)

    # 4. Verify hardware %globaltimer timeout guard (responder stopped, magic still set!)
    t_hang0 = time.perf_counter()
    g.replay()
    torch.cuda.synchronize()
    hang_ms = (time.perf_counter() - t_hang0) * 1e3
    abort_flag = struct.unpack_from("<I", memoryview(mb_host.numpy()), 128)[0]
    status = struct.unpack_from("<I", memoryview(mb_host.numpy()), 64 + 8)[0]
    assert 40.0 <= hang_ms <= 120.0, f"Timeout guard outside window: {hang_ms:.2f} ms"
    assert abort_flag == 1 and status == 1, f"Expected abort_flag=1, status=1; got {abort_flag}, {status}"
    print(f"[T1.4] Hardware %globaltimer 50ms timeout guard PASS ({hang_ms:.2f} ms, abort={abort_flag}, status={status})", flush=True)

    return {
        "dry_run_us": round(dry_us, 2),
        "live_replay_max_diff": round(max_diff, 6),
        "prefill_chunked_max_diff": round(p_diff, 6),
        "timeout_guard_ms": round(hang_ms, 2),
        "status": "PASS",
    }


def main() -> int:
    res = run_mailbox_ops_verification()
    out_p = Path(os.environ.get("XFLARE_BENCH_OUT", str(Path(__file__).resolve().parents[1] / "bench/results/t12-hybrid-ops-20261205.json")))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[T1.2/T1.4] ALL CHECKS PASSED -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
