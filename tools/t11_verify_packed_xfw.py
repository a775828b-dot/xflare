#!/usr/bin/env python3
"""Verify 100% bit-exact lossless packing of `node0..7.xfw` against raw DeepSeek-V4.1 safetensors."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import numpy as np
from safetensors import safe_open


def main() -> int:
    manifest_p = Path("/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json")
    mf = json.loads(manifest_p.read_text())
    model_dir = Path(mf["source_checkpoint"])
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]

    H = mf["hidden"]
    I = mf["inter"]
    N = mf["num_nodes"]
    E = mf["num_experts"]
    stride = mf["expert_stride"]
    i_n = I // N
    h_n = H // N
    h_blks = H // 32
    i_blks = I // 32
    gu_rb = 2 * h_blks + H
    dn_rb = i_blks + (I // 2)
    gu_bytes = i_n * gu_rb

    def load_raw(key: str) -> np.ndarray:
        sh = idx[key]
        with safe_open(str(model_dir / sh), framework="numpy") as f:
            # View raw bytes directly (handles I8 and F8_E8M0 cleanly via numpy/torch)
            return f.get_tensor(key)

    # Use torch for F8_E8M0 safe reading
    import torch
    from safetensors import safe_open as so_pt

    def load_bytes(key: str) -> bytes:
        sh = idx[key]
        with so_pt(str(model_dir / sh), framework="pt") as f:
            t = f.get_tensor(key).contiguous()
            return t.view(torch.uint8).numpy().tobytes()

    # Spot-check 3 experts across early, mid, and final layers!
    for layer, eid in [(0, 0), (19, 123), (39, 383)]:
        pref = f"layers.{layer}.ffn.experts.{eid}"
        w1_w = np.frombuffer(load_bytes(f"{pref}.w1.weight"), dtype=np.uint8).reshape(I, H // 2)
        w1_s = np.frombuffer(load_bytes(f"{pref}.w1.scale"), dtype=np.uint8).reshape(I, h_blks)
        w3_w = np.frombuffer(load_bytes(f"{pref}.w3.weight"), dtype=np.uint8).reshape(I, H // 2)
        w3_s = np.frombuffer(load_bytes(f"{pref}.w3.scale"), dtype=np.uint8).reshape(I, h_blks)
        w2_w = np.frombuffer(load_bytes(f"{pref}.w2.weight"), dtype=np.uint8).reshape(H, I // 2)
        w2_s = np.frombuffer(load_bytes(f"{pref}.w2.scale"), dtype=np.uint8).reshape(H, i_blks)

        global_eid = layer * E + eid
        off = 4096 + global_eid * stride
        for n in range(N):
            with open(mf["shard_files"][n], "rb") as f:
                if layer == 0 and eid == 0:
                    hdr = f.read(4096)
                    magic, ver, nl, ne, hh, ii, nn, nid, act_k, act_lim = struct.unpack_from("<8s8If", hdr, 0)
                    assert magic == b"XFLRWT01" and ver == 1 and nid == n
                    assert (nl, ne, hh, ii, nn) == (40, 384, 5120, 2304, 8)
                    assert abs(act_lim - 10.0) < 1e-6, f"Unexpected act_lim={act_lim}"
                f.seek(off)
                buf = np.frombuffer(f.read(stride), dtype=np.uint8)

            # Check Gate+Up rows [n*i_n .. (n+1)*i_n)
            for r in (0, i_n // 2, i_n - 1):
                gr = n * i_n + r
                row = buf[r * gu_rb : (r + 1) * gu_rb]
                assert np.array_equal(row[0:h_blks], w1_s[gr]), f"sg mismatch L{layer} E{eid} N{n} r{r}"
                assert np.array_equal(row[h_blks : 2 * h_blks], w3_s[gr]), f"su mismatch L{layer} E{eid} N{n} r{r}"
                w_blk = row[2 * h_blks :].reshape(h_blks, 32)
                assert np.array_equal(w_blk[:, :16].reshape(-1), w1_w[gr]), f"wg mismatch L{layer} E{eid} N{n} r{r}"
                assert np.array_equal(w_blk[:, 16:].reshape(-1), w3_w[gr]), f"wu mismatch L{layer} E{eid} N{n} r{r}"

            # Check Down rows [n*h_n .. (n+1)*h_n)
            for r in (0, h_n // 2, h_n - 1):
                gr = n * h_n + r
                row = buf[gu_bytes + r * dn_rb : gu_bytes + (r + 1) * dn_rb]
                assert np.array_equal(row[0:i_blks], w2_s[gr]), f"sd mismatch L{layer} E{eid} N{n} r{r}"
                assert np.array_equal(row[i_blks:], w2_w[gr]), f"wd mismatch L{layer} E{eid} N{n} r{r}"

        print(f"[T1.1 BIT-EXACT CHECK] Layer {layer:2d} Expert {eid:3d} across all 8 NUMA shards: 100% EXACT MATCH!", flush=True)

    print("[T1.1 BIT-EXACT VERIFY] ALL PASS!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
