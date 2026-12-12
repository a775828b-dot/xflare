#!/usr/bin/env python3
"""Verify 100% bit-exact lossless packing of XFW v1/v2 and TP=2 pools against raw safetensors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import struct
import numpy as np
import torch
from safetensors import safe_open


XFW_V2_EXT_FMT = "<f5I128B128I128I128I128Q"


def verify_subpool(
    sub_manifest_path: Path,
    *,
    rank: int,
    tp_size: int,
    samples_by_layer: dict[int, list[int]],
    shard_cache: dict[str, object],
    idx: dict[str, str],
    model_dir: Path,
    expected_act_limit: float | None = None,
) -> int:
    mf = json.loads(sub_manifest_path.read_text(encoding="utf-8"))
    fmt_name = mf["format"]
    L = int(mf["num_layers"])
    E = int(mf["num_experts"])
    H = int(mf["hidden"])
    I = int(mf["inter"])
    N = int(mf["num_nodes"])
    act_limit = float(mf.get("act_limit", 10.0))
    if expected_act_limit is not None:
        assert abs(act_limit - expected_act_limit) < 1e-5, (
            f"subpool act_limit {act_limit} != expected {expected_act_limit}"
        )

    h_blks = H // 32
    i_blks_local = I // 32
    gu_rb = 2 * h_blks + H
    dn_rb_local = i_blks_local + (I // 2)
    inter_rank_base = rank * I
    inter_blocks_per_node = mf.get("inter_blocks_per_node") or [I // (N * 32)] * N
    hidden_blocks_per_node = mf.get("hidden_blocks_per_node") or [H // (N * 32)] * N

    inter_offsets = [0]
    for b in inter_blocks_per_node:
        inter_offsets.append(inter_offsets[-1] + int(b) * 32)
    assert inter_offsets[-1] == I, f"inter_blocks sum {inter_offsets[-1]} != local I={I}"

    hidden_offsets = [0]
    for b in hidden_blocks_per_node:
        hidden_offsets.append(hidden_offsets[-1] + int(b) * 32)
    assert hidden_offsets[-1] == H, f"hidden_blocks sum {hidden_offsets[-1]} != H={H}"

    def load_bytes(key: str) -> bytes:
        sh = idx[key]
        if sh not in shard_cache:
            shard_cache[sh] = safe_open(str(model_dir / sh), framework="pt")
        f = shard_cache[sh]
        t = f.get_tensor(key).contiguous()
        return t.view(torch.uint8).numpy().tobytes()

    shard_files = []
    for raw_sf in mf["shard_files"]:
        p = Path(raw_sf)
        if not p.is_absolute():
            p = sub_manifest_path.parent / p
        shard_files.append(p)

    # Parse headers once per node shard
    shard_meta = []
    for n, sf_path in enumerate(shard_files):
        fh = open(sf_path, "rb")
        hdr_page = fh.read(4096)
        (
            magic,
            ver,
            nl,
            ne,
            hh,
            ii,
            nn,
            nid,
            act_k,
            hdr_act_lim,
            hdr_stride,
            hdr_gu,
            hdr_dn,
            payload_off,
            _tot_payload,
        ) = struct.unpack_from("<8s8If4x5Q", hdr_page, 0)
        assert magic == b"XFLRWT01", f"Bad magic in {sf_path}: {magic!r}"
        assert ver in (1, 2), f"Unexpected XFW version {ver}"
        assert (nl, ne, hh, ii, nn, nid) == (L, E, H, I, N, n), (
            f"Header mismatch in {sf_path}: got {(nl, ne, hh, ii, nn, nid)}, expected {(L, E, H, I, N, n)}"
        )
        assert abs(hdr_act_lim - act_limit) < 1e-5, f"act_lim {hdr_act_lim} != {act_limit}"
        ext = None
        if ver == 2:
            unpacked = struct.unpack_from(XFW_V2_EXT_FMT, hdr_page, 128)
            ext = {
                "inter_col_offset": unpacked[1],
                "inter_per_node": unpacked[2],
                "hidden_col_offset": unpacked[3],
                "hidden_per_node": unpacked[4],
                "layer_expert_stride": unpacked[6 + 128 : 6 + 256],
                "layer_gu_bytes": unpacked[6 + 256 : 6 + 384],
                "layer_dn_bytes": unpacked[6 + 384 : 6 + 512],
                "layer_file_offset": unpacked[6 + 512 : 6 + 640],
            }
            assert ext["inter_per_node"] == inter_offsets[n + 1] - inter_offsets[n]
            assert ext["hidden_per_node"] == hidden_offsets[n + 1] - hidden_offsets[n]
        shard_meta.append((fh, ver, hdr_stride, payload_off, ext))

    checked = 0
    try:
        for layer, eids in sorted(samples_by_layer.items()):
            for eid in eids:
                pref = f"layers.{layer}.ffn.experts.{eid}"
                full_I = I * tp_size
                w1_w = np.frombuffer(load_bytes(f"{pref}.w1.weight"), dtype=np.uint8).reshape(full_I, H // 2)
                w1_s = np.frombuffer(load_bytes(f"{pref}.w1.scale"), dtype=np.uint8).reshape(full_I, h_blks)
                w3_w = np.frombuffer(load_bytes(f"{pref}.w3.weight"), dtype=np.uint8).reshape(full_I, H // 2)
                w3_s = np.frombuffer(load_bytes(f"{pref}.w3.scale"), dtype=np.uint8).reshape(full_I, h_blks)
                w2_w = np.frombuffer(load_bytes(f"{pref}.w2.weight"), dtype=np.uint8).reshape(H, full_I // 2)
                w2_s = np.frombuffer(load_bytes(f"{pref}.w2.scale"), dtype=np.uint8).reshape(H, full_I // 32)

                # Local TP rank slice along I: [rank*I .. (rank+1)*I)
                w1_w_r = w1_w[inter_rank_base : inter_rank_base + I]
                w1_s_r = w1_s[inter_rank_base : inter_rank_base + I]
                w3_w_r = w3_w[inter_rank_base : inter_rank_base + I]
                w3_s_r = w3_s[inter_rank_base : inter_rank_base + I]
                w2_w_r = w2_w[:, inter_rank_base // 2 : (inter_rank_base + I) // 2]
                w2_s_r = w2_s[:, inter_rank_base // 32 : (inter_rank_base + I) // 32]

                for n, (fh, ver, hdr_stride, payload_off, ext) in enumerate(shard_meta):
                    if ext is not None:
                        stride = ext["layer_expert_stride"][layer]
                        gu_bytes = ext["layer_gu_bytes"][layer]
                        dn_bytes = ext["layer_dn_bytes"][layer]
                        off = ext["layer_file_offset"][layer] + eid * stride
                    else:
                        stride = hdr_stride
                        off = payload_off + (layer * E + eid) * stride
                        i_n = inter_offsets[n + 1] - inter_offsets[n]
                        h_n = hidden_offsets[n + 1] - hidden_offsets[n]
                        gu_bytes = i_n * gu_rb
                        dn_bytes = h_n * dn_rb_local

                    fh.seek(off)
                    buf = np.frombuffer(fh.read(stride), dtype=np.uint8)
                    assert len(buf) == stride, f"Short read {len(buf)} != {stride}"

                    i0, i1 = inter_offsets[n], inter_offsets[n + 1]
                    i_n = i1 - i0
                    gu_view = buf[:gu_bytes].reshape(i_n, gu_rb)
                    assert np.array_equal(gu_view[:, :h_blks], w1_s_r[i0:i1]), f"sg mismatch r{rank} L{layer} E{eid} N{n}"
                    assert np.array_equal(gu_view[:, h_blks : 2 * h_blks], w3_s_r[i0:i1]), (
                        f"su mismatch r{rank} L{layer} E{eid} N{n}"
                    )
                    w_blk = gu_view[:, 2 * h_blks :].reshape(i_n, h_blks, 32)
                    assert np.array_equal(w_blk[:, :, :16].reshape(i_n, H // 2), w1_w_r[i0:i1]), (
                        f"wg mismatch r{rank} L{layer} E{eid} N{n}"
                    )
                    assert np.array_equal(w_blk[:, :, 16:].reshape(i_n, H // 2), w3_w_r[i0:i1]), (
                        f"wu mismatch r{rank} L{layer} E{eid} N{n}"
                    )

                    h0, h1 = hidden_offsets[n], hidden_offsets[n + 1]
                    h_n = h1 - h0
                    dn_view = buf[gu_bytes : gu_bytes + dn_bytes].reshape(h_n, dn_rb_local)
                    assert np.array_equal(dn_view[:, :i_blks_local], w2_s_r[h0:h1]), (
                        f"sd mismatch r{rank} L{layer} E{eid} N{n}"
                    )
                    assert np.array_equal(dn_view[:, i_blks_local:], w2_w_r[h0:h1]), (
                        f"wd mismatch r{rank} L{layer} E{eid} N{n}"
                    )
                    checked += 1
    finally:
        for fh, *_ in shard_meta:
            fh.close()
    print(f"[T1.1 BIT-EXACT CHECK] rank={rank}/{tp_size} fmt={fmt_name}: {checked} shard-experts (ALL rows) 100% EXACT MATCH!", flush=True)
    return checked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        default="/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json",
        help="Path to XFW1/XFW2 or XFW_TP manifest.json",
    )
    ap.add_argument("--samples-per-layer", type=int, default=2, help="Experts to verify per layer across all layers")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest_p = Path(args.manifest).resolve()
    mf = json.loads(manifest_p.read_text(encoding="utf-8"))
    model_dir = Path(mf["source_checkpoint"])
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    L = int(mf["num_layers"])
    E = int(mf["num_experts"])

    rng = random.Random(args.seed)
    samples_by_layer: dict[int, list[int]] = {}
    for l in range(L):
        k = max(1, min(E, args.samples_per_layer))
        picks = sorted(rng.sample(range(E), k)) if k < E else list(range(E))
        if l == 0 and 0 not in picks:
            picks[0] = 0
        if l == L - 1 and (E - 1) not in picks:
            picks[-1] = E - 1
        samples_by_layer[l] = picks

    shard_cache: dict[str, object] = {}
    try:
        if mf.get("format") == "XFW_TP":
            tp_size = int(mf["tp_size"])
            full_I = int(mf["full_inter"])
            local_I = int(mf["local_inter"])
            assert local_I * tp_size == full_I, f"{local_I} * {tp_size} != {full_I}"
            expected_act_limit = float(mf["act_limit"]) if "act_limit" in mf else None
            total_checked = 0
            for rank, raw_rm in enumerate(mf["rank_manifests"]):
                rm = Path(raw_rm)
                if not rm.is_absolute():
                    rm = manifest_p.parent / rm
                total_checked += verify_subpool(
                    rm,
                    rank=rank,
                    tp_size=tp_size,
                    samples_by_layer=samples_by_layer,
                    shard_cache=shard_cache,
                    idx=idx,
                    model_dir=model_dir,
                    expected_act_limit=expected_act_limit,
                )
        else:
            total_checked = verify_subpool(
                manifest_p,
                rank=0,
                tp_size=1,
                samples_by_layer=samples_by_layer,
                shard_cache=shard_cache,
                idx=idx,
                model_dir=model_dir,
            )
    finally:
        shard_cache.clear()

    print(f"[T1.1 BIT-EXACT VERIFY] ALL PASS! (layers={L}, experts_per_layer={args.samples_per_layer}, total_shard_checks={total_checked})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
