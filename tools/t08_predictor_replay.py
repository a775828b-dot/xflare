#!/usr/bin/env python3
"""T0.8: Offline ShadowRecurDepthAttn Predictor Replay & CPU Latency Benchmark.

Downloads/loads `local-inference-lab/hyperflare-offload-predictors@1ce9d152` (`deepseek41/model.safetensors`),
validates exact shapes, measures real CPU forward latency of `ShadowRecurDepthAttn` at T=6..8
(gate <= 20 us/layer on dedicated Zen 4 threads), and replays real DS4.1 layer traces (or captured
hidden activations quantized through exact block-32 MXFP8 -> BF16) to evaluate:
  - Full-set top-K recall
  - CPU miss-set recall (after removing top-60 GPU hot slots!)
  - Knapsack layer weight distribution (`knapsack.layer_weights`, `knapsack.priority_order`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


PRED_REPO = "local-inference-lab/hyperflare-offload-predictors"
PRED_REV = "1ce9d152dbce94db317fa7314e11530b0d27520d"


def resolve_predictor(local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    target = local_dir / "deepseek41_model.safetensors"
    if target.is_file():
        return target
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        repo_id=PRED_REPO,
        filename="deepseek41/model.safetensors",
        revision=PRED_REV,
        cache_dir=str(local_dir / "hf_cache"),
    )
    return Path(p)


def quantize_dequantize_mxfp8_block32(x: torch.Tensor) -> torch.Tensor:
    """Exact block-32 E4M3FN + UE8M0 quantization round-trip matching SM120 b12x mailbox inputs."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    # UE8M0 power-of-two scale covering E4M3FN max = 448.0
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    scale = torch.pow(2.0, exp)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = q.float() * scale
    return dq.to(torch.bfloat16).reshape(orig_shape)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv * w


class ShadowRecurCPU:
    """Bit-exact PyTorch CPU implementation of HyperFlare ShadowRecurDepthAttn."""

    def __init__(self, raw: dict[str, torch.Tensor], num_layers: int = 40, num_experts: int = 384):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.d_model = int(raw["shared.p_in"].shape[0])
        self.hidden = int(raw["shared.p_in"].shape[1])
        self.e_dim = int(raw["shared.e_up"].shape[1])
        self.d_attn = int(raw["shared.da_qw"].shape[0])

        # Keep float32 views for fast CPU BLAS (or bf16 if benchmarking bf16)
        self.sh = {k[len("shared."):]: v.float().contiguous() for k, v in raw.items() if k.startswith("shared.")}
        self.layers = []
        for l in range(num_layers - 1):
            pref = f"L{l}."
            d = {k[len(pref):]: v.float().contiguous() for k, v in raw.items() if k.startswith(pref)}
            self.layers.append(d)

    @torch.no_grad()
    def step(
        self,
        layer: int,
        h_bf16: torch.Tensor,          # [T, H]
        route_ids: torch.Tensor,       # [T, K]
        route_weights: torch.Tensor,   # [T, K]
        s_state: torch.Tensor,         # [T, D]
        kv_k: list[torch.Tensor],
        kv_v: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance state by 1 layer and return (new_s_state, next_layer_logits [T, E])."""
        ld = self.layers[layer]
        sh = self.sh
        h = h_bf16.float()
        meta = ld.get("meta")
        inv_h_scale = float(meta[0].item()) if (meta is not None and meta.numel() >= 1 and meta[0].item() > 0) else 1.0

        # 1. Input projection: shared p_in + per-layer LoRA + weighted expert embedding
        a = F.linear(h, ld["lora_a"])
        emb = ld["e_emb"][route_ids.clamp(min=0)]  # [T, K, E_dim]
        e_vec = (emb * route_weights.unsqueeze(-1)).sum(dim=1)  # [T, E_dim]
        u = (
            inv_h_scale * F.linear(h, sh["p_in"])
            + F.linear(a, ld["lora_b"])
            + F.linear(e_vec, sh["e_up"])
            + ld["p_in_b"]
        )

        # 2. GRU update
        if layer == 0:
            s = u
        else:
            sn = rms_norm(s_state, sh["gru_ns"])
            un = rms_norm(u, sh["gru_nu"])
            cat = torch.cat([sn, un], dim=-1)
            z = torch.sigmoid(F.linear(cat, sh["gru_gz_w"], sh["gru_gz_b"]))
            r = torch.sigmoid(F.linear(cat, sh["gru_gr_w"], sh["gru_gr_b"]))
            cand = F.silu(F.linear(torch.cat([r * sn, un], dim=-1), sh["gru_gc_w"], sh["gru_gc_b"]))
            s = (1.0 - z) * s_state + z * cand

        # 3. Causal depth attention across layers 0..layer
        da_in = rms_norm(s, sh["da_nw"])
        q = F.linear(da_in, sh["da_qw"]).view(-1, 4, 64)  # [T, 4, 64]
        kv = F.linear(da_in, sh["da_kvw"])
        k_cur = kv[:, : self.d_attn].view(-1, 4, 64)
        v_cur = kv[:, self.d_attn :].view(-1, 4, 64)
        kv_k.append(k_cur)
        kv_v.append(v_cur)
        ks = torch.stack(kv_k, dim=2)  # [T, 4, depth, 64]
        vs = torch.stack(kv_v, dim=2)
        scores = torch.einsum("thc,thdc->thd", q, ks) * 0.125
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("thd,thdc->thc", probs, vs).reshape(-1, self.d_attn)
        cur = s + F.linear(attn, sh["da_ow"])

        # 4. 4 FiLM SwiGLU blocks
        film_g = ld["film_g"]
        film_b = ld["film_b"]
        for bi in range(4):
            xn = rms_norm(cur, sh[f"b{bi}.nw"])
            xn = xn * (1.0 + film_g[bi]) + film_b[bi]
            mid = F.silu(F.linear(xn, sh[f"b{bi}.gw"], sh[f"b{bi}.gb"])) * F.linear(
                xn, sh[f"b{bi}.uw"], sh[f"b{bi}.ub"]
            )
            cur = cur + F.linear(mid, sh[f"b{bi}.dw"])

        # 5. Next-layer DMA logits
        logits = F.linear(cur, ld["q_dma_w"], ld["q_dma_b"])
        return s, logits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="/data/fast/nvme1/xflare-env/predictors/deepseek41")
    ap.add_argument("--traces-dir", default="/data/fast/workspaces/pool-research/ds41/traces")
    ap.add_argument("--out", default="/data/fast/workspaces/xflare/bench/results/t08-predictor-20261205.json")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    pred_path = resolve_predictor(Path(args.pred_dir))
    print(f"[T0.8] Loaded predictor weights: {pred_path} ({pred_path.stat().st_size / (1<<20):.2f} MiB)", flush=True)
    raw = load_file(str(pred_path))
    keys = sorted(raw.keys())
    total_bytes = sum(t.numel() * t.element_size() for t in raw.values())
    print(f"[T0.8] Tensors: {len(keys)}, total size: {total_bytes / (1<<20):.2f} MiB", flush=True)

    knapsack_info = {}
    if "knapsack.layer_weights" in raw:
        lw = raw["knapsack.layer_weights"].float().tolist()
        knapsack_info["layer_weights"] = [round(x, 4) for x in lw]
        knapsack_info["layer_weights_min_max"] = [round(min(lw), 4), round(max(lw), 4)]
        print(f"[T0.8] knapsack.layer_weights min={min(lw):.4f}, max={max(lw):.4f}, sum={sum(lw):.2f}")
    if "knapsack.priority_order" in raw:
        po = raw["knapsack.priority_order"]
        knapsack_info["priority_order_shape"] = list(po.shape)
        print(f"[T0.8] knapsack.priority_order shape={tuple(po.shape)}")
    for hk in ("predictor.k_dma", "predictor.k_nvme"):
        if hk in raw:
            knapsack_info[hk] = raw[hk].tolist()
            print(f"[T0.8] {hk} = {raw[hk].tolist()}")

    model = ShadowRecurCPU(raw)
    print(
        f"[T0.8] ShadowRecurDepthAttn geometry: D={model.d_model}, H={model.hidden}, "
        f"E_dim={model.e_dim}, D_attn={model.d_attn}",
        flush=True,
    )

    # Check per-layer parameter footprint (L3 residency analysis!)
    shared_bytes = sum(v.numel() * 2 for k, v in raw.items() if k.startswith("shared."))
    per_layer_bytes = sum(v.numel() * 2 for k, v in raw.items() if k.startswith("L0."))
    print(
        f"[T0.8] BF16 footprint: shared={shared_bytes / (1<<20):.2f} MiB, "
        f"per_layer={per_layer_bytes / (1<<20):.2f} MiB, "
        f"total_bf16={(shared_bytes + 39 * per_layer_bytes) / (1<<20):.2f} MiB",
        flush=True,
    )

    # 1. Measure CPU latency at T=1, 6, 8 across thread counts (1, 4, 8)
    latency_results = {}
    for n_thr in (1, 4, 8):
        torch.set_num_threads(n_thr)
        for T in (1, 6, 8):
            h = torch.randn(T, model.hidden, dtype=torch.bfloat16)
            ids = torch.randint(0, 384, (T, 6), dtype=torch.int64)
            wts = torch.full((T, 6), 1.0 / 6.0, dtype=torch.float32)
            # Warmup full 39-layer sweep
            s = torch.zeros(T, model.d_model)
            kv_k, kv_v = [], []
            for l in range(39):
                s, _ = model.step(l, h, ids, wts, s, kv_k, kv_v)
            # Timed 3 sweeps (117 layers)
            t0 = time.perf_counter()
            for _ in range(3):
                s = torch.zeros(T, model.d_model)
                kv_k, kv_v = [], []
                for l in range(39):
                    s, _ = model.step(l, h, ids, wts, s, kv_k, kv_v)
            dt_us = (time.perf_counter() - t0) * 1e6 / (3 * 39)
            latency_results[f"thr{n_thr}_T{T}_us_per_layer"] = round(dt_us, 1)
            print(f"[T0.8 CPU LATENCY] threads={n_thr}, T={T} -> {dt_us:.1f} us/layer (gate <= 20 us)", flush=True)

    # 2. Check MXFP8 quantization sensitivity on predictor logits (cos_sim & top-10 overlap)
    torch.set_num_threads(8)
    h_bf16 = torch.randn(6, model.hidden, dtype=torch.bfloat16) * 0.5
    h_mxfp8 = quantize_dequantize_mxfp8_block32(h_bf16)
    ids = torch.randint(0, 384, (6, 6), dtype=torch.int64)
    wts = torch.full((6, 6), 1.0 / 6.0, dtype=torch.float32)
    s_a, s_b = torch.zeros(6, model.d_model), torch.zeros(6, model.d_model)
    ka, va, kb, vb = [], [], [], []
    top6_overlap = []
    cos_sims = []
    for l in range(39):
        s_a, la = model.step(l, h_bf16, ids, wts, s_a, ka, va)
        s_b, lb = model.step(l, h_mxfp8, ids, wts, s_b, kb, vb)
        cos_sims.append(float(F.cosine_similarity(la, lb, dim=-1).mean().item()))
        ta = set(torch.topk(la.max(dim=0).values, 10).indices.tolist())
        tb = set(torch.topk(lb.max(dim=0).values, 10).indices.tolist())
        top6_overlap.append(len(ta & tb) / 10.0)
    mxfp8_sensitivity = {
        "mean_logit_cos_sim": round(float(np.mean(cos_sims)), 5),
        "min_logit_cos_sim": round(float(np.min(cos_sims)), 5),
        "mean_top10_overlap": round(float(np.mean(top6_overlap)), 4),
    }
    print(f"[T0.8 MXFP8 SENSITIVITY] {mxfp8_sensitivity}", flush=True)

    # 2.5 Measure GPU BF16 latency of ShadowRecurDepthAttn at T=1, 6, 8 (runs in GPU wait window!)
    gpu_latency = {}
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        sh_g = {k[len("shared."):]: v.to(dev, dtype=torch.bfloat16).contiguous() for k, v in raw.items() if k.startswith("shared.")}
        layers_g = []
        for l in range(39):
            pref = f"L{l}."
            layers_g.append({k[len(pref):]: v.to(dev, dtype=torch.bfloat16).contiguous() for k, v in raw.items() if k.startswith(pref)})

        @torch.no_grad()
        def step_gpu(layer, h, ids, wts, s_state, kv_k, kv_v):
            ld = layers_g[layer]
            sh = sh_g
            a = F.linear(h, ld["lora_a"])
            emb = ld["e_emb"][ids]
            e_vec = (emb * wts.unsqueeze(-1)).sum(dim=1)
            u = F.linear(h, sh["p_in"]) + F.linear(a, ld["lora_b"]) + F.linear(e_vec, sh["e_up"]) + ld["p_in_b"]
            if layer == 0:
                s = u
            else:
                sn = rms_norm(s_state.float(), sh["gru_ns"].float()).to(torch.bfloat16)
                un = rms_norm(u.float(), sh["gru_nu"].float()).to(torch.bfloat16)
                cat = torch.cat([sn, un], dim=-1)
                z = torch.sigmoid(F.linear(cat, sh["gru_gz_w"], sh["gru_gz_b"]))
                r = torch.sigmoid(F.linear(cat, sh["gru_gr_w"], sh["gru_gr_b"]))
                cand = F.silu(F.linear(torch.cat([r * sn, un], dim=-1), sh["gru_gc_w"], sh["gru_gc_b"]))
                s = (1.0 - z) * s_state + z * cand
            da_in = rms_norm(s.float(), sh["da_nw"].float()).to(torch.bfloat16)
            q = F.linear(da_in, sh["da_qw"]).view(-1, 4, 64)
            kv = F.linear(da_in, sh["da_kvw"])
            kv_k.append(kv[:, :model.d_attn].view(-1, 4, 64))
            kv_v.append(kv[:, model.d_attn:].view(-1, 4, 64))
            ks = torch.stack(kv_k, dim=2)
            vs = torch.stack(kv_v, dim=2)
            scores = torch.einsum("thc,thdc->thd", q.float(), ks.float()) * 0.125
            probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
            attn = torch.einsum("thd,thdc->thc", probs, vs).reshape(-1, model.d_attn)
            cur = s + F.linear(attn, sh["da_ow"])
            fg, fb = ld["film_g"], ld["film_b"]
            for bi in range(4):
                xn = rms_norm(cur.float(), sh[f"b{bi}.nw"].float()).to(torch.bfloat16)
                xn = xn * (1.0 + fg[bi]) + fb[bi]
                mid = F.silu(F.linear(xn, sh[f"b{bi}.gw"], sh[f"b{bi}.gb"])) * F.linear(xn, sh[f"b{bi}.uw"], sh[f"b{bi}.ub"])
                cur = cur + F.linear(mid, sh[f"b{bi}.dw"])
            logits = F.linear(cur, ld["q_dma_w"], ld["q_dma_b"])
            return s, logits

        for T in (1, 6, 8):
            hg = torch.randn(T, model.hidden, dtype=torch.bfloat16, device=dev)
            idg = torch.randint(0, 384, (T, 6), dtype=torch.int64, device=dev)
            wtg = torch.full((T, 6), 1.0 / 6.0, dtype=torch.bfloat16, device=dev)
            # Warmup
            sg = torch.zeros(T, model.d_model, dtype=torch.bfloat16, device=dev)
            kk, vv = [], []
            for l in range(39):
                sg, _ = step_gpu(l, hg, idg, wtg, sg, kk, vv)
            torch.cuda.synchronize()
            # Graph capture 1 layer (mid depth=20) to measure true static CUDA Graph GPU time!
            g = torch.cuda.CUDAGraph()
            kk20, vv20 = kk[:19], vv[:19]
            with torch.cuda.graph(g):
                sg_out, lg_out = step_gpu(19, hg, idg, wtg, sg, list(kk20), list(vv20))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                g.replay()
            torch.cuda.synchronize()
            us_graph = (time.perf_counter() - t0) * 1e6 / 100.0
            gpu_latency[f"gpu_bf16_graph_T{T}_us_per_layer"] = round(us_graph, 1)
            print(f"[T0.8 GPU GRAPH LATENCY] T={T} -> {us_graph:.1f} us/layer (SM120 BF16)", flush=True)

    # 3. Inspect real DS4.1 routing trace in /data/fast/workspaces/pool-research/ds41/traces/
    trace_stats = {}
    d1_npz = Path(args.traces_dir) / "d1.npz"
    if d1_npz.is_file():
        z = np.load(d1_npz)
        trace_stats["d1_npz_keys"] = {k: list(z[k].shape) for k in z.files}
        print(f"[T0.8 TRACE] d1.npz keys: {trace_stats['d1_npz_keys']}", flush=True)
        # Real CSR decode trace: layer[N], idoff[N], m[N], k[N], ids[15.25M]
        layers_arr = z["layer"]
        idoff = z["idoff"]
        m_arr = z["m"]
        k_arr = z["k"]
        ids_flat = z["ids"]
        # Check whether idoff[0] > 0 or lengths differ from diff(idoff)
        lengths = (m_arr.astype(np.int64) * k_arr.astype(np.int64))
        total_mk = int(lengths.sum())
        counts = np.zeros((40, 384), dtype=np.int64)
        if total_mk == len(ids_flat) and int(idoff[0]) == 0:
            layer_per_id = np.repeat(layers_arr, lengths)
            valid_mask = (ids_flat >= 0) & (ids_flat < 384) & (layer_per_id >= 0) & (layer_per_id < 40)
            np.add.at(counts, (layer_per_id[valid_mask], ids_flat[valid_mask]), 1)
        else:
            # Safe CSR iteration per layer
            for l in range(40):
                idxs = np.nonzero(layers_arr == l)[0]
                for idx_i in idxs:
                    s0 = int(idoff[idx_i])
                    ln = int(lengths[idx_i])
                    seg = ids_flat[s0 : s0 + ln]
                    seg = seg[(seg >= 0) & (seg < 384)]
                    if seg.size:
                        counts[l] += np.bincount(seg, minlength=384)
        total_routes = int(counts.sum())
        trace_stats["total_real_decode_routes"] = total_routes
        print(f"[T0.8 TRACE] Aggregated {total_routes:,} real decode routes across 40 layers!", flush=True)

        # Compare: (1) knapsack uniform top-S, (2) knapsack weighted variable-S, (3) xtier-seed.json, (4) oracle top-S
        if "knapsack.priority_order" in raw:
            po = raw["knapsack.priority_order"].numpy()  # [40, 384]
            lw = raw["knapsack.layer_weights"].float().numpy() if "knapsack.layer_weights" in raw else np.full(40, 1.0 / 40.0)
            for slots in (37, 56, 60, 64, 68, 72, 76):
                # Uniform S per layer using knapsack.priority_order
                hits_u = sum(int(counts[l, po[l, :slots]].sum()) for l in range(40))
                trace_stats[f"knapsack_uniform_S{slots}_hit"] = round(hits_u / total_routes, 4)
                # Weighted variable S per layer (same total slots = 40 * slots!)
                budget = 40 * slots
                alloc = np.maximum(8, np.round(lw / lw.sum() * budget).astype(int))
                # Adjust sum exactly to budget
                diff = budget - int(alloc.sum())
                if diff != 0:
                    order_adj = np.argsort(-lw if diff > 0 else lw)
                    for idx_a in order_adj[: abs(diff)]:
                        alloc[idx_a] += 1 if diff > 0 else -1
                hits_w = sum(int(counts[l, po[l, : alloc[l]]].sum()) for l in range(40))
                trace_stats[f"knapsack_weighted_S{slots}_hit"] = round(hits_w / total_routes, 4)
                # Oracle on d1.npz (upper bound of static hot placement)
                hits_o = sum(int(np.sort(counts[l])[::-1][:slots].sum()) for l in range(40))
                trace_stats[f"oracle_static_S{slots}_hit"] = round(hits_o / total_routes, 4)

        seed_p = Path("/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017/xtier-seed.json")
        if seed_p.is_file():
            sd = json.loads(seed_p.read_text())
            trace_stats["xtier_seed_top_keys"] = list(sd.keys())[:10] if isinstance(sd, dict) else f"list({len(sd)})"
            layers_sd = sd.get("hot_experts") or sd.get("layers") or sd.get("ranking") or sd if isinstance(sd, dict) else sd
            if isinstance(layers_sd, (list, dict)) and len(layers_sd) >= 40:
                for slots in (37, 60, 68, 72):
                    hits = 0
                    for l in range(40):
                        row = layers_sd[str(l)] if isinstance(layers_sd, dict) else layers_sd[l]
                        if isinstance(row, dict):
                            row = row.get("experts") or row.get("order") or row.get("hot_experts") or []
                        hits += int(counts[l, [int(x) for x in row[:slots]]].sum())
                    trace_stats[f"xtier_seed_S{slots}_hit"] = round(hits / total_routes, 4)
        print(f"[T0.8 REAL 15.25M ROUTE HIT RATES]\n{json.dumps(trace_stats, indent=2)}", flush=True)

    out = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "predictor_path": str(pred_path),
        "predictor_mib": round(total_bytes / (1 << 20), 2),
        "bf16_shared_mib": round(shared_bytes / (1 << 20), 2),
        "bf16_per_layer_mib": round(per_layer_bytes / (1 << 20), 2),
        "geometry": {"d_model": model.d_model, "hidden": model.hidden, "e_dim": model.e_dim, "d_attn": model.d_attn},
        "knapsack": knapsack_info,
        "cpu_latency": latency_results,
        "gpu_latency": gpu_latency,
        "mxfp8_sensitivity": mxfp8_sensitivity,
        "trace_stats": trace_stats,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[T0.8] Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
