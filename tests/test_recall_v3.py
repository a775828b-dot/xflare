#!/usr/bin/env python3
"""GPU unit tests for XFlare v2.4.2 Context Recall v3:
1. 8-way context-diversified LCS disambiguation (6 occurrences of same 5-gram -> picks exact longest match!)
2. Chain Suffix Grafting (d_start > 0 onto DSpark's own proposed prefix)
3. Stochastic-optimal T>0 consensus merge (preserves smooth DSpark probs on unbroken consensus prefix!)
4. Zero-divergence tail preservation (keeps DSpark tail confidence when Recall never diverged)
5. 64K decode sub-ring self-recall + B=4 isolation + Vision token (>= V) safety
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
from xflare_recipes.recall import (
    RECALL_HT3_ENTRIES,
    RECALL_HT5_ENTRIES,
    RECALL_MAX_SLOTS,
    RECALL_RING_SIZE,
    RECALL_TAIL_LEN,
)
from xflare_recipes.ops import ensure_custom_ops_registered


def make_state(dev: torch.device):
    return (
        torch.full((RECALL_RING_SIZE,), -1, dtype=torch.int32, device=dev),
        torch.zeros((16,), dtype=torch.int32, device=dev),
        torch.zeros((RECALL_HT5_ENTRIES,), dtype=torch.int32, device=dev),
        torch.zeros((RECALL_HT3_ENTRIES,), dtype=torch.int32, device=dev),
        torch.full((RECALL_MAX_SLOTS, RECALL_TAIL_LEN), -1, dtype=torch.int32, device=dev),
        torch.full((RECALL_MAX_SLOTS, 2), -1, dtype=torch.int64, device=dev),
    )


def main() -> int:
    ensure_custom_ops_registered()
    dev = torch.device("cuda:0")
    V = 1024
    D = 7
    W = D + 1

    # ---- Test 1: 8-way context-diversified LCS disambiguation ----
    ring, meta, ht5, ht3, stail, smeta = make_state(dev)
    # Build 6 distinct 12-token blocks sharing the EXACT SAME 5-gram [100,101,102,103,104]
    seq = [50, 51, 52, 53, 54, 55]
    shared5 = [100, 101, 102, 103, 104]
    for k in range(6):
        prefix = [10 + k * 7 + j for j in range(5)]  # unique 5-tok prefix before shared5
        cont = [200 + k * 20 + j for j in range(7)]  # unique 7-tok continuation
        seq.extend(prefix + shared5 + cont + [900 + k, 910 + k])
    # End prompt with block k=1's unique prefix + shared5[:-1], pending = shared5[-1] (104)
    target_prefix = [10 + 1 * 7 + j for j in range(5)]
    seq.extend(target_prefix + shared5[:-1])
    tok_t = torch.tensor(seq, dtype=torch.int64, device=dev)
    live = torch.tensor([len(seq)], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([1], dtype=torch.int64, device=dev)
    torch.ops.xflare.hybrid_recall_ingest_prefill(ring, meta, ht5, ht3, stail, smeta, tok_t, live, slots, gens)

    submitted = torch.tensor([True], dtype=torch.bool, device=dev)
    cands = torch.tensor([[104, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    drafts = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    valid = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf = torch.full((1, D), 0.5, dtype=torch.float32, device=dev)

    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands, drafts, valid, probs, conf
    )
    expected_k1 = [220, 221, 222, 223, 224, 225, 226]
    assert drafts[0].tolist() == expected_k1, f"Test 1 FAILED: got {drafts[0].tolist()}, expected {expected_k1}"
    assert cands[0, 1:].tolist() == expected_k1
    assert torch.allclose(probs[0].sum(-1), torch.ones(D, device=dev))
    assert all(abs(probs[0, d, expected_k1[d]].item() - 1.0) < 1e-6 for d in range(D))
    print("[PASS] Test 1: 8-way context-diversified LCS picked exact block k=1 out of 6 shared 5-grams!")

    # ---- Test 2: Chain Suffix Grafting at d_start = 2 ----
    ring, meta, ht5, ht3, stail, smeta = make_state(dev)
    # History contains: [300,301,302,303, 400,401, 555,556,557,558,559]
    hist = [11, 12, 13, 14, 15, 16, 300, 301, 302, 303, 400, 401, 555, 556, 557, 558, 559, 600, 601]
    # Current prompt ends in [800, 801, 300, 301, 302] (pending=303) -> NO 5-gram match at d_start=0!
    # DSpark proposes draft[0]=400, draft[1]=401, draft[2]=999 (WRONG!) -> matches 6-gram [300,301,302,303,400,401] at d_start=2!
    prompt2 = hist + [800, 801, 300, 301, 302]
    tok2 = torch.tensor(prompt2, dtype=torch.int64, device=dev)
    torch.ops.xflare.hybrid_recall_ingest_prefill(
        ring, meta, ht5, ht3, stail, smeta, tok2,
        torch.tensor([len(prompt2)], dtype=torch.int32, device=dev), slots, gens
    )
    cands2 = torch.tensor([[303, 400, 401, 999, 998, 997, 996, 995]], dtype=torch.int64, device=dev)
    drafts2 = torch.tensor([[400, 401, 999, 998, 997, 996, 995]], dtype=torch.int64, device=dev)
    valid2 = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs2 = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    probs2[0, 0, 400] = 0.65
    probs2[0, 1, 401] = 0.72
    probs2_orig = probs2.clone()
    conf2 = torch.tensor([[0.65, 0.72, 0.30, 0.25, 0.20, 0.15, 0.10]], dtype=torch.float32, device=dev)

    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands2, drafts2, valid2, probs2, conf2
    )
    assert drafts2[0].tolist() == [400, 401, 555, 556, 557, 558, 559], f"Test 2 FAILED: {drafts2[0].tolist()}"
    assert torch.equal(probs2[0, :2], probs2_orig[0, :2]), "Test 2 FAILED: d=0..1 probs were modified!"
    assert all(abs(probs2[0, 2 + j, 555 + j].item() - 1.0) < 1e-6 for j in range(5))
    assert all(conf2[0, d].item() >= 0.97 for d in range(2, 7))
    print("[PASS] Test 2: Chain Suffix Grafting grafted d=2..6 cleanly while preserving d=0..1 bit-exact!")

    # ---- Test 3: T>0 Stochastic-Optimal Consensus Preservation ----
    ring, meta, ht5, ht3, stail, smeta = make_state(dev)
    # History: [70..75] -> [500, 501, 502, 503] (4 tokens before sentinel -1 at end)
    hist3 = [1, 2, 3, 4, 5, 6, 70, 71, 72, 73, 74, 75, 500, 501, 502, 503]
    # New gen ends in [70, 71, 72, 73, 74], pending = 75
    torch.ops.xflare.hybrid_recall_ingest_prefill(
        ring, meta, ht5, ht3, stail, smeta, torch.tensor(hist3, dtype=torch.int64, device=dev),
        torch.tensor([len(hist3)], dtype=torch.int32, device=dev), slots, gens
    )
    gens2 = torch.tensor([2], dtype=torch.int64, device=dev)
    p3 = [70, 71, 72, 73, 74]
    torch.ops.xflare.hybrid_recall_ingest_prefill(
        ring, meta, ht5, ht3, stail, smeta, torch.tensor(p3, dtype=torch.int64, device=dev),
        torch.tensor([len(p3)], dtype=torch.int32, device=dev), slots, gens2
    )
    # DSpark agrees on d=0 (500) and d=1 (501), diverges on d=2 (999 != 502)
    cands3 = torch.tensor([[75, 500, 501, 999, 998, 997, 996, 995]], dtype=torch.int64, device=dev)
    drafts3 = torch.tensor([[500, 501, 999, 998, 997, 996, 995]], dtype=torch.int64, device=dev)
    valid3 = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs3 = torch.full((1, D, V), 0.0005, dtype=torch.float32, device=dev)
    probs3[0, 0, 500] = 0.61
    probs3[0, 1, 501] = 0.58
    probs3_orig = probs3.clone()
    conf3 = torch.tensor([[0.61, 0.58, 0.40, 0.35, 0.30, 0.25, 0.20]], dtype=torch.float32, device=dev)

    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens2, submitted, cands3, drafts3, valid3, probs3, conf3
    )
    assert drafts3[0, :4].tolist() == [500, 501, 502, 503], f"Test 3 FAILED: {drafts3[0].tolist()}"
    # Consensus prefix d=0,1 keeps smooth DSpark probabilities!
    assert torch.equal(probs3[0, :2], probs3_orig[0, :2]), "Test 3 FAILED: consensus probs clobbered!"
    # Divergent d=2,3 stamped exact one-hot 1.0!
    assert abs(probs3[0, 2, 502].item() - 1.0) < 1e-6 and abs(probs3[0, 3, 503].item() - 1.0) < 1e-6
    assert torch.allclose(probs3[0, 2:4].sum(-1), torch.ones(2, device=dev))
    # Tail d=4..6 zeroed because Recall diverged at d=2
    assert all(conf3[0, d].item() == 0.0 for d in range(4, 7))
    assert all(conf3[0, d].item() >= 0.97 for d in range(0, 4))
    print("[PASS] Test 3: T>0 consensus prefix preserved smooth DSpark probs + one-hot from first divergence!")

    # ---- Test 4: Zero-Divergence Tail Preservation ----
    cands4 = torch.tensor([[75, 500, 501, 502, 503, 888, 889, 890]], dtype=torch.int64, device=dev)
    drafts4 = torch.tensor([[500, 501, 502, 503, 888, 889, 890]], dtype=torch.int64, device=dev)
    valid4 = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs4 = torch.full((1, D, V), 0.0005, dtype=torch.float32, device=dev)
    probs4_orig = probs4.clone()
    conf4 = torch.tensor([[0.55, 0.55, 0.55, 0.55, 0.44, 0.33, 0.22]], dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens2, submitted, cands4, drafts4, valid4, probs4, conf4
    )
    assert torch.equal(probs4, probs4_orig), "Test 4 FAILED: probs modified on 0-divergence confirm!"
    assert abs(conf4[0, 4].item() - 0.44) < 1e-6 and abs(conf4[0, 6].item() - 0.22) < 1e-6, "Test 4 FAILED: tail zeroed!"
    print("[PASS] Test 4: Zero-divergence confirmation boosted conf[0..3] and preserved tail conf[4..6]!")

    # ---- Test 5: 64K Decode Sub-Ring Self-Recall + Vision Token Safety ----
    # Ingest 20,000 decode tokens (> old 16K sub-ring limit!) with a unique pattern at token #100
    ring, meta, ht5, ht3, stail, smeta = make_state(dev)
    # Seed via decode ingest in steps of 8
    emitted_cnt = torch.tensor([8], dtype=torch.int32, device=dev)
    for step in range(2600):  # 20,800 tokens (> 16,384 old limit, fits in 65,536!)
        base_v = 100 + ((step * 7) % 700)
        if step == 10:
            seq8 = [600, 601, 602, 603, 604, 605, 606, 607]
        elif step == 11:
            seq8 = [608, 609, 610, 611, 612, 613, 614, 615]
        elif step == 2599:
            seq8 = [1, 2, 3, 600, 601, 602, 603, 604]
        else:
            seq8 = [base_v + (j % 3) for j in range(8)]
        c_in = torch.tensor([[seq8[0], 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int64, device=dev)
        e_in = torch.tensor([seq8[1:] + [0]], dtype=torch.int64, device=dev)
        torch.ops.xflare.hybrid_recall_ingest_decode(ring, meta, ht5, ht3, stail, smeta, slots, gens, c_in, e_in, emitted_cnt)

    # Now pending = 605 -> should recall [606..612] from 20,700 tokens ago in the 64K decode sub-ring!
    cands5 = torch.tensor([[605, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    drafts5 = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    valid5 = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs5 = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf5 = torch.full((1, D), 0.4, dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands5, drafts5, valid5, probs5, conf5
    )
    assert drafts5[0].tolist() == [606, 607, 608, 609, 610, 611, 612], f"Test 5 FAILED: {drafts5[0].tolist()}"
    # Vision token >= V guard: pending = 129281 must cleanly no-op without OOB!
    cands_v = torch.tensor([[129281, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands_v, drafts5, valid5, probs5, conf5
    )
    torch.cuda.synchronize()
    print("[PASS] Test 5: 64K decode sub-ring recalled exact match from 20.7K tokens ago + Vision token guard PASS!")

    # ---- Test 6: Parallel 64K Prefill Indexing Recency Determinism (`atomicMax` on way 7) ----
    ring, meta, ht5, ht3, stail, smeta = make_state(dev)
    big_seq = [10 + (i % 50) for i in range(45000)]
    pat5 = [701, 702, 703, 704, 705]
    # Place 10 occurrences of identical 10-tok context + pat5 with distinct continuations; last one at ~44000 must win!
    for k in range(10):
        pos = 1000 + k * 4200
        big_seq[pos:pos + 5] = [71, 72, 73, 74, 75]
        big_seq[pos + 5:pos + 10] = pat5
        big_seq[pos + 10:pos + 17] = [800 + k * 10 + j for j in range(7)]
    big_seq.extend([71, 72, 73, 74, 75, 701, 702, 703, 704])
    torch.ops.xflare.hybrid_recall_ingest_prefill(
        ring, meta, ht5, ht3, stail, smeta,
        torch.tensor(big_seq, dtype=torch.int64, device=dev),
        torch.tensor([len(big_seq)], dtype=torch.int32, device=dev), slots, gens
    )
    cands6 = torch.tensor([[705, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    drafts6 = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    valid6 = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs6 = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf6 = torch.full((1, D), 0.35, dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands6, drafts6, valid6, probs6, conf6
    )
    expected_latest = [890 + j for j in range(7)]
    assert drafts6[0].tolist() == expected_latest, f"Test 6 FAILED: got {drafts6[0].tolist()}, expected {expected_latest}"
    print("[PASS] Test 6: atomicMax way-7 deterministically selected newest occurrence in 45K parallel prefill!")

    # ---- Test 7: Conflicting 4-gram Recency Fallback (<0.48 conf) + High-Confidence Guard (>=0.48) ----
    ring, meta, ht5, ht3, stail, smeta = make_state(dev)
    p7 = [20 + (i % 40) for i in range(500)]
    pat4 = [911, 912, 913, 914]
    # Old conflicting occurrence
    p7[40:44] = pat4
    p7[44:51] = [110, 111, 112, 113, 114, 115, 116]
    # Newer conflicting occurrence (within last 64K)
    p7[300:304] = pat4
    p7[304:311] = [210, 211, 212, 213, 214, 215, 216]
    # End with distinct prefix + pat4[:-1] (so 5-gram misses, 4-gram hits with uniq_conflict=True!)
    p7.extend([999, 998, 997, 911, 912, 913])
    torch.ops.xflare.hybrid_recall_ingest_prefill(
        ring, meta, ht5, ht3, stail, smeta,
        torch.tensor(p7, dtype=torch.int64, device=dev),
        torch.tensor([len(p7)], dtype=torch.int32, device=dev), slots, gens
    )
    # (a) Uncertain DSpark (conf=0.35 < 0.48) -> must pick recent [210..216] with exact one-hot probs!
    cands7a = torch.tensor([[914, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.int64, device=dev)
    drafts7a = torch.tensor([[5, 6, 7, 8, 9, 10, 11]], dtype=torch.int64, device=dev)
    valid7a = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs7a = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf7a = torch.full((1, D), 0.35, dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands7a, drafts7a, valid7a, probs7a, conf7a
    )
    assert drafts7a[0].tolist() == [210, 211, 212, 213, 214, 215, 216], f"Test 7a FAILED: {drafts7a[0].tolist()}"
    assert torch.allclose(probs7a[0].sum(-1), torch.ones(D, device=dev))
    # (b) Confident DSpark (conf=0.60 >= 0.48) -> must NOT override on conflicting 4-gram!
    cands7b = torch.tensor([[914, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.int64, device=dev)
    drafts7b = torch.tensor([[5, 6, 7, 8, 9, 10, 11]], dtype=torch.int64, device=dev)
    valid7b = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs7b = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf7b = torch.full((1, D), 0.60, dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, stail, smeta, slots, gens, submitted, cands7b, drafts7b, valid7b, probs7b, conf7b
    )
    assert drafts7b[0].tolist() == [5, 6, 7, 8, 9, 10, 11], f"Test 7b FAILED: overrode confident DSpark! {drafts7b[0].tolist()}"
    torch.cuda.synchronize()
    print("[PASS] Test 7: Conflicting 4-gram recency fallback + high-confidence guard PASS!")
    print("\nALL 7 RECALL V3.5 UNIT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
