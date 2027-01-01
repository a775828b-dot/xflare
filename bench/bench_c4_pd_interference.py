#!/usr/bin/env python3
"""
XFlare v0.10.1 c=4 PD Interference & Chunk-Prefill Benchmark Suite.

Implements all 5 hard experimental specifications:
1. Anti-prefix-cache false hit (Page-0 unique Nonce + diverse systems/code corpus)
   with exact token calibration using the Core's embedded `frontend.tokenizer`
   from `model.safetensors`, keeping prompt_tokens strictly in [T - 16, T].
2. Dual `/metrics` diffing: Prometheus `GET /metrics` (text/plain) + `GET /metrics?format=json`
   before/after each sub-experiment (`Δprefill_launches`, `Δprefill_tokens`,
   `real_avg_chunk_tokens`, `Δreused_tokens`, `Δhost_reused_tokens`,
   `Δflare_scheduler_*`, `Δflare_speculative_rounds_total`, etc.).
3. Single-threaded `asyncio` raw TCP (`TCP_NODELAY`) SSE streaming client with
   nanosecond `time.perf_counter_ns()` timestamps, measuring BOTH:
   - `Burst ITL` (true speculative step freeze cadence, coalescing intra-step flushes < 2ms)
   - `Raw SSE ITL` & `Per-Token ITL`
   plus stall counts & stall time % for >100ms / >200ms / >500ms / >1000ms.
4. `Exp-4A` (cold / slow-zone secant-poisoned state immediately after `Exp-3`) vs
   `Exp-4B` (full-ladder pre-warmed state within <15s TTL).
5. Supports DS4.1 default baseline (`ds41_default`), CLI A/B suites (`ds41_c1`,
   `ds41_c2`, `ds41_c3`), and GLM-5.4 core suite (`glm54_core`).
"""

import argparse
import asyncio
import json
import math
import os
import re
import socket
import struct
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from tokenizers import Tokenizer


# ---------------------------------------------------------------------------
# Diverse technical / code corpus (zero repetitive-token routing collapse)
# ---------------------------------------------------------------------------
CORPUS_BLOCKS: List[str] = [
    """Section: Rust Lock-Free Ring Buffer Internals
In high-frequency telemetry pipelines, single-producer single-consumer (SPSC) rings rely on
acquire-release atomic fences rather than full sequential consistency. Aligning head and tail
indices to separate 64-byte cache lines prevents false sharing across NUMA domains.
```rust
#[repr(align(64))]
pub struct CachePadded<T>(pub T);

pub fn try_push(&self, item: u64) -> Result<(), u64> {
    let head = self.head.0.load(Ordering::Relaxed);
    let tail = self.tail.0.load(Ordering::Acquire);
    if head.wrapping_sub(tail) >= self.capacity {
        return Err(item);
    }
    unsafe { *self.buf.add(head & self.mask) = item; }
    self.head.0.store(head.wrapping_add(1), Ordering::Release);
    Ok(())
}
```
When paired with batched doorbell writes over PCIe Gen5, tail latency remains sub-microsecond
even under heavy interrupt coalescing and background DMA ring reclamation.""",

    """Section: CUDA SM120 Blackwell Warp Scheduling & Persisting L2
On Blackwell SM120 streaming multiprocessors, asynchronous tensor memory copies overlap with
FP4/FP8 MMA instructions inside warp-specialized producer/consumer clusters. Reserving a
persisting L2 cache window via `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)` pins hot
attention projection weights and rotary embeddings while streaming cold MoE slabs with
non-temporal eviction hints (`evict_first`).
```cuda
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}
```
Careful register pressure budgeting (keeping live registers under 128 per thread) ensures at
least two concurrent warps per sub-partition can hide DRAM and PCIe mapped-host stalls.""",

    """Section: Linux io_uring Direct NVMe Striping Architecture
Modern NVMe Gen5 SSDs sustain over 14 GB/s sequential throughput per drive, but POSIX
buffered reads incur page-cache spinlock contention and redundant kernel-to-user copies.
Opening block files with `O_DIRECT | O_RDONLY` and submitting SQEs through registered fixed
buffers eliminates TLB shootdowns across 128-thread dual-socket EPYC systems.
```c
struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
io_uring_prep_read_fixed(sqe, fd_idx, aligned_ptr, chunk_bytes, file_offset, buf_idx);
sqe->flags |= IOSQE_FIXED_FILE;
```
Striping 2 MiB extents across four independent PCIe root complexes balances queue depth and
prevents single-controller thermal throttling during sustained model weight cold-tier reads.""",

    """Section: AMD EPYC NUMA NPS4 Memory Interleaving & AVX-512 Streaming Stores
Dual-socket EPYC 9334 processors configured in NPS4 expose eight NUMA nodes with distinct
DDR5 memory channels. Pinning worker threads to physical cores on their home CCD minimizes
Infinity Fabric cross-socket hops. During scale-factor repacking, issuing `_mm512_stream_si512`
non-temporal stores bypasses Read-For-Ownership (RFO) cache-line fills, effectively doubling
usable write bandwidth while preserving L3 residency for active expert matrices.
```cpp
for (size_t row = 0; row < rows; row += 4) {
    __m512i v0 = _mm512_loadu_si512(src + row * stride);
    _mm512_stream_si512(dst + row * stride, v0);
}
_mm_sfence();
```
Monitoring `perf stat` L3 miss ratios and DRAM CAS counters verifies zero remote-node spills.""",

    """Section: Distributed Raft Log Compaction & Snapshot Streaming
Consensus state machines decouple Raft log replication from deterministic state application
using bounded ring queues. When followers lag behind the leader's compacted index, chunked
`InstallSnapshot` RPCs stream zstd-compressed RocksDB SSTables while throttling background
compaction IO so election heartbeats never miss their randomized 150-300 ms deadline.
```go
type SnapshotChunk struct {
    Term      uint64
    LastIndex uint64
    Offset    int64
    Payload   []byte
    Done      bool
}
```
Pre-vote extensions and leader lease verification prevent disruptive term inflation during
asymmetric network partitions and transient Top-of-Rack switch microbursts.""",

    """Section: SSA Compiler Intermediate Representation & Register Coalescing
Static Single Assignment form simplifies sparse conditional constant propagation, global value
numbering, and loop-invariant code motion by ensuring every virtual register has exactly one
definition site. During phi-elimination, linear-scan or graph-coloring allocators coalesce
non-interfering live ranges to remove redundant register-to-register moves across basic block
edges before instruction scheduling handles pipeline latency constraints.
```llvm
define dso_local float @fma_kernel(float %a, float %b, float %c) local_unnamed_addr {
entry:
  %mul = fmul fast float %a, %b
  %add = fadd fast float %mul, %c
  ret float %add
}
```
Dominator tree construction via Lengauer-Tarjan remains linear-ish even on pathological CFGs.""",

    """Section: LSM-Tree Write Amplification & Leveled Compaction Tradeoffs
Log-Structured Merge trees convert random key-value mutations into sequential WAL appends and
sorted MemTable flushes. Leveled compaction bounds space amplification near 1.1x by merging
overlapping SSTable key ranges from level L into level L+1, whereas tiered compaction lowers
write amplification at the expense of higher point-lookup Bloom filter probes and read tail
latency under mixed Zipfian workloads.
```sql
CREATE TABLE telemetry_events (
    tenant_id BIGINT NOT NULL,
    ts_ns     BIGINT NOT NULL,
    metric    TEXT   NOT NULL,
    val_f64   DOUBLE PRECISION,
    PRIMARY KEY (tenant_id, ts_ns, metric)
);
```
Prefix Bloom filters accelerate range scans over monotonically increasing timestamp keys.""",

    """Section: QUIC Transport Congestion Control & Loss Recovery
Built atop UDP, QUIC integrates TLS 1.3 key exchange into a single handshake round trip and
eliminates TCP head-of-line blocking by multiplexing independent byte streams inside encrypted
packets. Monotonically increasing packet numbers remove retransmission ambiguity for RTT
estimation, while BBRv2 pacing modulates delivery rate against estimated bottleneck bandwidth
and minimum propagation delay to keep router queues shallow.
```python
def update_rtt(srtt_ms: float, rttvar_ms: float, latest_ms: float) -> tuple[float, float]:
    diff = abs(srtt_ms - latest_ms)
    rttvar_ms = 0.75 * rttvar_ms + 0.25 * diff
    srtt_ms = 0.875 * srtt_ms + 0.125 * latest_ms
    return srtt_ms, rttvar_ms
```
Connection migration via opaque 64-bit Connection IDs survives NAT rebinding transparently.""",

    """Section: Multi-Head Latent Attention (MLA) KV Cache Compression
Rather than storing uncompressed full-dimension Key and Value projections per attention head,
MLA projects hidden states into a shared low-rank latent vector `c_KV` concatenated with a
decoupled RoPE positional key `k_R`. Absorbing the up-projection matrix `W_UK` into query
weights during decode turns memory-bandwidth-bound attention into matrix-vector contractions
over dramatically smaller paged KV blocks, enabling 512K-1M token contexts on a single 72 GB GPU.
Quantizing latent KV blocks into NVFP4/MXFP8 with per-block micro-scales further shrinks VRAM
footprint while keeping perplexity drift below 0.002 NLL across long-context needle benchmarks.""",

    """Section: Speculative Decoding Draft Trees & Adaptive Verification
Auto-regressive transformer decoding is severely memory-bandwidth bound at small batch sizes.
Parallel multi-token prediction (MTP / DFlash2) drafts `d` candidate future tokens per step
and verifies all `d+1` positions in a single forward pass. Acceptance probability depends on
domain entropy: structured code and JSON often accept 4-6 tokens per step, whereas creative
prose accepts 2-3. Adaptive verification alpha dynamically trims draft depth when batch size
grows so CPU cold-expert latency does not erase speculative speedup.""",

    """Section: ELF Dynamic Linking, PLT/GOT Resolution & Relro Hardening
When Linux loads a dynamically linked executable, `ld.so` maps shared objects according to
`DT_NEEDED` entries and resolves symbol references through the Global Offset Table (GOT).
Lazy binding defers Procedure Linkage Table (PLT) stub resolution until first invocation,
whereas full RELRO (`-Wl,-z,relro,-z,now`) resolves all external symbols eagerly at startup
and marks the GOT read-only to harden against arbitrary write exploitation primitives.""",

    """Section: PCIe 5.0 Root Complex Topology & P2P DMA Ordering
On PCIe Gen5 x16 links delivering ~63 GB/s unidirectional wire bandwidth, DMA engine overlap
depends on Max Payload Size (MPS = 256/512B), Max Read Request Size (MRRS = 4096B), and
relaxed ordering bits. Avoid placing high-bandwidth GPUs behind PLX switches shared with
striped NVMe arrays; direct CPU root-port attachment eliminates peer-to-peer credit starvation
and keeps host-to-device pinned copy latency predictable under full bidirectional load.""",
]

DECODE_PROMPTS: List[str] = [
    (
        "Write an exhaustive, deeply technical 4,000-word Rust and CUDA systems engineering "
        "manual with full production-ready source code (never summarize, never use placeholders, "
        "never stop early). Cover all six chapters in thorough detail:\n"
        "Chapter 1: Lock-free MPMC bounded queues in Rust with cache-line padding, acquire/release "
        "fences, ABA prevention, and full unit tests.\n"
        "Chapter 2: Linux io_uring asynchronous direct-IO NVMe engine with fixed buffer registration "
        "and multi-ring thread-per-core dispatch in Rust.\n"
        "Chapter 3: CUDA SM120 Blackwell warp-specialized GEMM epilogue with shared-memory swizzling, "
        "async copy pipelines, and PTX inline assembly.\n"
        "Chapter 4: NUMA-aware hugepage slab allocator in Rust with per-CPU magazines and zero-RFO "
        "AVX-512 streaming repacking.\n"
        "Chapter 5: Distributed Raft consensus log replication, snapshot chunking, and linearizable "
        "read-index implementation.\n"
        "Chapter 6: End-to-end latency histogram instrumentation (HDR histogram) and flamegraph "
        "profiling methodology.\n"
        "Begin Chapter 1 immediately with complete compilable code and line-by-line analysis."
    ),
    (
        "Write a comprehensive, textbook-grade 4,000-word implementation guide for building a "
        "high-performance hybrid CPU+GPU LLM inference runtime in Rust and C++/CUDA. Provide "
        "complete code listings and mathematical derivations for every section without abbreviating:\n"
        "1. Paged KV-cache block manager with radix-tree prefix caching and zero-copy Host-RAM L2 offload.\n"
        "2. Continuous batching chunked-prefill scheduler with cost-model estimation, starvation "
        "prevention, and latency SLA budgeting.\n"
        "3. Mixture-of-Experts dynamic hot-expert cache with W-TinyLFU doorkeeper admission and "
        "asynchronous DMA slot swapping.\n"
        "4. Multi-Token Prediction (MTP) speculative decoding verification kernel and rejection sampling.\n"
        "5. OpenAI-compatible HTTP/1.1 + SSE streaming server built on epoll/tokio with backpressure.\n"
        "Start directly with Section 1 and full Rust struct definitions and implementations."
    ),
    (
        "Author a complete 4,000-word compiler and database internals monograph containing full "
        "executable algorithms, data structures, and worked examples (do not truncate or skip steps):\n"
        "Part A: SSA form construction (dominance frontiers, Cytron et al. algorithm, phi placement, "
        "and variable renaming) implemented cleanly in Rust.\n"
        "Part B: Graph-coloring register allocator with Briggs/George coalescing and spill-cost heuristics.\n"
        "Part C: Concurrent B+Tree with optimistic lock coupling (OLC) and epoch-based memory reclamation.\n"
        "Part D: Vectorized columnar query execution engine using AVX-512 SIMD predicates and late materialization.\n"
        "Part E: MVCC snapshot isolation transaction manager with write-skew detection and SSI.\n"
        "Proceed straight into Part A with full data structures and code."
    ),
    (
        "Write a detailed 4,000-word distributed storage and networking architecture specification "
        "with full Rust/C reference implementations and protocol state diagrams in ASCII (no shortcuts):\n"
        "1. QUIC packet framing, AEAD header protection, loss detection, and BBRv2 congestion control.\n"
        "2. RDMA Verbs reliable-connected queue-pair transport with registered memory regions and inline sends.\n"
        "3. Erasure-coded object storage (Reed-Solomon GF(2^8) Cauchy matrix encoding and SIMD reconstruction).\n"
        "4. Consistent hashing with bounded loads and virtual-node rebalance state machine.\n"
        "5. Distributed tracing context propagation and lock-free ring-buffer span exporter.\n"
        "Begin Section 1 right away with complete packet parsers and state transitions."
    ),
]


# ---------------------------------------------------------------------------
# Tokenizer loader from Helios Core model.safetensors
# ---------------------------------------------------------------------------
def load_core_tokenizer(core_dir: str) -> Tokenizer:
    sf_path = os.path.join(core_dir, "model.safetensors")
    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
        if "frontend.tokenizer" not in hdr:
            raise RuntimeError(f"'frontend.tokenizer' not found in {sf_path}")
        start, end = hdr["frontend.tokenizer"]["data_offsets"]
        f.seek(base + start)
        raw = f.read(end - start).decode("utf-8")
    return Tokenizer.from_str(raw)


class PromptBuilder:
    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self.chat_overhead: int = 0
        self.seq_counter: int = 0
        self.fixed_prefixes: Dict[int, str] = {}

    def _next_seq(self) -> int:
        self.seq_counter += 1
        return self.seq_counter

    def count_raw_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def build_cold_prompt(self, target_total_tokens: int, safety_margin: int = 3,
                          instruction_tail: str = " Reply with OK.") -> Tuple[str, int]:
        """Build a cold unique-Nonce prompt whose total prompt_tokens is strictly in [T-12, T]."""
        seq = self._next_seq()
        nonce = f"[NONCE-{uuid.uuid4().hex[:8]}-{seq:04d}] "
        target_user = max(8, target_total_tokens - self.chat_overhead - safety_margin)

        parts: List[str] = [nonce]
        idx = (seq * 5) % len(CORPUS_BLOCKS)
        para_no = 0
        # Accumulate diverse blocks until safely above target_user
        est_chars_needed = target_user * 5 + 512
        cur_chars = len(nonce)
        while cur_chars < est_chars_needed:
            blk = CORPUS_BLOCKS[(idx + para_no) % len(CORPUS_BLOCKS)]
            chunk = f"\n[Doc-{seq:04d}-{para_no:03d}-{uuid.uuid4().hex[:4]}]\n{blk}\n"
            parts.append(chunk)
            cur_chars += len(chunk)
            para_no += 1

        tail_ids = self.tok.encode(instruction_tail, add_special_tokens=False).ids
        body_text = "".join(parts)
        ids = self.tok.encode(body_text, add_special_tokens=False).ids
        while len(ids) < target_user:
            blk = CORPUS_BLOCKS[(idx + para_no) % len(CORPUS_BLOCKS)]
            chunk = f"\n[Doc-{seq:04d}-{para_no:03d}-{uuid.uuid4().hex[:4]}]\n{blk}\n"
            body_text += chunk
            para_no += 1
            ids = self.tok.encode(body_text, add_special_tokens=False).ids

        keep = max(4, target_user - len(tail_ids))
        trimmed_body = self.tok.decode(ids[:keep], skip_special_tokens=True)
        final_text = trimmed_body + instruction_tail

        # Fine-adjust in case BPE re-tokenization shifted by a few tokens
        cur_ids = self.tok.encode(final_text, add_special_tokens=False).ids
        guard = 0
        while len(cur_ids) > target_user and guard < 20:
            keep = max(4, keep - max(1, len(cur_ids) - target_user))
            trimmed_body = self.tok.decode(ids[:keep], skip_special_tokens=True)
            final_text = trimmed_body + instruction_tail
            cur_ids = self.tok.encode(final_text, add_special_tokens=False).ids
            guard += 1

        return final_text, len(cur_ids) + self.chat_overhead

    def build_decode_prompt(self, worker_id: int, target_total_tokens: int = 256) -> Tuple[str, int]:
        """Build a unique-Nonce long-decode prompt of ~target_total_tokens."""
        seq = self._next_seq()
        nonce = f"[DEC-NONCE-{uuid.uuid4().hex[:8]}-W{worker_id}-{seq:04d}] "
        base_instr = DECODE_PROMPTS[(worker_id + seq) % len(DECODE_PROMPTS)]
        base_text = nonce + base_instr
        target_user = max(32, target_total_tokens - self.chat_overhead - 3)
        cur_ids = self.tok.encode(base_text, add_special_tokens=False).ids

        if len(cur_ids) < target_user:
            # Pad context before instruction with diverse corpus so total prompt hits target
            pad_needed = target_user - len(cur_ids)
            pad_parts: List[str] = [nonce, "Background technical reference:\n"]
            para_no = 0
            while True:
                blk = CORPUS_BLOCKS[(worker_id * 3 + seq + para_no) % len(CORPUS_BLOCKS)]
                pad_parts.append(f"[Ref-{seq}-{para_no}] {blk}\n")
                para_no += 1
                cand = "".join(pad_parts)
                cand_ids = self.tok.encode(cand, add_special_tokens=False).ids
                if len(cand_ids) >= pad_needed + 16:
                    trimmed_pad = self.tok.decode(cand_ids[:pad_needed], skip_special_tokens=True)
                    base_text = trimmed_pad + "\n\nTask:\n" + base_instr
                    cur_ids = self.tok.encode(base_text, add_special_tokens=False).ids
                    break
        elif len(cur_ids) > target_user:
            # Keep instruction intact if target is small; only trim if much larger
            if target_total_tokens >= 256:
                cur_ids = cur_ids[:target_user]
                base_text = self.tok.decode(cur_ids, skip_special_tokens=True)
                cur_ids = self.tok.encode(base_text, add_special_tokens=False).ids

        return base_text, len(cur_ids) + self.chat_overhead

    def get_fixed_prefix(self, prefix_tokens: int) -> str:
        """Return a deterministic fixed prefix whose cached page count covers `prefix_tokens`."""
        if prefix_tokens in self.fixed_prefixes:
            return self.fixed_prefixes[prefix_tokens]
        # Construct fixed prefix cleanly aligned to 16-token KV pages.
        # Note: chat template adds start tokens before user text, and end tokens after user text.
        # To make the immutable prefix cover ~prefix_tokens (e.g. 2048), target raw user tokens = prefix_tokens.
        parts = [f"[SHARED-PREFIX-{prefix_tokens}-SEED-A9F2C1] Technical Specification Corpus:\n"]
        para_no = 0
        while True:
            blk = CORPUS_BLOCKS[para_no % len(CORPUS_BLOCKS)]
            parts.append(f"\n### Module {para_no:03d}\n{blk}\n")
            para_no += 1
            text = "".join(parts)
            ids = self.tok.encode(text, add_special_tokens=False).ids
            if len(ids) >= prefix_tokens + 32:
                # Trim right to prefix_tokens raw tokens (plus chat start tokens -> ~prefix_tokens cached pages)
                trimmed = self.tok.decode(ids[:prefix_tokens], skip_special_tokens=True)
                self.fixed_prefixes[prefix_tokens] = trimmed
                return trimmed

    def build_incremental_prompt(self, prefix_tokens: int, delta_tokens: int,
                                 is_warmup: bool = False) -> Tuple[str, int]:
        """Build `prefix_tokens_cached + delta_tokens_new` with guaranteed cache hit on prefix."""
        prefix = self.get_fixed_prefix(prefix_tokens)
        if is_warmup:
            # Append 24 dummy tokens so all full 16-token pages of `prefix` are committed to KV cache
            return prefix + "\n\n[WARMUP-COMMIT-PAGES] Acknowledge readiness in one word.", prefix_tokens + 16 + self.chat_overhead

        seq = self._next_seq()
        # Keep suffix safely <= delta_tokens - 16 so even with partial-page boundary (up to 15 tok)
        # + chat_end_tokens (~4 tok), actual Δprefill_tokens stays strictly <= delta_tokens!
        suffix_target = max(16, delta_tokens - 18)
        nonce = f"\n\n[INC-NONCE-{uuid.uuid4().hex[:8]}-{seq:04d}] Tool output update:\n"
        tail = " Summarize the key finding briefly."
        tail_ids = self.tok.encode(tail, add_special_tokens=False).ids

        parts = [nonce]
        para_no = 0
        idx = (seq * 7) % len(CORPUS_BLOCKS)
        while True:
            blk = CORPUS_BLOCKS[(idx + para_no) % len(CORPUS_BLOCKS)]
            parts.append(f"[Delta-{seq}-{para_no}] {blk}\n")
            para_no += 1
            s_text = "".join(parts)
            s_ids = self.tok.encode(s_text, add_special_tokens=False).ids
            if len(s_ids) >= suffix_target + 16:
                keep = max(8, suffix_target - len(tail_ids))
                trimmed = self.tok.decode(s_ids[:keep], skip_special_tokens=True) + tail
                break

        full = prefix + trimmed
        return full, self.count_raw_tokens(full) + self.chat_overhead

    def build_turn_delta(self, delta_tokens: int, tag: str) -> str:
        """Build a standalone user turn message of ~delta_tokens (for multi-turn Agent Exp-5)."""
        seq = self._next_seq()
        target_tok = max(16, delta_tokens - 14)
        nonce = f"[{tag}-{uuid.uuid4().hex[:8]}-{seq:04d}] "
        tail = " Analyze this output and produce the next concise action."
        tail_ids = self.tok.encode(tail, add_special_tokens=False).ids
        parts = [nonce]
        para_no = 0
        idx = (seq * 11) % len(CORPUS_BLOCKS)
        while True:
            blk = CORPUS_BLOCKS[(idx + para_no) % len(CORPUS_BLOCKS)]
            parts.append(f"[Turn-{seq}-{para_no}] {blk}\n")
            para_no += 1
            s_text = "".join(parts)
            s_ids = self.tok.encode(s_text, add_special_tokens=False).ids
            if len(s_ids) >= target_tok + 16:
                keep = max(8, target_tok - len(tail_ids))
                return self.tok.decode(s_ids[:keep], skip_special_tokens=True) + tail


# ---------------------------------------------------------------------------
# Raw asyncio HTTP/1.1 client (TCP_NODELAY, microsecond SSE timestamps)
# ---------------------------------------------------------------------------
async def http_get_text(host: str, port: int, path: str, accept: str = "*/*",
                        timeout: float = 15.0) -> Tuple[int, str]:
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    try:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Accept: {accept}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(req)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            raise RuntimeError(f"Empty HTTP response on GET {path}")
        parts = status_line.decode("latin1").strip().split(" ", 2)
        status_code = int(parts[1])

        headers: Dict[str, str] = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if line in (b"\r\n", b"\n", b""):
                break
            k, _, v = line.decode("latin1").partition(":")
            headers[k.strip().lower()] = v.strip()

        raw_body = await asyncio.wait_for(reader.read(), timeout=timeout)
        if headers.get("transfer-encoding", "").lower() == "chunked":
            body = _decode_chunked_bytes(raw_body)
        else:
            body = raw_body
        return status_code, body.decode("utf-8", errors="replace")
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


def _decode_chunked_bytes(raw: bytes) -> bytes:
    out = bytearray()
    pos = 0
    n = len(raw)
    while pos < n:
        crlf = raw.find(b"\r\n", pos)
        if crlf == -1:
            break
        size_str = raw[pos:crlf].split(b";", 1)[0].strip()
        if not size_str:
            break
        chunk_len = int(size_str, 16)
        pos = crlf + 2
        if chunk_len == 0:
            break
        out.extend(raw[pos:pos + chunk_len])
        pos += chunk_len + 2
    return bytes(out)


@dataclass
class SSEEvent:
    t_ns: int
    chars: int
    est_tokens: int


@dataclass
class StreamResult:
    tag: str
    t_send_ns: int
    t_first_tok_ns: Optional[int] = None
    t_end_ns: Optional[int] = None
    events: List[SSEEvent] = field(default_factory=list)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    text_sample: str = ""
    full_text: str = ""
    error: Optional[str] = None
    cancelled: bool = False
    http_status: int = 0

    @property
    def ttft_ms(self) -> Optional[float]:
        if self.t_first_tok_ns is None:
            return None
        return (self.t_first_tok_ns - self.t_send_ns) / 1e6

    @property
    def total_ms(self) -> Optional[float]:
        if self.t_end_ns is None:
            return None
        return (self.t_end_ns - self.t_send_ns) / 1e6


async def _iter_http_lines(reader: asyncio.StreamReader, is_chunked: bool,
                           read_timeout: float):
    """Yield decoded text lines incrementally with zero extra buffering."""
    if not is_chunked:
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
            if not line:
                break
            yield line
        return

    # Incremental HTTP/1.1 chunked transfer reader
    line_buf = bytearray()
    while True:
        size_line = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            # Consume trailing CRLF/trailers
            try:
                await asyncio.wait_for(reader.readline(), timeout=2.0)
            except Exception:
                pass
            break
        remaining = chunk_len
        while remaining > 0:
            piece = await asyncio.wait_for(reader.read(min(remaining, 8192)), timeout=read_timeout)
            if not piece:
                remaining = 0
                break
            remaining -= len(piece)
            line_buf.extend(piece)
            while True:
                nl = line_buf.find(b"\n")
                if nl == -1:
                    break
                out_line = bytes(line_buf[:nl + 1])
                del line_buf[:nl + 1]
                yield out_line
        # Consume chunk-terminating \r\n
        await asyncio.wait_for(reader.readexactly(2), timeout=read_timeout)
    if line_buf:
        yield bytes(line_buf)


async def post_chat_stream(
    host: str,
    port: int,
    payload: Dict[str, Any],
    tag: str,
    tokenizer: Optional[Tokenizer] = None,
    first_token_event: Optional[asyncio.Event] = None,
    ready_min_events: int = 1,
    ready_event: Optional[asyncio.Event] = None,
    keep_full_text: bool = False,
    read_timeout: float = 480.0,
) -> StreamResult:
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_head = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")

    t_send_ns = time.perf_counter_ns()
    res = StreamResult(tag=tag, t_send_ns=t_send_ns)
    writer = None
    text_chunks: List[str] = []

    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=30.0)
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        res.t_send_ns = time.perf_counter_ns()
        writer.write(req_head)
        writer.write(body_bytes)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
        if not status_line:
            res.error = "EOF before HTTP status"
            res.t_end_ns = time.perf_counter_ns()
            return res
        parts = status_line.decode("latin1").strip().split(" ", 2)
        res.http_status = int(parts[1])

        headers: Dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if hline in (b"\r\n", b"\n", b""):
                break
            k, _, v = hline.decode("latin1").partition(":")
            headers[k.strip().lower()] = v.strip()

        is_chunked = "chunked" in headers.get("transfer-encoding", "").lower()

        if res.http_status != 200:
            err_body = await asyncio.wait_for(reader.read(), timeout=15.0)
            res.error = f"HTTP {res.http_status}: {err_body[:400].decode('utf-8', errors='replace')}"
            res.t_end_ns = time.perf_counter_ns()
            return res

        if not payload.get("stream", False):
            raw = await asyncio.wait_for(reader.read(), timeout=read_timeout)
            t_done = time.perf_counter_ns()
            if is_chunked:
                raw = _decode_chunked_bytes(raw)
            obj = json.loads(raw.decode("utf-8"))
            usage = obj.get("usage") or {}
            res.prompt_tokens = usage.get("prompt_tokens")
            res.completion_tokens = usage.get("completion_tokens")
            choices = obj.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
                res.text_sample = txt[:160]
                if keep_full_text:
                    res.full_text = txt
                res.finish_reason = choices[0].get("finish_reason")
            res.t_first_tok_ns = t_done
            res.t_end_ns = t_done
            return res

        async for raw_line in _iter_http_lines(reader, is_chunked, read_timeout):
            t_now = time.perf_counter_ns()
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except Exception:
                continue

            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    res.prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    res.completion_tokens = int(usage["completion_tokens"])

            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    res.finish_reason = c0.get("finish_reason")
                delta = c0.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if res.t_first_tok_ns is None:
                        res.t_first_tok_ns = t_now
                        if first_token_event is not None:
                            first_token_event.set()
                    est_tok = 1
                    if tokenizer is not None:
                        try:
                            est_tok = max(1, len(tokenizer.encode(piece, add_special_tokens=False).ids))
                        except Exception:
                            est_tok = 1
                    res.events.append(SSEEvent(t_ns=t_now, chars=len(piece), est_tokens=est_tok))
                    if keep_full_text or len(res.text_sample) < 160:
                        text_chunks.append(piece)
                    if ready_event is not None and len(res.events) >= ready_min_events:
                        ready_event.set()

        res.t_end_ns = time.perf_counter_ns()
        if text_chunks:
            joined = "".join(text_chunks)
            res.text_sample = joined[:160]
            if keep_full_text:
                res.full_text = joined
        return res
    except asyncio.CancelledError:
        res.cancelled = True
        res.t_end_ns = time.perf_counter_ns()
        if text_chunks:
            joined = "".join(text_chunks)
            res.text_sample = joined[:160]
            if keep_full_text:
                res.full_text = joined
        return res
    except Exception as ex:
        res.error = f"{type(ex).__name__}: {ex}"
        res.t_end_ns = time.perf_counter_ns()
        return res
    finally:
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Prometheus + JSON Metrics Collector & Diff Engine
# ---------------------------------------------------------------------------
PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$")


def parse_prometheus(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE_RE.match(line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


async def fetch_metrics_snapshot(host: str, port: int) -> Dict[str, Any]:
    code_p, prom_txt = await http_get_text(host, port, "/metrics", accept="text/plain")
    code_j, json_txt = await http_get_text(host, port, "/metrics?format=json", accept="application/json")
    prom = parse_prometheus(prom_txt) if code_p == 200 else {}
    try:
        js = json.loads(json_txt) if code_j == 200 else {}
    except Exception:
        js = {}
    return {"ts_ns": time.perf_counter_ns(), "prom": prom, "json": js}


async def wait_server_idle(host: str, port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snap = await fetch_metrics_snapshot(host, port)
        active = snap["prom"].get("flare_active_requests", 0.0)
        queued = snap["prom"].get("flare_queued_requests", 0.0)
        if active == 0.0 and queued == 0.0:
            return
        await asyncio.sleep(0.05)


def compute_metrics_delta(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    bp = before["prom"]
    ap = after["prom"]
    all_keys = set(bp.keys()) | set(ap.keys())
    raw_delta: Dict[str, float] = {}
    for k in sorted(all_keys):
        d = ap.get(k, 0.0) - bp.get(k, 0.0)
        if abs(d) > 1e-12:
            raw_delta[k] = round(d, 6) if not d.is_integer() else int(d)

    # Extract graph launches
    graph_launches: Dict[str, int] = {}
    for k, v in raw_delta.items():
        if k.startswith("flare_graph_launches_total{"):
            m = re.search(r'kind="([^"]+)"', k)
            kind = m.group(1) if m else k
            graph_launches[kind] = int(v)

    # Extract scheduler executions & nanoseconds
    scheduler_execs: Dict[str, int] = {}
    scheduler_ns: Dict[str, int] = {}
    for k, v in raw_delta.items():
        if k.startswith("flare_scheduler_"):
            m = re.search(r'reason="([^"]+)"', k)
            reason = m.group(1) if m else k
            if "nanoseconds" in k:
                scheduler_ns[f"{k.split('{')[0]}:{reason}"] = int(v)
            else:
                scheduler_execs[f"{k.split('{')[0]}:{reason}"] = int(v)

    # Extract speculative rounds / emitted / offered by batch
    spec_rounds: Dict[str, int] = {}
    spec_rounds_by_batch: Dict[str, int] = {}
    spec_emitted = 0
    spec_offered = 0
    spec_accepted_from_drafts = 0
    spec_offered_from_drafts = 0
    for k, v in raw_delta.items():
        if k.startswith("flare_speculative_rounds_total{"):
            m = re.search(r'batch="(\d+)",width="(\d+)"', k)
            if m:
                b, w = m.group(1), m.group(2)
                spec_rounds[f"b{b}x{w}"] = int(v)
                spec_rounds_by_batch[b] = spec_rounds_by_batch.get(b, 0) + int(v)
        elif k.startswith("flare_speculative_emitted_tokens_total{"):
            spec_emitted += int(v)
        elif k.startswith("flare_speculative_offered_drafts_total{"):
            spec_offered += int(v)
        elif k.startswith("flare_speculative_drafts_total{"):
            if 'outcome="accepted"' in k:
                spec_accepted_from_drafts += int(v)
            elif 'outcome="offered"' in k:
                spec_offered_from_drafts += int(v)

    total_spec_rounds = sum(spec_rounds_by_batch.values())
    b4_share_pct = round(100.0 * spec_rounds_by_batch.get("4", 0) / total_spec_rounds, 2) if total_spec_rounds > 0 else 0.0
    accept_rate_pct = (
        round(100.0 * spec_accepted_from_drafts / spec_offered_from_drafts, 2)
        if spec_offered_from_drafts > 0
        else (round(100.0 * max(0, spec_emitted - total_spec_rounds) / spec_offered, 2) if spec_offered > 0 else None)
    )

    d_prefill_tok = int(raw_delta.get("flare_prefill_tokens_total", 0))
    d_gen_tok = int(raw_delta.get("flare_generated_tokens_total", 0))
    d_reused_tok = int(raw_delta.get("flare_cache_reused_tokens_total", 0))
    d_host_reused_tok = int(raw_delta.get("flare_host_cache_reused_tokens_total", 0))

    d_prefill_only = graph_launches.get("prefill", 0)
    d_term_prefill = graph_launches.get("terminal_prefill", 0)
    d_mixed = graph_launches.get("mixed", 0)
    d_prefill_launches = d_prefill_only + d_term_prefill
    d_prefill_plus_mixed = d_prefill_launches + d_mixed

    real_avg_chunk = round(d_prefill_tok / d_prefill_launches, 2) if d_prefill_launches > 0 else None
    real_avg_chunk_incl_mixed = round(d_prefill_tok / d_prefill_plus_mixed, 2) if d_prefill_plus_mixed > 0 else None
    real_main_chunk_excl_anchor = round(d_prefill_tok / d_prefill_only, 2) if d_prefill_only > 0 else real_avg_chunk

    # JSON metrics numeric diffs
    bj = before.get("json") or {}
    aj = after.get("json") or {}
    json_delta: Dict[str, Any] = {}
    for k in sorted(set(bj.keys()) | set(aj.keys())):
        bv, av = bj.get(k), aj.get(k)
        if isinstance(bv, (int, float)) and isinstance(av, (int, float)):
            d = av - bv
            if abs(d) > 1e-12:
                json_delta[k] = round(d, 4) if isinstance(d, float) else d

    wall_s = (after["ts_ns"] - before["ts_ns"]) / 1e9

    return {
        "wall_s": round(wall_s, 4),
        "delta_prefill_tokens": d_prefill_tok,
        "delta_generated_tokens": d_gen_tok,
        "delta_reused_tokens": d_reused_tok,
        "delta_host_reused_tokens": d_host_reused_tok,
        "delta_prefill_launches": d_prefill_launches,
        "delta_prefill_only_launches": d_prefill_only,
        "delta_terminal_prefill_launches": d_term_prefill,
        "delta_mixed_launches": d_mixed,
        "real_avg_chunk_tokens": real_avg_chunk,
        "real_avg_chunk_tokens_incl_mixed": real_avg_chunk_incl_mixed,
        "real_main_chunk_tokens_excl_anchor": real_main_chunk_excl_anchor,
        "graph_launches": graph_launches,
        "scheduler_executions": scheduler_execs,
        "scheduler_ns": scheduler_ns,
        "speculative_rounds": spec_rounds,
        "speculative_rounds_by_batch": spec_rounds_by_batch,
        "speculative_total_rounds": total_spec_rounds,
        "speculative_batch4_share_pct": b4_share_pct,
        "speculative_emitted_tokens": spec_emitted,
        "speculative_offered_drafts": spec_offered,
        "speculative_accept_rate_pct": accept_rate_pct,
        "json_delta": json_delta,
    }


# ---------------------------------------------------------------------------
# Burst ITL, Raw SSE ITL, Per-Token ITL & Stall Analyzer
# ---------------------------------------------------------------------------
def percentile(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def summarize_intervals(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {
            "count": 0, "mean_ms": None, "p50_ms": None, "p90_ms": None,
            "p95_ms": None, "p99_ms": None, "max_ms": None,
            "stall_gt_100ms_cnt": 0, "stall_gt_200ms_cnt": 0,
            "stall_gt_500ms_cnt": 0, "stall_gt_1000ms_cnt": 0,
            "stall_gt_100ms_time_pct": 0.0, "stall_gt_200ms_time_pct": 0.0,
            "stall_gt_500ms_time_pct": 0.0, "stall_gt_1000ms_time_pct": 0.0,
        }
    total_ms = sum(vals)
    out = {
        "count": len(vals),
        "mean_ms": round(total_ms / len(vals), 3),
        "p50_ms": percentile(vals, 50),
        "p90_ms": percentile(vals, 90),
        "p95_ms": percentile(vals, 95),
        "p99_ms": percentile(vals, 99),
        "max_ms": round(max(vals), 3),
    }
    for thr in (100, 200, 500, 1000):
        stalls = [v for v in vals if v > thr]
        out[f"stall_gt_{thr}ms_cnt"] = len(stalls)
        out[f"stall_gt_{thr}ms_time_pct"] = round(100.0 * sum(stalls) / total_ms, 2) if total_ms > 0 else 0.0
    return out


def extract_decode_itl(
    streams: List[StreamResult],
    win_start_ns: Optional[int] = None,
    win_end_ns: Optional[int] = None,
    coalesce_ms: float = 2.0,
) -> Dict[str, Any]:
    """
    Compute Burst ITL (coalescing intra-step flushes < coalesce_ms), Raw SSE ITL,
    Per-Token ITL, and decode throughput across one or more Decode streams
    overlapping [win_start_ns, win_end_ns].
    """
    burst_step_ms: List[float] = []
    raw_sse_ms: List[float] = []
    per_tok_expanded_ms: List[float] = []
    burst_sizes_tok: List[int] = []
    total_win_est_tokens = 0
    total_win_events = 0
    per_stream_tps: List[float] = []
    coalesce_ns = int(coalesce_ms * 1e6)

    for st in streams:
        ev = st.events
        if len(ev) < 2:
            continue

        # Build bursts: consecutive SSE chunks arriving < coalesce_ms apart belong to same spec step
        bursts: List[Tuple[int, int, int, int]] = []  # (start_ns, end_ns, n_events, est_tokens)
        b_start = ev[0].t_ns
        b_end = ev[0].t_ns
        b_cnt = 1
        b_tok = ev[0].est_tokens
        for e in ev[1:]:
            if (e.t_ns - b_end) < coalesce_ns:
                b_end = e.t_ns
                b_cnt += 1
                b_tok += e.est_tokens
            else:
                bursts.append((b_start, b_end, b_cnt, b_tok))
                b_start = e.t_ns
                b_end = e.t_ns
                b_cnt = 1
                b_tok = e.est_tokens
        bursts.append((b_start, b_end, b_cnt, b_tok))

        # Raw SSE gaps overlapping window
        stream_toks_in_win = 0
        first_win_ns = None
        last_win_ns = None
        for i in range(1, len(ev)):
            t0, t1 = ev[i - 1].t_ns, ev[i].t_ns
            if win_start_ns is not None and t1 < win_start_ns:
                continue
            if win_end_ns is not None and t0 > win_end_ns:
                continue
            raw_sse_ms.append((t1 - t0) / 1e6)
            stream_toks_in_win += ev[i].est_tokens
            total_win_events += 1
            if first_win_ns is None:
                first_win_ns = t0
            last_win_ns = t1

        # Burst-to-burst step cadence overlapping window
        for j in range(1, len(bursts)):
            prev_b = bursts[j - 1]
            cur_b = bursts[j]
            t0, t1 = prev_b[0], cur_b[0]
            if win_start_ns is not None and t1 < win_start_ns:
                continue
            if win_end_ns is not None and t0 > win_end_ns:
                continue
            dt_ms = (t1 - t0) / 1e6
            burst_step_ms.append(dt_ms)
            burst_sizes_tok.append(cur_b[3])
            # Amortize burst step over tokens emitted in that burst
            tok_n = max(1, cur_b[3])
            per_tok_expanded_ms.extend([dt_ms / tok_n] * tok_n)

        total_win_est_tokens += stream_toks_in_win
        if first_win_ns is not None and last_win_ns is not None and last_win_ns > first_win_ns:
            dt_s = (last_win_ns - first_win_ns) / 1e9
            if dt_s > 0.1:
                per_stream_tps.append(stream_toks_in_win / dt_s)

    avg_tok_per_burst = round(sum(burst_sizes_tok) / len(burst_sizes_tok), 2) if burst_sizes_tok else None
    mean_stream_tps = round(sum(per_stream_tps) / len(per_stream_tps), 2) if per_stream_tps else None
    sum_stream_tps = round(sum(per_stream_tps), 2) if per_stream_tps else None

    return {
        "n_streams": len(streams),
        "window_est_tokens": total_win_est_tokens,
        "window_sse_events": total_win_events,
        "avg_tokens_per_burst": avg_tok_per_burst,
        "mean_stream_tps": mean_stream_tps,
        "sum_stream_tps": sum_stream_tps,
        "burst_itl": summarize_intervals(burst_step_ms),
        "raw_sse_itl": summarize_intervals(raw_sse_ms),
        "per_token_itl": summarize_intervals(per_tok_expanded_ms),
    }


# ---------------------------------------------------------------------------
# Background Continuous Decode Worker Pool (for Exp-1 .. Exp-4B)
# ---------------------------------------------------------------------------
class BackgroundDecodePool:
    """Maintains D active long-Decode streams, auto-restarting any stream that unexpectedly finishes."""

    def __init__(self, host: str, port: int, model: str, pb: PromptBuilder,
                 n_decode: int, max_tokens: int = 4096, prompt_tokens: int = 256,
                 ready_min_events: int = 4):
        self.host = host
        self.port = port
        self.model = model
        self.pb = pb
        self.n_decode = n_decode
        self.max_tokens = max_tokens
        self.prompt_tokens = prompt_tokens
        self.ready_min_events = ready_min_events
        self.stop_flag = False
        self.tasks: List[asyncio.Task] = []
        self.ready_events: List[asyncio.Event] = []
        self.all_streams: List[StreamResult] = []
        self.active_streams: List[Optional[StreamResult]] = [None] * n_decode

    async def _worker(self, idx: int) -> None:
        round_no = 0
        while not self.stop_flag:
            round_no += 1
            prompt, _ = self.pb.build_decode_prompt(idx, target_total_tokens=self.prompt_tokens)
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": 0.6,
                "top_p": 0.95,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            ev = self.ready_events[idx] if round_no == 1 else None
            # Track active stream object incrementally by wrapping post_chat_stream
            res = await post_chat_stream(
                self.host, self.port, payload,
                tag=f"bg_dec_w{idx}_r{round_no}",
                tokenizer=self.pb.tok,
                ready_min_events=self.ready_min_events,
                ready_event=ev,
            )
            self.all_streams.append(res)
            if self.stop_flag or res.cancelled:
                break

    async def start_and_wait_ready(self, timeout_s: float = 90.0) -> None:
        self.stop_flag = False
        self.ready_events = [asyncio.Event() for _ in range(self.n_decode)]
        self.tasks = [asyncio.create_task(self._worker(i)) for i in range(self.n_decode)]
        await asyncio.wait_for(
            asyncio.gather(*(e.wait() for e in self.ready_events)),
            timeout=timeout_s,
        )

    async def stop_and_collect(self, grace_s: float = 0.45) -> List[StreamResult]:
        # Let straddling decode bursts arrive after the last prefill completes!
        if grace_s > 0:
            await asyncio.sleep(grace_s)
        self.stop_flag = True
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await wait_server_idle(self.host, self.port)
        return self.all_streams


# ---------------------------------------------------------------------------
# Sub-Experiment Implementations
# ---------------------------------------------------------------------------
async def run_calibration_probe(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    await wait_server_idle(host, port)
    probe_text = "[NONCE-CALIB000-0000] Explain PCIe Gen5 DMA briefly."
    raw_tok = pb.count_raw_tokens(probe_text)
    r1 = await post_chat_stream(
        host, port,
        {
            "model": model,
            "messages": [{"role": "user", "content": probe_text}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        },
        tag="calib_nonstream",
        tokenizer=pb.tok,
    )
    if r1.error or r1.prompt_tokens is None:
        raise RuntimeError(f"Calibration probe failed: {r1.error}, prompt_tokens={r1.prompt_tokens}")
    pb.chat_overhead = r1.prompt_tokens - raw_tok

    # Tiny 12-token streaming probe to inspect wire chunk cadence & usage support
    r2 = await post_chat_stream(
        host, port,
        {
            "model": model,
            "messages": [{"role": "user", "content": "[NONCE-CALIB001-0001] Count from 1 to 12 separated by commas."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        tag="calib_stream",
        tokenizer=pb.tok,
    )
    await wait_server_idle(host, port)
    ev_gaps = [round((r2.events[i].t_ns - r2.events[i - 1].t_ns) / 1e6, 3) for i in range(1, len(r2.events))]
    print(
        f"[calib] raw_tok={raw_tok} server_prompt_tokens={r1.prompt_tokens} "
        f"=> chat_template_overhead={pb.chat_overhead}; stream_events={len(r2.events)} "
        f"stream_usage=({r2.prompt_tokens},{r2.completion_tokens}) first_gaps_ms={ev_gaps[:8]}",
        flush=True,
    )
    return {
        "raw_tokens": raw_tok,
        "server_prompt_tokens": r1.prompt_tokens,
        "chat_template_overhead": pb.chat_overhead,
        "stream_events": len(r2.events),
        "stream_prompt_tokens": r2.prompt_tokens,
        "stream_completion_tokens": r2.completion_tokens,
        "stream_sample_gaps_ms": ev_gaps[:12],
        "stream_text_sample": r2.text_sample,
    }


async def run_exp0_pure_decode(
    host: str, port: int, model: str, pb: PromptBuilder,
    steady_s: float = 15.0, max_tokens: int = 1200,
) -> Dict[str, Any]:
    """Exp-0: Pure c=4 Decode steady-state baseline (15s window after all 4 enter Decode)."""
    print(f"[Exp-0] Starting pure c=4 Decode steady-state ({steady_s}s window)...", flush=True)
    await wait_server_idle(host, port)
    pool = BackgroundDecodePool(
        host, port, model, pb, n_decode=4,
        max_tokens=max_tokens, prompt_tokens=256, ready_min_events=4,
    )
    await pool.start_and_wait_ready(timeout_s=120.0)
    # Snapshot metrics right at the start of the steady-state 4-way Decode window
    m_before = await fetch_metrics_snapshot(host, port)
    win_start_ns = time.perf_counter_ns()
    await asyncio.sleep(steady_s)
    win_end_ns = time.perf_counter_ns()
    m_after = await fetch_metrics_snapshot(host, port)
    streams = await pool.stop_and_collect(grace_s=0.1)

    m_delta = compute_metrics_delta(m_before, m_after)
    itl = extract_decode_itl(streams, win_start_ns=win_start_ns, win_end_ns=win_end_ns)
    agg_tps = round(m_delta["delta_generated_tokens"] / max(0.001, m_delta["wall_s"]), 2)
    per_stream_tps = round(agg_tps / 4.0, 2)

    out = {
        "name": "Exp-0_pure_c4_decode",
        "steady_s": steady_s,
        "aggregate_decode_tps": agg_tps,
        "per_stream_decode_tps": per_stream_tps,
        "decode_itl": itl,
        "metrics_delta": m_delta,
    }
    print(
        f"[Exp-0] agg={agg_tps} tok/s ({per_stream_tps}/stream) | "
        f"Burst ITL p50={itl['burst_itl']['p50_ms']} p95={itl['burst_itl']['p95_ms']} "
        f"p99={itl['burst_itl']['p99_ms']} max={itl['burst_itl']['max_ms']} ms | "
        f"b4_share={m_delta['speculative_batch4_share_pct']}% accept={m_delta['speculative_accept_rate_pct']}%",
        flush=True,
    )
    return out


async def run_interference_subexp(
    name: str,
    host: str,
    port: int,
    model: str,
    pb: PromptBuilder,
    n_decode: int,
    prefill_specs: List[Dict[str, Any]],
    concurrent_prefills: int = 1,
    decode_max_tokens: int = 4096,
    decode_ready_min_events: int = 4,
    grace_s: float = 1.5,
) -> Dict[str, Any]:
    """
    Generic D-decode + P-prefill interference experiment with exact window isolation
    and dual `/metrics` snapshot diffing across the injection window.
    """
    print(f"[{name}] Starting ({n_decode}D + {concurrent_prefills}P, {len(prefill_specs)} probes)...", flush=True)
    await wait_server_idle(host, port)

    pool = BackgroundDecodePool(
        host, port, model, pb, n_decode=n_decode,
        max_tokens=decode_max_tokens, prompt_tokens=256,
        ready_min_events=decode_ready_min_events,
    )
    await pool.start_and_wait_ready(timeout_s=120.0)
    # Give Decode 0.3s of steady rhythm before taking pre-injection metrics snapshot
    await asyncio.sleep(0.3)

    m_before = await fetch_metrics_snapshot(host, port)
    win_start_ns = time.perf_counter_ns()

    prefill_results: List[StreamResult] = []
    # Execute probes in batches of `concurrent_prefills`
    for i in range(0, len(prefill_specs), concurrent_prefills):
        batch = prefill_specs[i:i + concurrent_prefills]
        coros = []
        for j, spec in enumerate(batch):
            payload = {
                "model": model,
                "messages": spec["messages"],
                "max_tokens": spec.get("max_tokens", 1),
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            coros.append(post_chat_stream(
                host, port, payload,
                tag=f"{name}_p{i + j}",
                tokenizer=pb.tok,
            ))
        batch_res = await asyncio.gather(*coros)
        prefill_results.extend(batch_res)
        if i + concurrent_prefills < len(prefill_specs):
            # Brief 150ms breathing gap so decode resumes between sequential probes
            await asyncio.sleep(0.15)

    win_end_ns = time.perf_counter_ns()
    m_after = await fetch_metrics_snapshot(host, port)
    decode_streams = await pool.stop_and_collect(grace_s=grace_s)

    m_delta = compute_metrics_delta(m_before, m_after)
    # Include decode bursts overlapping [win_start_ns, win_end_ns] (plus straddling closure)
    itl = extract_decode_itl(decode_streams, win_start_ns=win_start_ns, win_end_ns=win_end_ns)

    ttfts = [r.ttft_ms for r in prefill_results if r.ttft_ms is not None and not r.error]
    prompt_toks = [r.prompt_tokens for r in prefill_results if r.prompt_tokens is not None]
    errors = [r.error for r in prefill_results if r.error]

    prefill_summary = {
        "n_requests": len(prefill_results),
        "n_errors": len(errors),
        "errors": errors[:5],
        "prompt_tokens_list": prompt_toks,
        "ttft_ms_list": [round(x, 2) for x in ttfts],
        "ttft_mean_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else None,
    }
    if ttfts and m_delta["delta_prefill_tokens"] > 0:
        eff_tok_per_req = m_delta["delta_prefill_tokens"] / max(1, len(ttfts))
        prefill_summary["effective_new_tokens_per_req"] = round(eff_tok_per_req, 1)
        prefill_summary["effective_prefill_tps"] = round(eff_tok_per_req / (prefill_summary["ttft_mean_ms"] / 1000.0), 1)
    n_req = max(1, len(prefill_results))
    d_pf_l = m_delta["delta_prefill_launches"]
    if d_pf_l > n_req:
        prefill_summary["main_launches_per_req_excl_anchor"] = round((d_pf_l - n_req) / n_req, 2)
        prefill_summary["real_main_chunk_tokens_excl_anchor"] = round(max(0, m_delta["delta_prefill_tokens"] - 4 * n_req) / max(1, d_pf_l - n_req), 2)
    else:
        prefill_summary["main_launches_per_req_excl_anchor"] = round(d_pf_l / n_req, 2)
        prefill_summary["real_main_chunk_tokens_excl_anchor"] = m_delta["real_main_chunk_tokens_excl_anchor"]

    out = {
        "name": name,
        "n_decode": n_decode,
        "concurrent_prefills": concurrent_prefills,
        "prefill": prefill_summary,
        "decode_itl": itl,
        "metrics_delta": m_delta,
    }
    print(
        f"[{name}] ptok={prompt_toks} TTFT={prefill_summary['ttft_ms_list']} ms (mean={prefill_summary['ttft_mean_ms']}) | "
        f"Δpf_tok={m_delta['delta_prefill_tokens']} Δreused={m_delta['delta_reused_tokens']} "
        f"Δpf_launch={m_delta['delta_prefill_launches']} (mixed={m_delta['delta_mixed_launches']}) "
        f"avg_chunk={m_delta['real_avg_chunk_tokens']} | "
        f"Dec Burst ITL p50={itl['burst_itl']['p50_ms']} p95={itl['burst_itl']['p95_ms']} "
        f"p99={itl['burst_itl']['p99_ms']} max={itl['burst_itl']['max_ms']} ms",
        flush=True,
    )
    return out


async def run_c1_prefill_ladder(
    host: str, port: int, model: str, pb: PromptBuilder,
    buckets: List[int], reps_map: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Idle c=1 single-request prefill baseline (also warms CostModel across all buckets)."""
    print(f"[c1_ladder] Measuring idle c=1 buckets: {buckets}...", flush=True)
    results: Dict[str, Any] = {}
    for T in buckets:
        reps = (reps_map or {}).get(T, 1)
        await wait_server_idle(host, port)
        m_before = await fetch_metrics_snapshot(host, port)
        runs = []
        for r_i in range(reps):
            prompt, est_tok = pb.build_cold_prompt(T)
            res = await post_chat_stream(
                host, port,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                tag=f"c1_T{T}_r{r_i}",
                tokenizer=pb.tok,
            )
            runs.append(res)
        await wait_server_idle(host, port)
        m_after = await fetch_metrics_snapshot(host, port)
        m_delta = compute_metrics_delta(m_before, m_after)

        ttfts = [r.ttft_ms for r in runs if r.ttft_ms is not None and not r.error]
        ptoks = [r.prompt_tokens for r in runs if r.prompt_tokens is not None]
        mean_ttft = round(sum(ttfts) / len(ttfts), 2) if ttfts else None
        mean_ptok = sum(ptoks) / len(ptoks) if ptoks else T
        tps = round(mean_ptok / (mean_ttft / 1000.0), 1) if mean_ttft and mean_ttft > 0 else None

        results[str(T)] = {
            "target_tokens": T,
            "prompt_tokens_list": ptoks,
            "ttft_ms_list": [round(x, 2) for x in ttfts],
            "ttft_mean_ms": mean_ttft,
            "prefill_tps": tps,
            "errors": [r.error for r in runs if r.error],
            "metrics_delta": m_delta,
        }
        print(
            f"[c1_ladder] T={T:5d} ptok={ptoks} TTFT={results[str(T)]['ttft_ms_list']} ms "
            f"({tps} tok/s) Δpf_launch={m_delta['delta_prefill_launches']} "
            f"avg_chunk={m_delta['real_avg_chunk_tokens']} Δreused={m_delta['delta_reused_tokens']}",
            flush=True,
        )
    return results


async def run_exp5_mixed_agent(
    host: str, port: int, model: str, pb: PromptBuilder,
    duration_s: float = 45.0,
    is_glm54: bool = False,
) -> Dict[str, Any]:
    """
    Exp-5: 45s c=4 realistic rolling mixed Agent stress test:
      - Worker 0 & 1: continuous long code/architecture Decode (prompt=512, max_tokens=2048)
      - Worker 2 & 3: multi-turn Agent session loop:
          DS4.1: Turn 1 (4096 cold -> 64) -> Turn 2 (+128 -> 48) -> Turn 3 (+1024 -> 64)
                 -> Turn 4 (+512 -> 48) -> Turn 5 (8192 cold -> 64) -> repeat
          GLM5.4: Turn 1 (4096 cold -> 32) -> Turn 2 (+128 -> 32) -> Turn 3 (+1024 -> 32)
                  -> Turn 4 (+512 -> 32) -> repeat
    """
    print(f"[Exp-5] Starting {duration_s}s c=4 rolling mixed Agent test (is_glm54={is_glm54})...", flush=True)
    await wait_server_idle(host, port)

    stop_launch = False
    decode_streams: List[StreamResult] = []
    decode_ready = [asyncio.Event(), asyncio.Event()]
    agent_records: List[Dict[str, Any]] = []

    async def decode_worker(wid: int) -> None:
        rno = 0
        while not stop_launch:
            rno += 1
            prompt, _ = pb.build_decode_prompt(wid, target_total_tokens=512)
            res = await post_chat_stream(
                host, port,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 2048,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                tag=f"exp5_dec_w{wid}_r{rno}",
                tokenizer=pb.tok,
                ready_min_events=3,
                ready_event=decode_ready[wid] if rno == 1 else None,
            )
            decode_streams.append(res)
            if stop_launch or res.cancelled:
                break

    if is_glm54:
        turn_plan = [
            ("cold_4096", True, 4096, 32),
            ("inc_128", False, 128, 32),
            ("inc_1024", False, 1024, 32),
            ("inc_512", False, 512, 32),
        ]
    else:
        turn_plan = [
            ("cold_4096", True, 4096, 64),
            ("inc_128", False, 128, 48),
            ("inc_1024", False, 1024, 64),
            ("inc_512", False, 512, 48),
            ("cold_8192", True, 8192, 64),
        ]

    async def agent_worker(wid: int, initial_delay_s: float) -> None:
        if initial_delay_s > 0:
            await asyncio.sleep(initial_delay_s)
        messages: List[Dict[str, str]] = []
        step = 0
        while not stop_launch:
            kind, is_cold, tok_sz, max_tok = turn_plan[step % len(turn_plan)]
            step += 1
            if is_cold:
                p_text, _ = pb.build_cold_prompt(
                    tok_sz,
                    instruction_tail=" Produce a concise technical engineering analysis with bullet points.",
                )
                messages = [{"role": "user", "content": p_text}]
            else:
                delta_text = pb.build_turn_delta(tok_sz, tag=f"AGW{wid}_{kind}")
                messages.append({"role": "user", "content": delta_text})

            res = await post_chat_stream(
                host, port,
                {
                    "model": model,
                    "messages": list(messages),
                    "max_tokens": max_tok,
                    "temperature": 0.4,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                tag=f"exp5_ag_w{wid}_{kind}_s{step}",
                tokenizer=pb.tok,
                keep_full_text=True,
            )
            if not res.cancelled and not res.error:
                reply = res.full_text or "Acknowledged."
                messages.append({"role": "assistant", "content": reply})
                agent_records.append({
                    "worker": wid,
                    "kind": kind,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "ttft_ms": round(res.ttft_ms, 2) if res.ttft_ms is not None else None,
                    "total_ms": round(res.total_ms, 2) if res.total_ms is not None else None,
                    "t_end_ns": res.t_end_ns,
                })
            elif res.error:
                agent_records.append({"worker": wid, "kind": kind, "error": res.error})
            if stop_launch or res.cancelled:
                break

    # Start the 2 Decode workers first and wait until both are actively decoding
    dec_tasks = [asyncio.create_task(decode_worker(0)), asyncio.create_task(decode_worker(1))]
    await asyncio.wait_for(asyncio.gather(decode_ready[0].wait(), decode_ready[1].wait()), timeout=120.0)

    # Snapshot exact 45-second live mixed window
    m_before = await fetch_metrics_snapshot(host, port)
    win_start_ns = time.perf_counter_ns()
    ag_tasks = [
        asyncio.create_task(agent_worker(2, 0.0)),
        asyncio.create_task(agent_worker(3, 1.5)),
    ]

    await asyncio.sleep(duration_s)
    win_end_ns = time.perf_counter_ns()
    m_after = await fetch_metrics_snapshot(host, port)

    # Stop all workers cleanly
    stop_launch = True
    for t in dec_tasks + ag_tasks:
        t.cancel()
    await asyncio.gather(*(dec_tasks + ag_tasks), return_exceptions=True)
    await wait_server_idle(host, port)

    m_delta = compute_metrics_delta(m_before, m_after)
    dec_itl = extract_decode_itl(decode_streams, win_start_ns=win_start_ns, win_end_ns=win_end_ns)

    # Aggregate Agent TTFT by turn kind
    agent_by_kind: Dict[str, Any] = {}
    for kind in sorted({r["kind"] for r in agent_records}):
        vals = [r["ttft_ms"] for r in agent_records if r["kind"] == kind and r.get("ttft_ms") is not None]
        errs = [r["error"] for r in agent_records if r["kind"] == kind and r.get("error")]
        agent_by_kind[kind] = {
            "count": len(vals),
            "errors": len(errs),
            "ttft_p50_ms": percentile(vals, 50),
            "ttft_p95_ms": percentile(vals, 95),
            "ttft_max_ms": round(max(vals), 2) if vals else None,
            "ttft_mean_ms": round(sum(vals) / len(vals), 2) if vals else None,
            "ttft_list_ms": vals,
        }

    wall_s = max(0.001, m_delta["wall_s"])
    agg_prefill_tps = round(m_delta["delta_prefill_tokens"] / wall_s, 2)
    agg_decode_tps = round(m_delta["delta_generated_tokens"] / wall_s, 2)
    agg_total_tps = round((m_delta["delta_prefill_tokens"] + m_delta["delta_generated_tokens"]) / wall_s, 2)

    out = {
        "name": "Exp-5_mixed_agent_45s",
        "duration_s": duration_s,
        "aggregate_prefill_tps": agg_prefill_tps,
        "aggregate_decode_tps": agg_decode_tps,
        "aggregate_total_tps": agg_total_tps,
        "decode_workers_itl": dec_itl,
        "agent_turns_completed": len([r for r in agent_records if not r.get("error")]),
        "agent_by_kind": agent_by_kind,
        "metrics_delta": m_delta,
    }
    print(
        f"[Exp-5] wall={wall_s:.1f}s | agg_pf={agg_prefill_tps} tok/s agg_dec={agg_decode_tps} tok/s | "
        f"W0/1 dec_mean={dec_itl['mean_stream_tps']} tok/s | "
        f"Burst ITL p50={dec_itl['burst_itl']['p50_ms']} p90={dec_itl['burst_itl']['p90_ms']} "
        f"p95={dec_itl['burst_itl']['p95_ms']} p99={dec_itl['burst_itl']['p99_ms']} "
        f"max={dec_itl['burst_itl']['max_ms']} ms | "
        f"stalls>200/500/1000ms={dec_itl['burst_itl']['stall_gt_200ms_cnt']}/"
        f"{dec_itl['burst_itl']['stall_gt_500ms_cnt']}/{dec_itl['burst_itl']['stall_gt_1000ms_cnt']} "
        f"({dec_itl['burst_itl']['stall_gt_200ms_time_pct']}%/"
        f"{dec_itl['burst_itl']['stall_gt_500ms_time_pct']}%/"
        f"{dec_itl['burst_itl']['stall_gt_1000ms_time_pct']}%) | "
        f"agent_turns={out['agent_turns_completed']} avg_chunk={m_delta['real_avg_chunk_tokens']}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Suite Runners
# ---------------------------------------------------------------------------
def make_cold_specs(pb: PromptBuilder, T: int, count: int, max_tokens: int = 1) -> List[Dict[str, Any]]:
    specs = []
    for _ in range(count):
        p, _ = pb.build_cold_prompt(T)
        specs.append({"messages": [{"role": "user", "content": p}], "max_tokens": max_tokens})
    return specs


async def warmup_fixed_prefix_2048(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    await wait_server_idle(host, port)
    prefix = pb.get_fixed_prefix(2048)
    m_before = await fetch_metrics_snapshot(host, port)
    res = await post_chat_stream(
        host, port,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": prefix},
                {"role": "assistant", "content": "Acknowledged."},
                {"role": "user", "content": "Confirm ready."},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        tag="warmup_prefix_2048",
        tokenizer=pb.tok,
    )
    await wait_server_idle(host, port)
    m_after = await fetch_metrics_snapshot(host, port)
    md = compute_metrics_delta(m_before, m_after)
    print(f"[warmup_2048] ptok={res.prompt_tokens} ttft={res.ttft_ms:.1f}ms Δpf_tok={md['delta_prefill_tokens']} Δreused={md['delta_reused_tokens']}", flush=True)
    return {"prompt_tokens": res.prompt_tokens, "ttft_ms": round(res.ttft_ms or 0.0, 2), "metrics_delta": md}


def make_inc_specs(pb: PromptBuilder, prefix_tokens: int, delta_tokens: int,
                   count: int, max_tokens: int = 16) -> List[Dict[str, Any]]:
    prefix = pb.get_fixed_prefix(prefix_tokens)
    specs = []
    for _ in range(count):
        # Multi-turn message boundary hits Helios checkpoint_hints (~2048 reused)
        delta_txt = pb.build_turn_delta(max(24, delta_tokens - 16), tag=f"INC{delta_tokens}")
        specs.append({
            "messages": [
                {"role": "user", "content": prefix},
                {"role": "assistant", "content": "Acknowledged."},
                {"role": "user", "content": delta_txt},
            ],
            "max_tokens": max_tokens,
        })
    return specs


async def run_suite_ds41_inc_only(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    out: Dict[str, Any] = {"suite": "ds41_inc_only", "model": model, "experiments": {}}
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)
    exps["warmup_2048"] = await warmup_fixed_prefix_2048(host, port, model, pb)
    exps["Exp-1c_inc_2048p128_cached"] = await run_interference_subexp(
        "Exp-1c_inc_2048p128_cached", host, port, model, pb, n_decode=3,
        prefill_specs=make_inc_specs(pb, 2048, 128, 4, max_tokens=16),
    )
    exps["Exp-2b_inc_2048p256_cached"] = await run_interference_subexp(
        "Exp-2b_inc_2048p256_cached", host, port, model, pb, n_decode=3,
        prefill_specs=make_inc_specs(pb, 2048, 256, 4, max_tokens=16),
    )
    return out


async def run_suite_ds41_default(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    out: Dict[str, Any] = {"suite": "ds41_default", "model": model, "experiments": {}}
    exps = out["experiments"]

    out["calibration"] = await run_calibration_probe(host, port, model, pb)

    # 1. Exp-0: Pure c=4 Decode
    exps["Exp-0"] = await run_exp0_pure_decode(host, port, model, pb, steady_s=15.0, max_tokens=1200)

    # 2. Exp-1: T=64 cold, T=128 cold, then 2048_cached + 128_new (keeps 4096/8192/16384 unmeasured!)
    exps["Exp-1a_cold_64"] = await run_interference_subexp(
        "Exp-1a_cold_64", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 64, 4, max_tokens=1),
    )
    exps["Exp-1b_cold_128"] = await run_interference_subexp(
        "Exp-1b_cold_128", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 128, 4, max_tokens=1),
    )
    exps["Exp-1c_warmup_2048"] = await warmup_fixed_prefix_2048(host, port, model, pb)
    exps["Exp-1c_inc_2048p128"] = await run_interference_subexp(
        "Exp-1c_inc_2048p128", host, port, model, pb, n_decode=3,
        prefill_specs=make_inc_specs(pb, 2048, 128, 4, max_tokens=16),
    )

    # 3. Exp-2: T=256 cold & 2048_cached + 256_new
    exps["Exp-2a_cold_256"] = await run_interference_subexp(
        "Exp-2a_cold_256", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 256, 4, max_tokens=1),
    )
    exps["Exp-2b_inc_2048p256"] = await run_interference_subexp(
        "Exp-2b_inc_2048p256", host, port, model, pb, n_decode=3,
        prefill_specs=make_inc_specs(pb, 2048, 256, 4, max_tokens=16),
    )

    # 4. Exp-3: Slow zone 512 / 1024 / 2048 (3D+1P and 2D+2P)
    exps["Exp-3a_3d1p_512"] = await run_interference_subexp(
        "Exp-3a_3d1p_512", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 512, 3, max_tokens=1),
    )
    exps["Exp-3b_3d1p_1024"] = await run_interference_subexp(
        "Exp-3b_3d1p_1024", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 1024, 3, max_tokens=1),
    )
    exps["Exp-3c_3d1p_2048"] = await run_interference_subexp(
        "Exp-3c_3d1p_2048", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 2048, 3, max_tokens=1),
    )
    exps["Exp-3d_2d2p_1024"] = await run_interference_subexp(
        "Exp-3d_2d2p_1024", host, port, model, pb, n_decode=2,
        prefill_specs=make_cold_specs(pb, 1024, 4, max_tokens=1),
        concurrent_prefills=2,
    )
    exps["Exp-3e_2d2p_2048"] = await run_interference_subexp(
        "Exp-3e_2d2p_2048", host, port, model, pb, n_decode=2,
        prefill_specs=make_cold_specs(pb, 2048, 4, max_tokens=1),
        concurrent_prefills=2,
    )

    # 5. Exp-4A: IMMEDIATELY after Exp-3 (512..2048 fresh <30s TTL, 4096/8192/16384 unmeasured!)
    exps["Exp-4A_4096"] = await run_interference_subexp(
        "Exp-4A_4096", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 4096, 2, max_tokens=1),
    )
    exps["Exp-4A_8192"] = await run_interference_subexp(
        "Exp-4A_8192", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 8192, 2, max_tokens=1),
    )
    exps["Exp-4A_16384"] = await run_interference_subexp(
        "Exp-4A_16384", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 16384, 1, max_tokens=1),
    )

    # 6. Idle c=1 full ladder (ends with 4096, 8192, 16384 so all buckets are <10s fresh for Exp-4B!)
    c1_buckets = [64, 128, 256, 512, 1024, 2048, 4224, 5120, 4096, 8192, 16384]
    reps_map = {64: 2, 128: 2, 256: 2, 512: 2, 1024: 2, 2048: 2, 4224: 1, 5120: 1, 4096: 2, 8192: 1, 16384: 1}
    out["c1_baseline"] = await run_c1_prefill_ladder(host, port, model, pb, c1_buckets, reps_map=reps_map)

    # 7. Exp-4B: IMMEDIATELY after c=1 full-ladder warmup (<15s TTL!)
    exps["Exp-4B_4096"] = await run_interference_subexp(
        "Exp-4B_4096", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 4096, 2, max_tokens=1),
    )
    exps["Exp-4B_16384"] = await run_interference_subexp(
        "Exp-4B_16384", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 16384, 1, max_tokens=1),
    )
    exps["Exp-4B_4224"] = await run_interference_subexp(
        "Exp-4B_4224", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 4224, 2, max_tokens=1),
    )
    exps["Exp-4B_5120"] = await run_interference_subexp(
        "Exp-4B_5120", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 5120, 2, max_tokens=1),
    )

    # 8. Exp-5: 45s mixed rolling Agent stress test
    exps["Exp-5"] = await run_exp5_mixed_agent(host, port, model, pb, duration_s=45.0, is_glm54=False)
    return out


async def run_suite_ds41_c1(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """C1: --scheduler-policy throughput (slow-zone seed -> Exp-4A 4096 & 16384 + Exp-5 45s)."""
    out: Dict[str, Any] = {"suite": "ds41_c1_throughput", "model": model, "experiments": {}}
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)
    # Seed 512/1024/2048 so Exp-4A sees the exact same slow-zone-poisoned state as default
    exps["seed_slow_zone"] = await run_c1_prefill_ladder(host, port, model, pb, [512, 1024, 2048])
    exps["Exp-4A_4096"] = await run_interference_subexp(
        "C1_Exp-4A_4096", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 4096, 2, max_tokens=1),
    )
    exps["Exp-4A_16384"] = await run_interference_subexp(
        "C1_Exp-4A_16384", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 16384, 1, max_tokens=1),
    )
    exps["Exp-5"] = await run_exp5_mixed_agent(host, port, model, pb, duration_s=45.0, is_glm54=False)
    return out


async def run_suite_ds41_warm_ttl(suite_name: str, host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """C2 (balanced + TTL=3600s) & C3 (interactive + TTL=3600s): ladder warmup -> Exp-4B -> Exp-5 45s."""
    out: Dict[str, Any] = {"suite": suite_name, "model": model, "experiments": {}}
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)
    out["warmup_ladder"] = await run_c1_prefill_ladder(
        host, port, model, pb, [256, 512, 1024, 2048, 4096, 8192, 16384],
    )
    exps["Exp-4B_4096"] = await run_interference_subexp(
        f"{suite_name}_Exp-4B_4096", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 4096, 2, max_tokens=1),
    )
    exps["Exp-4B_16384"] = await run_interference_subexp(
        f"{suite_name}_Exp-4B_16384", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 16384, 1, max_tokens=1),
    )
    exps["Exp-4B_5120"] = await run_interference_subexp(
        f"{suite_name}_Exp-4B_5120", host, port, model, pb, n_decode=3,
        prefill_specs=make_cold_specs(pb, 5120, 2, max_tokens=1),
    )
    exps["Exp-5"] = await run_exp5_mixed_agent(host, port, model, pb, duration_s=45.0, is_glm54=False)
    return out


async def run_suite_glm54_core(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """
    GLM-5.4 Core (`v0100-glm54-nvfp4-vl-512k-kv368-dflash2-r4`) captured max_concurrency=1 suite:
    1. Calibration probe
    2. Exp-0a: Pure c=1 Decode steady-state (15s) -> exact Burst ITL, tok/s, DFlash2 accept rate
    3. Exp-0b: c=4 concurrent arrival queueing test (4x prompt=256, max_tokens=128) -> proves
       active=1 / pending=3 head-of-line serialization & exact queueing TTFTs
    4. c1_baseline: Full prefill ladder [64, 128, 256, 512, 1024, 2048, 4096, 8192]
       (2 reps for 128/512/1024, 1 rep for others) -> exact TTFT, tok/s, Δpf_launch, avg_chunk
    5. Exp-5: 45s c=4 mixed rolling Agent arrival test (2 Decode max_tokens=200 + 2 Agent
       4096 -> +128 -> +1024 -> +512 max_tokens=32) showing real-world HoL queueing impact
    """
    out: Dict[str, Any] = {
        "suite": "glm54_core",
        "model": model,
        "core_captured_max_concurrency": 1,
        "note": (
            "Production Core v0100-glm54-nvfp4-vl-512k-kv368-dflash2-r4 is exported with "
            "captured max_concurrency=1 (state_rows=2, 40 graphs, batch=1 only; --max-concurrency 4 "
            "rejected with: runtime concurrency must be 1 through the captured maximum 1). "
            "Therefore c=4 requests serialize (active=1, pending=3) with full HoL queueing."
        ),
        "experiments": {},
    }
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)

    # 1. Exp-0a: Pure c=1 Decode steady-state (15s)
    print("[GLM54_Exp-0a_c1_decode] Starting pure c=1 Decode steady-state (15s)...", flush=True)
    await wait_server_idle(host, port)
    pool1 = BackgroundDecodePool(
        host, port, model, pb, n_decode=1,
        max_tokens=800, prompt_tokens=256, ready_min_events=3,
    )
    await pool1.start_and_wait_ready(timeout_s=90.0)
    m_before = await fetch_metrics_snapshot(host, port)
    w0 = time.perf_counter_ns()
    await asyncio.sleep(15.0)
    w1 = time.perf_counter_ns()
    m_after = await fetch_metrics_snapshot(host, port)
    st1 = await pool1.stop_and_collect(grace_s=0.15)
    md1 = compute_metrics_delta(m_before, m_after)
    itl1 = extract_decode_itl(st1, win_start_ns=w0, win_end_ns=w1)
    tps1 = round(md1["delta_generated_tokens"] / max(0.001, md1["wall_s"]), 2)
    exps["Exp-0a_c1_decode"] = {
        "aggregate_decode_tps": tps1,
        "decode_itl": itl1,
        "metrics_delta": md1,
    }
    print(
        f"[GLM54_Exp-0a_c1_decode] tps={tps1} tok/s | Burst ITL p50={itl1['burst_itl']['p50_ms']} "
        f"p95={itl1['burst_itl']['p95_ms']} p99={itl1['burst_itl']['p99_ms']} "
        f"max={itl1['burst_itl']['max_ms']} ms | accept={md1['speculative_accept_rate_pct']}%",
        flush=True,
    )

    # 2. Exp-0b: c=4 concurrent arrival serialization test (4x prompt=256, max_tokens=128)
    print("[GLM54_Exp-0b_c4_queue] Launching 4 concurrent streams (prompt=256, max_tokens=128)...", flush=True)
    await wait_server_idle(host, port)
    m_before = await fetch_metrics_snapshot(host, port)
    queue_obs: Dict[str, Any] = {"max_active_seen": 0, "max_pending_seen": 0}
    stop_obs = False

    async def observe_queue() -> None:
        while not stop_obs:
            try:
                snap = await fetch_metrics_snapshot(host, port)
                js = snap.get("json") or {}
                queue_obs["max_active_seen"] = max(queue_obs["max_active_seen"], int(js.get("active", 0)))
                queue_obs["max_pending_seen"] = max(queue_obs["max_pending_seen"], int(js.get("pending", 0)))
            except Exception:
                pass
            await asyncio.sleep(0.4)

    obs_task = asyncio.create_task(observe_queue())
    coros = []
    for wid in range(4):
        p_txt, _ = pb.build_decode_prompt(wid, target_total_tokens=256)
        coros.append(post_chat_stream(
            host, port,
            {
                "model": model,
                "messages": [{"role": "user", "content": p_txt}],
                "max_tokens": 128,
                "temperature": 0.6,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            tag=f"glm54_c4q_w{wid}",
            tokenizer=pb.tok,
        ))
    q_res = await asyncio.gather(*coros)
    stop_obs = True
    obs_task.cancel()
    await asyncio.gather(obs_task, return_exceptions=True)
    await wait_server_idle(host, port)
    m_after = await fetch_metrics_snapshot(host, port)
    md_q = compute_metrics_delta(m_before, m_after)
    itl_q = extract_decode_itl(q_res)
    ttfts_q = [round(r.ttft_ms, 2) if r.ttft_ms is not None else None for r in q_res]
    totals_q = [round(r.total_ms, 2) if r.total_ms is not None else None for r in q_res]
    agg_q_tps = round(md_q["delta_generated_tokens"] / max(0.001, md_q["wall_s"]), 2)
    exps["Exp-0b_c4_queue"] = {
        "queue_observation": queue_obs,
        "ttft_ms_per_stream": ttfts_q,
        "total_ms_per_stream": totals_q,
        "aggregate_decode_tps": agg_q_tps,
        "decode_itl": itl_q,
        "metrics_delta": md_q,
    }
    print(
        f"[GLM54_Exp-0b_c4_queue] max_active={queue_obs['max_active_seen']} max_pending={queue_obs['max_pending_seen']} | "
        f"TTFTs={ttfts_q} ms | totals={totals_q} ms | agg_dec={agg_q_tps} tok/s",
        flush=True,
    )

    # 3. Full c=1 Prefill ladder: 64, 128, 256, 512, 1024, 2048, 4096, 8192
    out["c1_baseline"] = await run_c1_prefill_ladder(
        host, port, model, pb,
        buckets=[64, 128, 256, 512, 1024, 2048, 4096, 8192],
        reps_map={64: 1, 128: 2, 256: 2, 512: 2, 1024: 2, 2048: 1, 4096: 2, 8192: 1},
    )

    # 4. Exp-5: 45s c=4 arrival mixed rolling workload (2 Decode max_tokens=160 + 2 Agent rolling)
    print("[GLM54_Exp-5] Starting 45s c=4 mixed arrival workload on max_active=1 Core...", flush=True)
    await wait_server_idle(host, port)
    stop_l = False
    dec_streams: List[StreamResult] = []
    ag_recs: List[Dict[str, Any]] = []
    turn_plan = [
        ("cold_4096", True, 4096, 32),
        ("inc_128", False, 128, 32),
        ("inc_1024", False, 1024, 32),
        ("inc_512", False, 512, 32),
    ]

    async def g_dec(wid: int) -> None:
        rno = 0
        while not stop_l:
            rno += 1
            p_txt, _ = pb.build_decode_prompt(wid, target_total_tokens=256)
            res = await post_chat_stream(
                host, port,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": p_txt}],
                    "max_tokens": 160,
                    "temperature": 0.6,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                tag=f"g_exp5_dec_w{wid}_r{rno}",
                tokenizer=pb.tok,
            )
            dec_streams.append(res)
            if stop_l or res.cancelled:
                break

    async def g_ag(wid: int, delay: float) -> None:
        if delay > 0:
            await asyncio.sleep(delay)
        msgs: List[Dict[str, str]] = []
        step = 0
        while not stop_l:
            kind, is_cold, tok_sz, max_tok = turn_plan[step % len(turn_plan)]
            step += 1
            if is_cold:
                p_txt, _ = pb.build_cold_prompt(tok_sz, instruction_tail=" Summarize concisely.")
                msgs = [{"role": "user", "content": p_txt}]
            else:
                msgs.append({"role": "user", "content": pb.build_turn_delta(tok_sz, tag=f"GAG{wid}_{kind}")})
            res = await post_chat_stream(
                host, port,
                {
                    "model": model,
                    "messages": list(msgs),
                    "max_tokens": max_tok,
                    "temperature": 0.4,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                tag=f"g_exp5_ag_w{wid}_{kind}_s{step}",
                tokenizer=pb.tok,
                keep_full_text=True,
            )
            if not res.cancelled and not res.error:
                msgs.append({"role": "assistant", "content": res.full_text or "OK."})
                ag_recs.append({
                    "worker": wid, "kind": kind,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "ttft_ms": round(res.ttft_ms, 2) if res.ttft_ms is not None else None,
                    "total_ms": round(res.total_ms, 2) if res.total_ms is not None else None,
                })
            if stop_l or res.cancelled:
                break

    m_before = await fetch_metrics_snapshot(host, port)
    w0 = time.perf_counter_ns()
    tasks = [
        asyncio.create_task(g_dec(0)),
        asyncio.create_task(g_dec(1)),
        asyncio.create_task(g_ag(2, 0.5)),
        asyncio.create_task(g_ag(3, 1.5)),
    ]
    await asyncio.sleep(45.0)
    w1 = time.perf_counter_ns()
    m_after = await fetch_metrics_snapshot(host, port)
    stop_l = True
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await wait_server_idle(host, port)

    md5 = compute_metrics_delta(m_before, m_after)
    itl5 = extract_decode_itl(dec_streams, win_start_ns=w0, win_end_ns=w1)
    wall_s = max(0.001, md5["wall_s"])
    ag_by_kind: Dict[str, Any] = {}
    for kind in sorted({r["kind"] for r in ag_recs}):
        vals = [r["ttft_ms"] for r in ag_recs if r["kind"] == kind and r.get("ttft_ms") is not None]
        ag_by_kind[kind] = {
            "count": len(vals),
            "ttft_p50_ms": percentile(vals, 50),
            "ttft_max_ms": round(max(vals), 2) if vals else None,
            "ttft_list_ms": vals,
        }
    exps["Exp-5"] = {
        "duration_s": 45.0,
        "aggregate_prefill_tps": round(md5["delta_prefill_tokens"] / wall_s, 2),
        "aggregate_decode_tps": round(md5["delta_generated_tokens"] / wall_s, 2),
        "decode_workers_completed": len([s for s in dec_streams if not s.cancelled and not s.error]),
        "decode_workers_ttft_ms": [round(s.ttft_ms, 2) for s in dec_streams if s.ttft_ms is not None],
        "decode_workers_itl": itl5,
        "agent_turns_completed": len(ag_recs),
        "agent_by_kind": ag_by_kind,
        "metrics_delta": md5,
    }
    print(
        f"[GLM54_Exp-5] wall={wall_s:.1f}s | agg_pf={exps['Exp-5']['aggregate_prefill_tps']} tok/s "
        f"agg_dec={exps['Exp-5']['aggregate_decode_tps']} tok/s | "
        f"dec_ttfts={exps['Exp-5']['decode_workers_ttft_ms']} | "
        f"agent_turns={len(ag_recs)} ag_by_kind={ag_by_kind}",
        flush=True,
    )
    return out



async def run_suite_glm54_c4(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """True c=4 PD interference suite for v0110-glm54 (max_active=4, stage_min_tokens=8192)."""
    out: Dict[str, Any] = {
        "suite": "glm54_c4",
        "model": model,
        "core_captured_max_concurrency": 4,
        "experiments": {},
    }
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)
    exps["Exp-0_c4_decode"] = await run_exp0_pure_decode(
        host, port, model, pb, steady_s=15.0, max_tokens=600,
    )
    for key, t_cap, reps in [
        ("Exp-1b_3d1p_128", 128, 2),
        ("Exp-2a_3d1p_256", 256, 2),
        ("Exp-3a_3d1p_512", 512, 2),
        ("Exp-3b_3d1p_1024", 1024, 2),
        ("Exp-3c_3d1p_2048", 2048, 2),
        ("Exp-4_3d1p_4096", 4096, 2),
        ("Exp-4_3d1p_8192", 8192, 1),
    ]:
        exps[key] = await run_interference_subexp(
            f"GLM54_{key}", host, port, model, pb,
            n_decode=3,
            prefill_specs=make_cold_specs(pb, t_cap, reps, max_tokens=1),
            decode_max_tokens=600,
            decode_ready_min_events=3,
        )
    exps["Exp-5_c4_mixed"] = await run_exp5_mixed_agent(
        host, port, model, pb, duration_s=45.0, is_glm54=True,
    )
    return out


async def run_suite_glm54_t3_1_ab(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """T3-1 A/B gate on v0110-glm54-r2: c=1 [512, 1024, 2048, 4096] + 3D+1P Exp-4_4096."""
    out: Dict[str, Any] = {"suite": "glm54_t3_1_ab", "model": model, "experiments": {}}
    out["calibration"] = await run_calibration_probe(host, port, model, pb)
    out["c1_baseline"] = await run_c1_prefill_ladder(
        host, port, model, pb,
        buckets=[512, 1024, 2048, 4096],
        reps_map={512: 2, 1024: 2, 2048: 2, 4096: 2},
    )
    out["experiments"]["Exp-4_3d1p_4096"] = await run_interference_subexp(
        "T3_1_Exp-4_3d1p_4096", host, port, model, pb,
        n_decode=3,
        prefill_specs=make_cold_specs(pb, 4096, 2, max_tokens=1),
        decode_max_tokens=600,
        decode_ready_min_events=3,
    )
    return out


async def run_suite_glm54_t3_grid(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """T3-2 4-point scheduler grid suite on v0110-glm54-r2: Exp-0b + 3D+1P(512/4096/8192) + Exp-5(45s)."""
    out: Dict[str, Any] = {"suite": "glm54_t3_grid", "model": model, "experiments": {}}
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)

    # 1. Exp-0b: c=4 concurrent arrival (4x prompt=256, max_tokens=128)
    print("[T3_2_Exp-0b_c4_queue] Launching 4 concurrent streams (prompt=256, max_tokens=128)...", flush=True)
    await wait_server_idle(host, port)
    m_before = await fetch_metrics_snapshot(host, port)
    queue_obs: Dict[str, Any] = {"max_active_seen": 0, "max_pending_seen": 0}
    stop_obs = False

    async def observe_queue() -> None:
        while not stop_obs:
            try:
                snap = await fetch_metrics_snapshot(host, port)
                js = snap.get("json") or {}
                queue_obs["max_active_seen"] = max(queue_obs["max_active_seen"], int(js.get("active", 0)))
                queue_obs["max_pending_seen"] = max(queue_obs["max_pending_seen"], int(js.get("pending", 0)))
            except Exception:
                pass
            await asyncio.sleep(0.4)

    obs_task = asyncio.create_task(observe_queue())
    coros = []
    for wid in range(4):
        p_txt, _ = pb.build_decode_prompt(wid, target_total_tokens=256)
        coros.append(post_chat_stream(
            host, port,
            {
                "model": model,
                "messages": [{"role": "user", "content": p_txt}],
                "max_tokens": 128,
                "temperature": 0.6,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            tag=f"t3_2_c4q_w{wid}",
            tokenizer=pb.tok,
        ))
    q_res = await asyncio.gather(*coros)
    stop_obs = True
    obs_task.cancel()
    await asyncio.gather(obs_task, return_exceptions=True)
    await wait_server_idle(host, port)
    m_after = await fetch_metrics_snapshot(host, port)
    md_q = compute_metrics_delta(m_before, m_after)
    itl_q = extract_decode_itl(q_res)
    ttfts_q = [round(r.ttft_ms, 2) if r.ttft_ms is not None else None for r in q_res]
    totals_q = [round(r.total_ms, 2) if r.total_ms is not None else None for r in q_res]
    agg_q_tps = round(md_q["delta_generated_tokens"] / max(0.001, md_q["wall_s"]), 2)
    exps["Exp-0b_c4_queue"] = {
        "queue_observation": queue_obs,
        "ttft_ms_per_stream": ttfts_q,
        "total_ms_per_stream": totals_q,
        "aggregate_decode_tps": agg_q_tps,
        "decode_itl": itl_q,
        "metrics_delta": md_q,
    }
    print(
        f"[T3_2_Exp-0b_c4_queue] max_active={queue_obs['max_active_seen']} max_pending={queue_obs['max_pending_seen']} | "
        f"TTFTs={ttfts_q} ms | totals={totals_q} ms | agg_dec={agg_q_tps} tok/s",
        flush=True,
    )

    for key, t_cap, reps in [
        ("Exp-3a_3d1p_512", 512, 2),
        ("Exp-4_3d1p_4096", 4096, 2),
        ("Exp-4_3d1p_8192", 8192, 1),
    ]:
        exps[key] = await run_interference_subexp(
            f"T3_2_{key}", host, port, model, pb,
            n_decode=3,
            prefill_specs=make_cold_specs(pb, t_cap, reps, max_tokens=1),
            decode_max_tokens=600,
            decode_ready_min_events=3,
        )
    exps["Exp-5_c4_mixed"] = await run_exp5_mixed_agent(
        host, port, model, pb, duration_s=45.0, is_glm54=True,
    )
    return out


async def run_suite_glm54_t4_1_ab(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """T4-1 3-state ablation suite on v0110-glm54-r2: Exp-0a (c=1) + Exp-0 (c=4) + Exp-1b (3D+1P T=128)."""
    out: Dict[str, Any] = {"suite": "glm54_t4_1_ab", "model": model, "experiments": {}}
    exps = out["experiments"]
    out["calibration"] = await run_calibration_probe(host, port, model, pb)

    # 1. Exp-0a: Pure c=1 Decode steady-state (15s)
    print("[T4_1_Exp-0a_c1_decode] Starting pure c=1 Decode steady-state (15s)...", flush=True)
    await wait_server_idle(host, port)
    pool1 = BackgroundDecodePool(
        host, port, model, pb, n_decode=1,
        max_tokens=800, prompt_tokens=256, ready_min_events=3,
    )
    await pool1.start_and_wait_ready(timeout_s=90.0)
    m_before = await fetch_metrics_snapshot(host, port)
    w0 = time.perf_counter_ns()
    await asyncio.sleep(15.0)
    w1 = time.perf_counter_ns()
    m_after = await fetch_metrics_snapshot(host, port)
    st1 = await pool1.stop_and_collect(grace_s=0.15)
    md1 = compute_metrics_delta(m_before, m_after)
    itl1 = extract_decode_itl(st1, win_start_ns=w0, win_end_ns=w1)
    tps1 = round(md1["delta_generated_tokens"] / max(0.001, md1["wall_s"]), 2)
    exps["Exp-0a_c1_decode"] = {
        "aggregate_decode_tps": tps1,
        "decode_itl": itl1,
        "metrics_delta": md1,
    }
    print(
        f"[T4_1_Exp-0a_c1_decode] tps={tps1} tok/s | Burst ITL p50={itl1['burst_itl']['p50_ms']} "
        f"p95={itl1['burst_itl']['p95_ms']} p99={itl1['burst_itl']['p99_ms']} "
        f"max={itl1['burst_itl']['max_ms']} ms | accept={md1['speculative_accept_rate_pct']}%",
        flush=True,
    )

    # 2. Exp-0: Pure c=4 Decode steady-state (15s)
    exps["Exp-0_c4_decode"] = await run_exp0_pure_decode(
        host, port, model, pb, steady_s=15.0, max_tokens=600,
    )

    # 3. Exp-1b: 3D + 1P (T=128)
    exps["Exp-1b_3d1p_128"] = await run_interference_subexp(
        "T4_1_Exp-1b_3d1p_128", host, port, model, pb,
        n_decode=3,
        prefill_specs=make_cold_specs(pb, 128, 2, max_tokens=1),
        decode_max_tokens=600,
        decode_ready_min_events=3,
    )
    return out


async def run_suite_ds41_sweep(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """Fast A/B sweep suite for Track 1 scheduler micro-grid: Exp-4A(4K/8K/16K) + Exp-4B_tail(4224/5120) + Exp-5(45s)."""
    cal = await run_calibration_probe(host, port, model, pb)
    out: Dict[str, Any] = {"suite": "ds41_sweep", "model": model, "calibration": cal, "experiments": {}}
    exps = out["experiments"]
    for t_cap, reps in [(4096, 2), (8192, 1), (16384, 1), (4224, 2), (5120, 2)]:
        exps[f"Exp-4_3D_1P_{t_cap}"] = await run_interference_subexp(
            f"Sweep_3D+1P_{t_cap}", host, port, model, pb,
            n_decode=3, prefill_specs=make_cold_specs(pb, t_cap, reps, max_tokens=1),
        )
    exps["Exp-5"] = await run_exp5_mixed_agent(host, port, model, pb, duration_s=45.0, is_glm54=False)
    return out


async def run_suite_c1_64k(host: str, port: int, model: str, pb: PromptBuilder) -> Dict[str, Any]:
    """c=1 64K cold prefill regression check (target >= 11,200 tok/s, zero Stage-DMA slowdown)."""
    cal = await run_calibration_probe(host, port, model, pb)
    out: Dict[str, Any] = {"suite": "c1_64k", "model": model, "calibration": cal, "runs": []}
    for i in range(2):
        await wait_server_idle(host, port)
        prompt, _ = pb.build_cold_prompt(65536)
        m_before = await fetch_metrics_snapshot(host, port)
        sr = await post_chat_stream(
            host, port,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            tag=f"c1_64k_{i}",
            tokenizer=pb.tok,
            read_timeout=300.0,
        )
        await wait_server_idle(host, port)
        m_after = await fetch_metrics_snapshot(host, port)
        md = compute_metrics_delta(m_before, m_after)
        ptok = sr.prompt_tokens or md["delta_prefill_tokens"]
        ttft_ms = sr.ttft_ms or (sr.wall_ms or 0.0)
        tps = round(ptok / max(0.001, ttft_ms / 1000.0), 2)
        rec = {
            "run": i,
            "prompt_tokens": ptok,
            "ttft_ms": round(ttft_ms, 2),
            "prefill_tps": tps,
            "delta_prefill_launches": md["delta_prefill_launches"],
            "delta_prefill_only_launches": md["delta_prefill_only_launches"],
            "delta_terminal_prefill_launches": md["delta_terminal_prefill_launches"],
            "real_avg_chunk_tokens": md["real_avg_chunk_tokens"],
            "real_main_chunk_tokens_excl_anchor": md["real_main_chunk_tokens_excl_anchor"],
            "error": sr.error,
        }
        out["runs"].append(rec)
        print(
            f"[c1_64k run={i}] ptok={ptok} ttft={ttft_ms:.1f}ms ({tps} tok/s) "
            f"launches={md['delta_prefill_launches']} (pf={md['delta_prefill_only_launches']}, term={md['delta_terminal_prefill_launches']}) "
            f"main_chunk={md['real_main_chunk_tokens_excl_anchor']}",
            flush=True,
        )
    valid = [r["prefill_tps"] for r in out["runs"] if not r["error"]]
    out["best_prefill_tps"] = max(valid) if valid else 0.0
    out["mean_prefill_tps"] = round(sum(valid) / len(valid), 2) if valid else 0.0
    out["passed_11200_gate"] = out["best_prefill_tps"] >= 11200.0
    return out


# ---------------------------------------------------------------------------
# Log summary parser helper (for stderr [xflare-cpu / batch-prefill / stage-dma])
# ---------------------------------------------------------------------------
def parse_stderr_summary(log_path: str) -> Dict[str, Any]:
    if not os.path.isfile(log_path):
        return {"error": f"log not found: {log_path}"}
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    interesting_tags = (
        "[xflare-cpu SUMMARY]",
        "[xflare-batch-prefill]",
        "[xflare-stage-dma",
        "[xflare-cold-tier",
        "[xflare-hotswap",
        "[xflare-prestash",
        "[xflare-engram",
        "[xflare-serve] READY",
        "[xflare-serve] Configured scheduler",
        "[xflare-serve] Calibrated",
        "[xflare-serve] Boot",
        "[xflare-serve] Scheduler config:",
        "[xflare-serve] Persisted prefill cost cache",
        "[xflare-serve] Loaded persisted prefill cost cache",
        "[xflare-serve] Live-primed Stage-DMA",
        "[xflare-serve] Cost cache hit",
        "max_concurrency",
        "max_active",
        "Persisting L2",
        "MemAvailable",
    )
    matched: List[str] = []
    for ln in lines:
        s = ln.strip()
        if any(t in s for t in interesting_tags):
            matched.append(s)
    tail_lines = [ln.strip() for ln in lines[-40:] if ln.strip()]
    return {
        "log_path": log_path,
        "total_lines": len(lines),
        "key_lines": matched[-80:],
        "tail_40": tail_lines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="XFlare v0.10.1 c=4 PD Interference Benchmark")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--model", required=True)
    parser.add_argument("--core", required=True, help="Path to Core dir (for embedded frontend.tokenizer)")
    parser.add_argument(
        "--suite",
        required=True,
        choices=["ds41_default", "ds41_inc_only", "ds41_c1", "ds41_c2", "ds41_c3", "ds41_sweep", "c1_64k", "glm54_core", "glm54_c4", "glm54_t3_1_ab", "glm54_t3_grid", "glm54_t4_1_ab", "parse_log"],
    )
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--log", default=None, help="Optional stderr log path to parse")
    args = parser.parse_args()

    if args.suite == "parse_log":
        res = parse_stderr_summary(args.log or "")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        return

    t0 = time.time()
    tok = load_core_tokenizer(args.core)
    pb = PromptBuilder(tok)
    print(f"[init] Loaded embedded tokenizer from {args.core} (vocab={tok.get_vocab_size()})", flush=True)

    if args.suite == "ds41_default":
        res = asyncio.run(run_suite_ds41_default(args.host, args.port, args.model, pb))
    elif args.suite == "ds41_inc_only":
        res = asyncio.run(run_suite_ds41_inc_only(args.host, args.port, args.model, pb))
    elif args.suite == "ds41_c1":
        res = asyncio.run(run_suite_ds41_c1(args.host, args.port, args.model, pb))
    elif args.suite == "ds41_c2":
        res = asyncio.run(run_suite_ds41_warm_ttl("ds41_c2_balanced_ttl3600s", args.host, args.port, args.model, pb))
    elif args.suite == "ds41_c3":
        res = asyncio.run(run_suite_ds41_warm_ttl("ds41_c3_interactive_ttl3600s", args.host, args.port, args.model, pb))
    elif args.suite == "ds41_sweep":
        res = asyncio.run(run_suite_ds41_sweep(args.host, args.port, args.model, pb))
    elif args.suite == "c1_64k":
        res = asyncio.run(run_suite_c1_64k(args.host, args.port, args.model, pb))
    elif args.suite == "glm54_core":
        res = asyncio.run(run_suite_glm54_core(args.host, args.port, args.model, pb))
    elif args.suite == "glm54_c4":
        res = asyncio.run(run_suite_glm54_c4(args.host, args.port, args.model, pb))
    elif args.suite == "glm54_t3_1_ab":
        res = asyncio.run(run_suite_glm54_t3_1_ab(args.host, args.port, args.model, pb))
    elif args.suite == "glm54_t3_grid":
        res = asyncio.run(run_suite_glm54_t3_grid(args.host, args.port, args.model, pb))
    elif args.suite == "glm54_t4_1_ab":
        res = asyncio.run(run_suite_glm54_t4_1_ab(args.host, args.port, args.model, pb))
    else:
        raise ValueError(args.suite)

    res["elapsed_wall_s"] = round(time.time() - t0, 2)
    res["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[done] Wrote {args.out} in {res['elapsed_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
