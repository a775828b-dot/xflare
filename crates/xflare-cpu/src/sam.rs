//! XFlare v0.8.0 Multi-Tier Lock-Free Host Recall Worker (`xflare-sam`, Phase 3 / P4).
//!
//! Zero external `.so` (`dlopen` removed; `rest_dual_corpus.cpp` statically compiled via `build.rs`)
//! and zero upstream Helios scheduler patches:
//! - Reads `mb.sam_ctrl.mode_flags` with `Ordering::Acquire` (strictly published before `mb_addr_slot` Release):
//!   - **`v4` tier (`SAM_MODE_FLAG_V4_GPU_SAM` set, `TP1 && max_active == 1`)**:
//!     In-session Full-1M SAM runs 100% synchronously in GPU VRAM (`81.01 MiB`). When `--rest-repo`
//!     is NOT mounted (`sam_ctrl.enabled == 0`), `xflare-sam` stays parked at ~0% CPU and GPU emits
//!     0 PCIe mirror writes (zero prose regression). When `--rest-repo` IS mounted, `xflare-sam`
//!     maintains an L1-resident `SlotTail256` (1 KiB/slot, automatic generation-boundary reset for
//!     KV snapshot self-warm in 6 tokens) + `274 MiB` `0-VmLck` pageable `RestDualCorpus` and wakes
//!     via Zen 4 `MONITORX/MWAITX`.
//!   - **`v3` tier (`SAM_MODE_FLAG_V4_GPU_SAM` clear, `c >= 2`, `TP2/TP4`, and legacy `v210/v29b` Cores)**:
//!     Preserves full multi-slot `SlotSam` + `< 1.5 MiB` `CorpusSuffixTable` AND optionally shares
//!     a read-only `274 MiB` `0-VmLck` `RestDualCorpus` across all `c = 2..24` concurrent slots.

use crate::mailbox::{
    SamRecallDesc, SamSlotHint, XFlareMailbox, MAX_SAM_INGEST_RING, MAX_SAM_INLINE_TOKS,
    MAX_SAM_PREFILL_TOKS, MAX_SAM_SLOTS, SAM_MODE_FLAG_DSPARK_ONLY, SAM_MODE_FLAG_HOST_REST,
    SAM_MODE_FLAG_V4_GPU_SAM,
};
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const SAM_MAX_TOKENS_PER_SLOT: usize = 65_536;
const SAM_REBUILD_KEEP_TOKENS: usize = 32_768;
const SAM_MAX_NODES: usize = SAM_MAX_TOKENS_PER_SLOT * 2 + 4;
const SAM_EDGE_HT_SIZE: usize = 1 << 19; // 524,288 buckets (6 MiB lazily allocated per active v3 slot)
const SAM_EDGE_HT_MASK: usize = SAM_EDGE_HT_SIZE - 1;
const CORPUS_BUCKETS: usize = 1 << 15; // 32,768 buckets x 48 B = 1.5 MiB total

pub const SAM_MODE_FLAG_LOW_MASK: u32 = 0xFF;

static REST_EXTERNAL_MOUNTED: AtomicBool = AtomicBool::new(false);
static MWAITX_SUPPORTED: OnceLock<bool> = OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XFlareRestConfig {
    pub target_pageable_bytes: u64,
    pub max_repo_tokens: u32,
    pub max_session_tokens: u32,
    pub min_ngram_len: i32,
    pub min_uniqueness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XFlareRestHit {
    pub matched: i32,
    pub source_corpus: i32,
    pub lcs_len: i32,
    pub valid_k: i32,
    pub bridge_offset: i32,
    pub uniqueness_score: f32,
    pub tokens: [i32; 16],
    pub query_elapsed_ns: u64,
}

impl Default for XFlareRestHit {
    fn default() -> Self {
        Self {
            matched: 0,
            source_corpus: 0,
            lcs_len: 0,
            valid_k: 0,
            bridge_offset: 0,
            uniqueness_score: 0.0,
            tokens: [-1; 16],
            query_elapsed_ns: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XFlareRestStats {
    pub pageable_allocated_bytes: u64,
    pub vmlck_delta_bytes: i64,
    pub repo_tokens_indexed: u64,
    pub session_tokens_indexed: u64,
    pub total_queries: u64,
    pub repo_hits: u64,
    pub session_hits: u64,
    pub ambiguous_rejects: u64,
    pub last_query_ns: u64,
    pub avg_query_us: f64,
}

unsafe extern "C" {
    fn xflare_rest_create(cfg: *const XFlareRestConfig, out_eng: *mut *mut c_void) -> c_int;
    fn xflare_rest_destroy(eng: *mut c_void);
    fn xflare_rest_load_repo_tokens(eng: *mut c_void, tokens: *const i32, num_tokens: usize) -> c_int;
    fn xflare_rest_append_session_tokens(
        eng: *mut c_void,
        tokens: *const i32,
        num_tokens: usize,
        insert_boundary_sentinel: c_int,
    ) -> c_int;
    fn xflare_rest_reset_session(eng: *mut c_void) -> c_int;
    fn xflare_rest_query(
        eng: *mut c_void,
        ctx_history: *const i32,
        ctx_len: usize,
        next_pending: i32,
        bridge_tokens: *const i32,
        num_bridge_tokens: i32,
        out_hit: *mut XFlareRestHit,
    ) -> c_int;
    fn xflare_rest_get_stats(eng: *const c_void, out_stats: *mut XFlareRestStats) -> c_int;
}

/// Safe statically-linked handle to the `256-512 MiB` `0-VmLck` pageable REST Dual-Corpus Suffix Index.
pub struct RestDualCorpus {
    eng: *mut c_void,
    loaded_repo_path: String,
}

unsafe impl Send for RestDualCorpus {}
unsafe impl Sync for RestDualCorpus {}

impl RestDualCorpus {
    pub fn new(cfg: Option<&XFlareRestConfig>) -> Result<Self, String> {
        let mut eng: *mut c_void = std::ptr::null_mut();
        let cfg_ptr = cfg.map_or(std::ptr::null(), |c| c as *const XFlareRestConfig);
        let rc = unsafe { xflare_rest_create(cfg_ptr, &mut eng) };
        if rc != 0 || eng.is_null() {
            return Err(format!("xflare_rest_create failed with status {rc}"));
        }
        let out = Self {
            eng,
            loaded_repo_path: String::new(),
        };
        if let Ok(st) = out.stats() {
            eprintln!(
                "[xflare-sam] Initialized static Pageable REST Dual-Corpus: {:.2} MiB pageable RAM, VmLck_delta={} B",
                st.pageable_allocated_bytes as f64 / (1024.0 * 1024.0),
                st.vmlck_delta_bytes
            );
        }
        Ok(out)
    }

    pub fn load_repo_tokens(&mut self, tokens: &[i32]) -> Result<(), String> {
        let rc = unsafe { xflare_rest_load_repo_tokens(self.eng, tokens.as_ptr(), tokens.len()) };
        if rc != 0 {
            return Err(format!("xflare_rest_load_repo_tokens failed with status {rc}"));
        }
        REST_EXTERNAL_MOUNTED.store(!tokens.is_empty(), Ordering::Release);
        Ok(())
    }

    pub fn load_repo_file(&mut self, path_str: &str) -> Result<usize, String> {
        if path_str.is_empty() || path_str == "none" || path_str == "clear" {
            let empty: [i32; 0] = [];
            self.load_repo_tokens(&empty)?;
            self.loaded_repo_path.clear();
            return Ok(0);
        }
        if self.loaded_repo_path == path_str {
            REST_EXTERNAL_MOUNTED.store(true, Ordering::Release);
            return Ok(0);
        }
        let bytes = std::fs::read(path_str)
            .map_err(|e| format!("failed to read REST repo tokens '{path_str}': {e}"))?;
        let n = bytes.len() / 4;
        let mut toks = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(4) {
            toks.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        self.load_repo_tokens(&toks)?;
        if !toks.is_empty() {
            self.loaded_repo_path = path_str.to_string();
            eprintln!(
                "[xflare-sam] Loaded REST Repo Corpus ({} tokens) from {}",
                toks.len(),
                path_str
            );
        }
        Ok(toks.len())
    }

    #[inline]
    pub fn append_session(&mut self, toks: &[i32], boundary: bool) {
        if toks.is_empty() {
            return;
        }
        unsafe {
            let _ = xflare_rest_append_session_tokens(
                self.eng,
                toks.as_ptr(),
                toks.len(),
                i32::from(boundary),
            );
        }
    }

    #[inline]
    pub fn reset_session(&mut self) {
        unsafe {
            let _ = xflare_rest_reset_session(self.eng);
        }
    }

    #[inline]
    pub fn query_raw(
        &self,
        ctx: &[i32],
        next_pending: i32,
        bridge: &[i32],
    ) -> Result<XFlareRestHit, i32> {
        let mut hit = XFlareRestHit::default();
        let tail = if ctx.len() > 128 { &ctx[ctx.len() - 128..] } else { ctx };
        let rc = unsafe {
            xflare_rest_query(
                self.eng,
                tail.as_ptr(),
                tail.len(),
                next_pending,
                if bridge.is_empty() { std::ptr::null() } else { bridge.as_ptr() },
                bridge.len() as i32,
                &mut hit,
            )
        };
        if rc == 0 {
            Ok(hit)
        } else {
            Err(rc)
        }
    }

    #[inline]
    pub fn query_into(
        &self,
        ctx: &[i32],
        next_pending: i32,
        out_recalled: &mut [i32; 16],
    ) -> Option<(i32, usize, f32, u32)> {
        if ctx.len() < 5 || next_pending < 0 {
            return None;
        }
        let hit = self.query_raw(ctx, next_pending, &[]).ok()?;
        if hit.matched != 0 && hit.lcs_len >= 6 && hit.valid_k >= 1 && hit.uniqueness_score >= 0.75 {
            let k = (hit.valid_k as usize).min(15);
            out_recalled[..k].copy_from_slice(&hit.tokens[..k]);
            let tier = if hit.source_corpus == 2 { 3u32 } else { 2u32 };
            Some((hit.lcs_len, k, hit.uniqueness_score, tier))
        } else {
            None
        }
    }

    pub fn stats(&self) -> Result<XFlareRestStats, i32> {
        let mut st = XFlareRestStats::default();
        let rc = unsafe { xflare_rest_get_stats(self.eng, &mut st) };
        if rc == 0 { Ok(st) } else { Err(rc) }
    }
}

impl Drop for RestDualCorpus {
    fn drop(&mut self) {
        if !self.eng.is_null() {
            if let Ok(st) = self.stats() {
                if st.total_queries > 0 {
                    eprintln!(
                        "[xflare-sam REST SUMMARY] queries={} repo_hits={} sess_hits={} ambig_rej={} avg_us={:.2}",
                        st.total_queries, st.repo_hits, st.session_hits, st.ambiguous_rejects, st.avg_query_us
                    );
                }
            }
            unsafe { xflare_rest_destroy(self.eng) };
            self.eng = std::ptr::null_mut();
        }
    }
}

/// Detect AMD `MONITORX/MWAITX` support via CPUID `0x8000_0001` ECX bit 29 so non-AMD CPUs
/// automatically fall back to portable spin/sleep without risking `SIGILL`.
#[inline]
fn cpu_supports_mwaitx() -> bool {
    *MWAITX_SUPPORTED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
            if max_ext < 0x8000_0001 {
                return false;
            }
            let ext = core::arch::x86_64::__cpuid(0x8000_0001);
            (ext.ecx & (1u32 << 29)) != 0
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Hardware `MONITORX / MWAITX` wait on AMD Zen 4 (`0.0%` SMT contention while parked in C1,
/// `~0.4 us` instant wakeup on PCIe `st.release.sys.u64` cache-line invalidation).
#[inline]
fn wait_ingest_seq_mwaitx(word: &AtomicU64, expected: u64, max_cycles: u32) {
    if word.load(Ordering::Acquire) != expected {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if cpu_supports_mwaitx() {
        unsafe {
            let addr = word as *const AtomicU64 as *const u8;
            let mut saved_rbx: u64;
            core::arch::asm!(
                "mov {saved}, rbx",
                "mov rax, {addr}",
                "xor ecx, ecx",
                "xor edx, edx",
                "monitorx",
                "mov rax, qword ptr [{addr}]",
                "cmp rax, {exp}",
                "jne 2f",
                "mov ebx, {cyc:e}",
                "mov ecx, 2",
                "xor eax, eax",
                "mwaitx",
                "2:",
                "mov rbx, {saved}",
                addr = in(reg) addr,
                exp = in(reg) expected,
                cyc = in(reg) max_cycles,
                saved = out(reg) saved_rbx,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                options(nostack),
            );
            let _ = saved_rbx;
        }
        return;
    }
    let _ = max_cycles;
    std::thread::sleep(Duration::from_micros(80));
}

#[derive(Clone, Copy)]
struct SamNode {
    len: u32,
    link: i32,
    latest_pos: u32,
    prev_pos: u32,
    /// Fast 2-entry inline transition cache covering >92% of state transitions without HT lookup.
    e0_tok: i32,
    e0_nxt: u32,
    e1_tok: i32,
    e1_nxt: u32,
}

impl Default for SamNode {
    #[inline]
    fn default() -> Self {
        Self {
            len: 0,
            link: -1,
            latest_pos: u32::MAX,
            prev_pos: u32::MAX,
            e0_tok: -1,
            e0_nxt: 0,
            e1_tok: -1,
            e1_nxt: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EdgeBucket {
    key: u64, // ((state + 1) << 32) | (tok as u32), 0 = empty
    target: u32,
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub struct SlotSam {
    pub generation: i64,
    history: Vec<i32>,
    nodes: Vec<SamNode>,
    edges: Box<[EdgeBucket]>,
    edge_count: usize,
    last: u32,
}

impl SlotSam {
    pub fn new(generation: i64) -> Self {
        let mut nodes = Vec::with_capacity(8192);
        nodes.push(SamNode::default()); // root = 0
        Self {
            generation,
            history: Vec::with_capacity(8192),
            nodes,
            edges: vec![EdgeBucket::default(); SAM_EDGE_HT_SIZE].into_boxed_slice(),
            edge_count: 0,
            last: 0,
        }
    }

    pub fn reset(&mut self, generation: i64) {
        self.generation = generation;
        self.history.clear();
        self.nodes.clear();
        self.nodes.push(SamNode::default());
        if self.edge_count > 0 {
            self.edges.fill(EdgeBucket::default());
            self.edge_count = 0;
        }
        self.last = 0;
    }

    #[inline(always)]
    fn ht_get(&self, state: u32, tok: i32) -> u32 {
        let key = (((state as u64) + 1) << 32) | (tok as u32 as u64);
        let mut idx = (mix64(key) as usize) & SAM_EDGE_HT_MASK;
        loop {
            let b = unsafe { *self.edges.get_unchecked(idx) };
            if b.key == key {
                return b.target;
            }
            if b.key == 0 {
                return 0;
            }
            idx = (idx + 1) & SAM_EDGE_HT_MASK;
        }
    }

    #[inline(always)]
    fn ht_set(&mut self, state: u32, tok: i32, target: u32) {
        let key = (((state as u64) + 1) << 32) | (tok as u32 as u64);
        let mut idx = (mix64(key) as usize) & SAM_EDGE_HT_MASK;
        loop {
            let b = unsafe { self.edges.get_unchecked_mut(idx) };
            if b.key == key {
                b.target = target;
                return;
            }
            if b.key == 0 {
                b.key = key;
                b.target = target;
                self.edge_count += 1;
                return;
            }
            idx = (idx + 1) & SAM_EDGE_HT_MASK;
        }
    }

    #[inline(always)]
    fn get_edge(&self, state: u32, tok: i32) -> u32 {
        let n = unsafe { self.nodes.get_unchecked(state as usize) };
        if n.e0_tok == tok {
            return n.e0_nxt;
        }
        if n.e1_tok == tok {
            return n.e1_nxt;
        }
        if n.e0_tok < 0 || n.e1_tok < 0 {
            return 0;
        }
        self.ht_get(state, tok)
    }

    #[inline(always)]
    fn set_edge(&mut self, state: u32, tok: i32, target: u32) {
        let n = unsafe { self.nodes.get_unchecked_mut(state as usize) };
        if n.e0_tok == tok || n.e0_tok < 0 {
            n.e0_tok = tok;
            n.e0_nxt = target;
            return;
        }
        if n.e1_tok == tok || n.e1_tok < 0 {
            n.e1_tok = tok;
            n.e1_nxt = target;
            return;
        }
        self.ht_set(state, tok, target);
    }

    #[inline]
    fn record_pos(&mut self, mut st: i32, pos: u32) {
        let mut hops = 0;
        while st > 0 && hops < 8 {
            let n = &mut self.nodes[st as usize];
            if n.latest_pos == pos {
                break;
            }
            n.prev_pos = n.latest_pos;
            n.latest_pos = pos;
            st = n.link;
            hops += 1;
        }
    }

    fn compact_if_needed(&mut self) {
        if self.history.len() < SAM_MAX_TOKENS_PER_SLOT
            && self.nodes.len() + 4 < SAM_MAX_NODES
            && self.edge_count < (SAM_EDGE_HT_SIZE * 5 / 8)
        {
            return;
        }
        let keep = SAM_REBUILD_KEEP_TOKENS.min(self.history.len());
        let tail: Vec<i32> = self.history[self.history.len() - keep..].to_vec();
        let seq_gen = self.generation;
        self.reset(seq_gen);
        for t in tail {
            self.push_token_inner(t);
        }
    }

    pub fn push_token(&mut self, tok: i32) {
        if tok < 0 {
            self.history.push(-1);
            self.last = 0;
            return;
        }
        self.compact_if_needed();
        self.push_token_inner(tok);
    }

    fn push_token_inner(&mut self, tok: i32) {
        let pos = self.history.len() as u32;
        self.history.push(tok);
        let cur = self.nodes.len() as u32;
        let last_len = self.nodes[self.last as usize].len;
        self.nodes.push(SamNode {
            len: last_len + 1,
            link: 0,
            latest_pos: pos,
            prev_pos: u32::MAX,
            ..SamNode::default()
        });

        let mut p = self.last as i32;
        while p >= 0 && self.get_edge(p as u32, tok) == 0 {
            self.set_edge(p as u32, tok, cur);
            p = self.nodes[p as usize].link;
        }
        if p < 0 {
            self.nodes[cur as usize].link = 0;
        } else {
            let pu = p as u32;
            let q = self.get_edge(pu, tok);
            let p_len = self.nodes[pu as usize].len;
            let q_len = self.nodes[q as usize].len;
            if p_len + 1 == q_len {
                self.nodes[cur as usize].link = q as i32;
                self.record_pos(q as i32, pos);
            } else {
                let clone_id = self.nodes.len() as u32;
                let q_node = self.nodes[q as usize];
                self.nodes.push(SamNode {
                    len: p_len + 1,
                    link: q_node.link,
                    latest_pos: pos,
                    prev_pos: q_node.latest_pos,
                    e0_tok: q_node.e0_tok,
                    e0_nxt: q_node.e0_nxt,
                    e1_tok: q_node.e1_tok,
                    e1_nxt: q_node.e1_nxt,
                });
                if q_node.e0_tok >= 0 && q_node.e1_tok >= 0 && self.edge_count > 0 {
                    self.copy_overflow_edges_from_history(q, clone_id);
                }
                while p >= 0 && self.get_edge(p as u32, tok) == q {
                    self.set_edge(p as u32, tok, clone_id);
                    p = self.nodes[p as usize].link;
                }
                self.nodes[q as usize].link = clone_id as i32;
                self.nodes[cur as usize].link = clone_id as i32;
                self.record_pos(clone_id as i32, pos);
            }
        }
        self.last = cur;
    }

    #[inline]
    fn copy_overflow_edges_from_history(&mut self, q: u32, clone_id: u32) {
        let qn = self.nodes[q as usize];
        for &occ in &[qn.latest_pos, qn.prev_pos] {
            let idx = (occ as usize).wrapping_add(1);
            if occ != u32::MAX && idx < self.history.len() {
                let nxt_tok = self.history[idx];
                if nxt_tok >= 0 && nxt_tok != qn.e0_tok && nxt_tok != qn.e1_tok {
                    let tgt = self.ht_get(q, nxt_tok);
                    if tgt != 0 {
                        self.ht_set(clone_id, nxt_tok, tgt);
                    }
                }
            }
        }
    }

    pub fn query_next_pending(&self, next_pending: i32, out_recalled: &mut [i32; 16]) -> (i32, usize) {
        let m = self.history.len();
        if next_pending < 0 || m < 4 {
            return (0, 0);
        }
        let mut best_lcs: i32 = 0;
        let mut best_pos: usize = 0;

        let mut u = self.last as i32;
        let mut hops = 0usize;
        while u >= 0 && hops < 96 {
            hops += 1;
            let uu = u as u32;
            let v = self.get_edge(uu, next_pending);
            if v != 0 {
                let vn = &self.nodes[v as usize];
                for &cand_occ in &[vn.latest_pos, vn.prev_pos] {
                    if cand_occ == u32::MAX {
                        continue;
                    }
                    let pos = cand_occ as usize;
                    if pos + 1 >= m || self.history[pos] != next_pending {
                        continue;
                    }
                    let mut lcs = 1usize;
                    let max_back = pos.min(m).min(127);
                    while lcs <= max_back {
                        let a = self.history[pos - lcs];
                        let b = self.history[m - lcs];
                        if a < 0 || a != b {
                            break;
                        }
                        lcs += 1;
                    }
                    if (lcs as i32) >= 4
                        && ((lcs as i32) > best_lcs || ((lcs as i32) == best_lcs && pos > best_pos))
                    {
                        best_lcs = lcs as i32;
                        best_pos = pos;
                    }
                }
                if best_lcs >= 6 {
                    break;
                }
            }
            u = self.nodes[uu as usize].link;
        }

        if best_lcs < 4 {
            return (0, 0);
        }
        let mut valid_k = 0usize;
        let max_k = (m - 1 - best_pos).min(15);
        for k in 0..max_k {
            let t = self.history[best_pos + 1 + k];
            if t < 0 {
                break;
            }
            out_recalled[valid_k] = t;
            valid_k += 1;
        }
        let min_k = if best_lcs >= 6 { 1 } else { 2 };
        if valid_k < min_k {
            return (0, 0);
        }
        (best_lcs, valid_k)
    }

    #[inline]
    pub fn tail_4_plus_pending(&self, next_pending: i32) -> Option<[i32; 5]> {
        let m = self.history.len();
        if next_pending < 0 || m < 4 {
            return None;
        }
        let t0 = self.history[m - 4];
        let t1 = self.history[m - 3];
        let t2 = self.history[m - 2];
        let t3 = self.history[m - 1];
        if t0 < 0 || t1 < 0 || t2 < 0 || t3 < 0 {
            return None;
        }
        Some([t0, t1, t2, t3, next_pending])
    }

    #[inline]
    pub fn history_slice(&self) -> &[i32] {
        &self.history
    }

    #[inline]
    pub fn last_tok(&self) -> i32 {
        self.history.last().copied().unwrap_or(-1)
    }
}

/// Model-agnostic `< 1.5 MiB` cross-session unambiguous 5-gram boilerplate continuation table.
#[derive(Clone, Copy)]
struct CorpusEntry {
    hash: u64,
    prefix: [i32; 5],
    cont: [i32; 6],
    cont_len: u8,
    hits: u8,
    ambiguous: bool,
}

impl Default for CorpusEntry {
    fn default() -> Self {
        Self {
            hash: 0,
            prefix: [-1; 5],
            cont: [-1; 6],
            cont_len: 0,
            hits: 0,
            ambiguous: false,
        }
    }
}

pub struct CorpusSuffixTable {
    buckets: Box<[CorpusEntry]>,
}

impl CorpusSuffixTable {
    pub fn new() -> Self {
        Self {
            buckets: vec![CorpusEntry::default(); CORPUS_BUCKETS].into_boxed_slice(),
        }
    }

    #[inline]
    fn hash_5gram(p: &[i32; 5]) -> u64 {
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        for &t in p {
            h = mix64(h ^ (t as u32 as u64));
        }
        h | 1
    }

    pub fn observe_window(&mut self, tokens: &[i32]) {
        if tokens.len() < 8 {
            return;
        }
        let step = if tokens.len() > 4096 { 2 } else { 1 };
        let mut i = 0usize;
        while i + 7 <= tokens.len() {
            let p = [tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3], tokens[i + 4]];
            if p.iter().all(|&x| x >= 0) && tokens[i + 5] >= 0 && tokens[i + 6] >= 0 {
                let h = Self::hash_5gram(&p);
                let idx = (h as usize) & (CORPUS_BUCKETS - 1);
                let ent = &mut self.buckets[idx];
                let max_c = (tokens.len() - (i + 5)).min(6);
                let mut c_arr = [-1i32; 6];
                let mut cl = 0usize;
                for k in 0..max_c {
                    if tokens[i + 5 + k] < 0 {
                        break;
                    }
                    c_arr[k] = tokens[i + 5 + k];
                    cl += 1;
                }
                if cl >= 2 {
                    if ent.hash == 0 {
                        ent.hash = h;
                        ent.prefix = p;
                        ent.cont = c_arr;
                        ent.cont_len = cl as u8;
                        ent.hits = 1;
                        ent.ambiguous = false;
                    } else if ent.hash == h && ent.prefix == p {
                        if !ent.ambiguous {
                            let common = (ent.cont_len as usize).min(cl);
                            let mut same_len = 0usize;
                            while same_len < common && ent.cont[same_len] == c_arr[same_len] {
                                same_len += 1;
                            }
                            if same_len < 2 {
                                ent.ambiguous = true;
                            } else {
                                ent.cont_len = same_len as u8;
                                ent.hits = ent.hits.saturating_add(1);
                            }
                        }
                    }
                }
            }
            i += step;
        }
    }

    #[inline]
    pub fn query(&self, prefix: &[i32; 5], out: &mut [i32; 16]) -> (i32, usize) {
        let h = Self::hash_5gram(prefix);
        let idx = (h as usize) & (CORPUS_BUCKETS - 1);
        let ent = &self.buckets[idx];
        if ent.hash == h && !ent.ambiguous && ent.hits >= 3 && ent.cont_len >= 2 && &ent.prefix == prefix {
            let k = (ent.cont_len as usize).min(6);
            out[..k].copy_from_slice(&ent.cont[..k]);
            (5, k)
        } else {
            (0, 0)
        }
    }
}

/// L1-resident 256-token per-slot tail (`1 KiB/slot`) for `v4` REST lookups with automatic
/// generation-change boundary clearing (zero Helios patches; self-warms in 6 tokens on KV cache hit).
#[derive(Clone)]
pub struct SlotTail256 {
    pub generation: i64,
    buf: [i32; 256],
    len: usize,
}

impl SlotTail256 {
    #[inline]
    pub fn new(generation: i64) -> Self {
        Self {
            generation,
            buf: [-1; 256],
            len: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.generation = -1;
        self.len = 0;
    }

    #[inline]
    pub fn push_slice(&mut self, toks: &[i32]) {
        if toks.is_empty() {
            return;
        }
        if toks.len() >= 256 {
            self.buf.copy_from_slice(&toks[toks.len() - 256..]);
            self.len = 256;
        } else {
            let keep = self.len.min(256 - toks.len());
            if keep > 0 && keep < self.len {
                self.buf.copy_within((self.len - keep)..self.len, 0);
            }
            self.buf[keep..keep + toks.len()].copy_from_slice(toks);
            self.len = keep + toks.len();
        }
    }

    #[inline]
    pub fn prepare_generation(&mut self, generation: i64) {
        if self.generation != generation {
            self.generation = generation;
            // Clear stale previous-session tokens so KV-snapshot turns never bridge stale history
            self.len = 0;
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[i32] {
        &self.buf[..self.len]
    }

    #[inline]
    pub fn last_tok(&self) -> i32 {
        if self.len > 0 {
            self.buf[self.len - 1]
        } else {
            -1
        }
    }
}

#[inline]
pub fn publish_sam_hint(
    hint: &SamSlotHint,
    generation: i64,
    expected_pending: i32,
    lcs_len: i32,
    valid_k: usize,
    source_tier: u32,
    recalled: &[i32; 16],
) {
    publish_sam_hint_scored_with_anchor(
        hint,
        generation,
        expected_pending,
        lcs_len,
        valid_k,
        source_tier,
        1.0,
        0,
        -1,
        recalled,
    );
}

#[inline]
pub fn publish_sam_hint_scored_with_anchor(
    hint: &SamSlotHint,
    generation: i64,
    expected_pending: i32,
    lcs_len: i32,
    valid_k: usize,
    source_tier: u32,
    uniqueness: f32,
    bridge_offset: u32,
    anchor_prev_tok: i32,
    recalled: &[i32; 16],
) {
    let cur = hint.seq1.load(Ordering::Relaxed);
    let odd = (cur & !1u64).wrapping_add(1);
    hint.seq1.store(odd, Ordering::Release);
    hint.seq2.store(odd, Ordering::Release);
    fence(Ordering::SeqCst);
    unsafe {
        let p = hint as *const SamSlotHint as *mut SamSlotHint;
        std::ptr::write_volatile(&mut (*p).generation, generation);
        std::ptr::write_volatile(&mut (*p).expected_pending, expected_pending);
        std::ptr::write_volatile(&mut (*p).lcs_len, lcs_len);
        std::ptr::write_volatile(&mut (*p).valid_k, valid_k as i32);
        std::ptr::write_volatile(&mut (*p).source_tier, source_tier);
        std::ptr::write_volatile(&mut (*p).extra_meta[0], uniqueness.to_bits());
        std::ptr::write_volatile(&mut (*p).extra_meta[1], bridge_offset & 0xFF);
        std::ptr::write_volatile(&mut (*p).extra_meta[2], bridge_offset >> 8);
        std::ptr::write_volatile(&mut (*p).extra_meta[5], anchor_prev_tok as u32);
        for i in 0..valid_k.min(16) {
            std::ptr::write_volatile(&mut (*p).recalled[i], recalled[i]);
        }
    }
    fence(Ordering::SeqCst);
    let even = odd.wrapping_add(1);
    hint.seq2.store(even, Ordering::Release);
    hint.seq1.store(even, Ordering::Release);
}

fn maybe_reload_ctrl_file(
    ctrl_path: &str,
    last_mtime: &mut Option<SystemTime>,
    sam_ctrl: &SamRecallDesc,
    is_v4_tier: bool,
    slot_tails: &mut [SlotTail256],
    rest: &mut Option<RestDualCorpus>,
) {
    if ctrl_path.is_empty() {
        return;
    }
    let meta = match std::fs::metadata(ctrl_path) {
        Ok(m) => m,
        Err(_) => return,
    };
    let mtime = meta.modified().ok();
    if mtime.is_some() && *last_mtime == mtime {
        return;
    }
    let Ok(txt) = std::fs::read_to_string(ctrl_path) else { return };
    *last_mtime = mtime;

    let v4_bit = if is_v4_tier { SAM_MODE_FLAG_V4_GPU_SAM } else { 0u32 };
    for raw_line in txt.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "mode" => {
                    let (en, mf_low): (u32, u32) = match val.to_ascii_lowercase().as_str() {
                        "dspark_only" | "0" | "off" => (0, SAM_MODE_FLAG_DSPARK_ONLY),
                        "sam1m" | "gpu_only" | "1" => (0, 1 | 8),
                        "sam1m_rest" | "2" => (1, 1 | 2 | 8 | 64),
                        _ => (1, 0),
                    };
                    let eff_en = if is_v4_tier {
                        if REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) { en } else { 0 }
                    } else {
                        en
                    };
                    sam_ctrl.mode_flags.store(v4_bit | (mf_low & SAM_MODE_FLAG_LOW_MASK), Ordering::Release);
                    sam_ctrl.enabled.store(eff_en, Ordering::Release);
                    for h in &sam_ctrl.hints {
                        publish_sam_hint_scored_with_anchor(h, -1, -1, 0, 0, 0, 0.0, 0, -1, &[0i32; 16]);
                    }
                }
                "repo_tokens_path" => {
                    if rest.is_none() && val != "none" && val != "clear" && !val.is_empty() {
                        match RestDualCorpus::new(None) {
                            Ok(r) => *rest = Some(r),
                            Err(e) => eprintln!("[xflare-sam] WARNING: failed to initialize REST: {e}"),
                        }
                    }
                    if let Some(r) = rest.as_mut() {
                        if let Err(e) = r.load_repo_file(val) {
                            eprintln!("[xflare-sam] WARNING: {e}");
                        }
                    }
                    if is_v4_tier {
                        let mf_low = sam_ctrl.mode_flags.load(Ordering::Acquire) & SAM_MODE_FLAG_LOW_MASK;
                        let want_host = (mf_low & SAM_MODE_FLAG_DSPARK_ONLY) == 0
                            && (mf_low == 0 || (mf_low & SAM_MODE_FLAG_HOST_REST) != 0);
                        let eff_en = if want_host && REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) { 1 } else { 0 };
                        sam_ctrl.enabled.store(eff_en, Ordering::Release);
                    }
                }
                "reset_session" if val == "1" || val.eq_ignore_ascii_case("true") => {
                    if let Some(r) = rest.as_mut() {
                        r.reset_session();
                    }
                }
                "reset_sam" if val == "1" || val.eq_ignore_ascii_case("true") => {
                    for st in slot_tails.iter_mut() {
                        st.reset();
                    }
                    for h in &sam_ctrl.hints {
                        publish_sam_hint_scored_with_anchor(h, -1, -1, 0, 0, 0, 0.0, 0, -1, &[0i32; 16]);
                    }
                }
                _ => {}
            }
        }
    }
}

pub fn spawn_sam_worker(
    mailbox_addr: usize,
    stop: Arc<AtomicBool>,
    pin_cpu: Option<usize>,
    rest_repo_path: Option<PathBuf>,
) -> Option<std::thread::JoinHandle<()>> {
    if mailbox_addr == 0 {
        return None;
    }
    let ctrl_file = std::env::var("XFLARE_RECALL_CTRL_FILE").unwrap_or_default();
    if std::env::var("XFLARE_SAM_ENABLE").ok().as_deref() == Some("0") && ctrl_file.is_empty() {
        return None;
    }
    let env_rest_path = std::env::var("XFLARE_REST_REPO_TOKENS_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let eff_rest_path = rest_repo_path.or(env_rest_path);
    let force_rest_init = std::env::var("XFLARE_REST_ENABLE").ok().as_deref() == Some("1");

    std::thread::Builder::new()
        .name("xflare-sam".into())
        .spawn(move || {
            if let Some(cpu) = pin_cpu {
                crate::pin_current_thread(cpu);
            }
            let mb = unsafe { &*(mailbox_addr as *const XFlareMailbox) };
            let sam_ctrl: &SamRecallDesc = &mb.sam_ctrl;
            // Acquire load synchronized with main.rs Release store of `mb_addr_slot`.
            let initial_mf = sam_ctrl.mode_flags.load(Ordering::Acquire);
            let is_v4_tier = (initial_mf & SAM_MODE_FLAG_V4_GPU_SAM) != 0;

            REST_EXTERNAL_MOUNTED.store(false, Ordering::Release);
            let mut rest: Option<RestDualCorpus> = None;
            if eff_rest_path.is_some() || force_rest_init {
                match RestDualCorpus::new(None) {
                    Ok(mut r) => {
                        if let Some(ref rp) = eff_rest_path {
                            if let Err(e) = r.load_repo_file(&rp.to_string_lossy()) {
                                eprintln!("[xflare-sam] WARNING: {e}");
                            }
                        }
                        rest = Some(r);
                    }
                    Err(e) => {
                        eprintln!("[xflare-sam] WARNING: could not initialize static REST engine: {e}");
                    }
                }
            }

            if is_v4_tier {
                let mf_low = initial_mf & SAM_MODE_FLAG_LOW_MASK;
                let want_host = (mf_low & SAM_MODE_FLAG_DSPARK_ONLY) == 0
                    && (mf_low == 0 || (mf_low & SAM_MODE_FLAG_HOST_REST) != 0);
                let eff_en = if want_host && REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) { 1 } else { 0 };
                sam_ctrl.enabled.store(eff_en, Ordering::Release);
                eprintln!(
                    "[xflare-sam] Started in Context Recall v4 tier (81 MiB GPU SAM active, host_rest_enabled={})",
                    eff_en
                );
            } else {
                eprintln!(
                    "[xflare-sam] Started in Context Recall v3 tier (multi-slot Host SAM + shared_rest={})",
                    REST_EXTERNAL_MOUNTED.load(Ordering::Acquire)
                );
            }

            let mut slot_tails: Vec<SlotTail256> = (0..MAX_SAM_SLOTS).map(|_| SlotTail256::new(-1)).collect();
            let mut slot_hint_dirty: [bool; MAX_SAM_SLOTS] = [false; MAX_SAM_SLOTS];
            let mut slots_v3: Vec<Option<SlotSam>> = if is_v4_tier {
                Vec::new()
            } else {
                (0..MAX_SAM_SLOTS).map(|_| None).collect()
            };
            let mut corpus_v3: Option<CorpusSuffixTable> = if is_v4_tier {
                None
            } else {
                Some(CorpusSuffixTable::new())
            };

            let mut last_pref_seq = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
            let mut last_ing_seq = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
            let mut last_ctrl_mtime: Option<SystemTime> = None;
            let mut last_ctrl_check = Instant::now();
            let mut last_active = Instant::now();

            if !ctrl_file.is_empty() && Path::new(&ctrl_file).exists() {
                maybe_reload_ctrl_file(
                    &ctrl_file,
                    &mut last_ctrl_mtime,
                    sam_ctrl,
                    is_v4_tier,
                    &mut slot_tails,
                    &mut rest,
                );
            }

            while !stop.load(Ordering::Relaxed) {
                if !ctrl_file.is_empty() && last_ctrl_check.elapsed() >= Duration::from_millis(20) {
                    last_ctrl_check = Instant::now();
                    maybe_reload_ctrl_file(
                        &ctrl_file,
                        &mut last_ctrl_mtime,
                        sam_ctrl,
                        is_v4_tier,
                        &mut slot_tails,
                        &mut rest,
                    );
                }

                if sam_ctrl.enabled.load(Ordering::Acquire) == 0 {
                    let pw = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                    if pw != last_pref_seq {
                        last_pref_seq = pw;
                        sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                    }
                    let iw = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
                    if iw != last_ing_seq {
                        last_ing_seq = iw;
                        sam_ctrl.ingest_read_seq.store(iw, Ordering::Release);
                    }
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }

                let mut did_work = false;

                // 1. Drain prefill token staging mirror
                let pw = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                if pw != last_pref_seq {
                    did_work = true;
                    let slot = unsafe { std::ptr::read_volatile(&sam_ctrl.prefill_slot) };
                    let seq_gen = unsafe { std::ptr::read_volatile(&sam_ctrl.prefill_generation) };
                    let len = (unsafe { std::ptr::read_volatile(&sam_ctrl.prefill_len) } as usize)
                        .min(MAX_SAM_PREFILL_TOKS);
                    if slot >= 0 && (slot as usize) < MAX_SAM_SLOTS && len > 0 {
                        let su = slot as usize;
                        if is_v4_tier {
                            let tail_n = len.min(256);
                            let src_off = len - tail_n;
                            let mut tail_buf = [0i32; 256];
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    sam_ctrl.prefill_tokens.as_ptr().add(src_off),
                                    tail_buf.as_mut_ptr(),
                                    tail_n,
                                );
                            }
                            let pw2 = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                            if pw2 == pw {
                                slot_tails[su].prepare_generation(seq_gen);
                                slot_tails[su].push_slice(&tail_buf[..tail_n]);
                                last_pref_seq = pw;
                                sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                            } else {
                                last_pref_seq = pw2.wrapping_sub(1);
                            }
                        } else {
                            let mut local_toks = vec![0i32; len];
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    sam_ctrl.prefill_tokens.as_ptr(),
                                    local_toks.as_mut_ptr(),
                                    len,
                                );
                            }
                            let pw2 = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                            if pw2 == pw {
                                let entry = slots_v3[su].get_or_insert_with(|| SlotSam::new(seq_gen));
                                if entry.generation != seq_gen {
                                    entry.reset(seq_gen);
                                }
                                for &t in &local_toks {
                                    entry.push_token(t);
                                }
                                if let Some(ref mut c) = corpus_v3 {
                                    c.observe_window(&local_toks);
                                }
                                last_pref_seq = pw;
                                sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                            } else {
                                last_pref_seq = pw2.wrapping_sub(1);
                            }
                        }
                    } else {
                        last_pref_seq = pw;
                        sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                    }
                }

                // 2. Drain per-step decode commit ring & publish Seqlock hints
                let iw = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
                if iw > last_ing_seq {
                    did_work = true;
                    let mf_low = sam_ctrl.mode_flags.load(Ordering::Acquire) & SAM_MODE_FLAG_LOW_MASK;
                    let allow_host_hint = (mf_low & SAM_MODE_FLAG_DSPARK_ONLY) == 0
                        && (mf_low == 0 || (mf_low & SAM_MODE_FLAG_HOST_REST) != 0);
                    let rest_mounted = REST_EXTERNAL_MOUNTED.load(Ordering::Acquire);

                    if iw - last_ing_seq > MAX_SAM_INGEST_RING as u64 {
                        last_ing_seq = iw - (MAX_SAM_INGEST_RING as u64);
                    }
                    while last_ing_seq < iw {
                        let target_seq = last_ing_seq + 1;
                        let r_idx = ((target_seq - 1) as usize) & (MAX_SAM_INGEST_RING - 1);
                        let ent = &sam_ctrl.ingest_ring[r_idx];
                        let eseq = ent.entry_seq.load(Ordering::Acquire);
                        if eseq < target_seq {
                            break;
                        }
                        if eseq == target_seq {
                            let slot = unsafe { std::ptr::read_volatile(&ent.slot) };
                            let seq_gen = unsafe { std::ptr::read_volatile(&ent.generation) };
                            let cnt = (unsafe { std::ptr::read_volatile(&ent.count) } as usize)
                                .min(MAX_SAM_INLINE_TOKS);
                            let next_pending = unsafe { std::ptr::read_volatile(&ent.next_pending) };
                            let mut toks = [0i32; MAX_SAM_INLINE_TOKS];
                            for j in 0..cnt {
                                toks[j] = unsafe { std::ptr::read_volatile(&ent.tokens[j]) };
                            }
                            if ent.entry_seq.load(Ordering::Acquire) == target_seq
                                && slot >= 0
                                && (slot as usize) < MAX_SAM_SLOTS
                            {
                                let su = slot as usize;
                                if is_v4_tier {
                                    slot_tails[su].prepare_generation(seq_gen);
                                    slot_tails[su].push_slice(&toks[..cnt]);
                                    let anchor_prev = slot_tails[su].last_tok();
                                    let mut published = false;
                                    if rest_mounted && allow_host_hint && next_pending >= 0 {
                                        if let Some(ref r) = rest {
                                            let mut rest_rec = [0i32; 16];
                                            if let Some((r_lcs, r_k, r_uniq, r_tier)) =
                                                r.query_into(slot_tails[su].as_slice(), next_pending, &mut rest_rec)
                                            {
                                                if r_lcs >= 8 && r_uniq >= 0.90 && r_k >= 1 {
                                                    publish_sam_hint_scored_with_anchor(
                                                        &sam_ctrl.hints[su],
                                                        seq_gen,
                                                        next_pending,
                                                        r_lcs,
                                                        r_k,
                                                        r_tier,
                                                        r_uniq,
                                                        0u32,
                                                        anchor_prev,
                                                        &rest_rec,
                                                    );
                                                    slot_hint_dirty[su] = true;
                                                    published = true;
                                                }
                                            }
                                        }
                                    }
                                    if !published && slot_hint_dirty[su] {
                                        publish_sam_hint_scored_with_anchor(
                                            &sam_ctrl.hints[su],
                                            seq_gen,
                                            -1,
                                            0,
                                            0,
                                            0u32,
                                            0.0,
                                            0u32,
                                            -1,
                                            &[0i32; 16],
                                        );
                                        slot_hint_dirty[su] = false;
                                    }
                                } else {
                                    // v3 multi-slot tier: SlotSam -> shared read-only REST -> CorpusSuffixTable
                                    let s_sam = slots_v3[su].get_or_insert_with(|| SlotSam::new(seq_gen));
                                    if s_sam.generation != seq_gen {
                                        s_sam.reset(seq_gen);
                                    }
                                    for &t in &toks[..cnt] {
                                        s_sam.push_token(t);
                                    }
                                    if s_sam.history.len() >= 12 {
                                        let tail_start = s_sam.history.len().saturating_sub(cnt + 8);
                                        if let Some(ref mut c) = corpus_v3 {
                                            c.observe_window(&s_sam.history[tail_start..]);
                                        }
                                    }
                                    if next_pending >= 0 {
                                        let anchor_prev = s_sam.last_tok();
                                        let mut recalled = [0i32; 16];
                                        let (mut lcs_len, mut valid_k) =
                                            s_sam.query_next_pending(next_pending, &mut recalled);
                                        let mut tier = 1u32;
                                        let mut uniq = 1.0f32;
                                        if valid_k == 0 && rest_mounted {
                                            if let Some(ref r) = rest {
                                                if let Some((r_lcs, r_k, r_uniq, r_tier)) =
                                                    r.query_into(s_sam.history_slice(), next_pending, &mut recalled)
                                                {
                                                    if r_lcs >= 8 && r_uniq >= 0.90 && r_k >= 1 {
                                                        lcs_len = r_lcs;
                                                        valid_k = r_k;
                                                        tier = r_tier;
                                                        uniq = r_uniq;
                                                    }
                                                }
                                            }
                                        }
                                        if valid_k == 0 {
                                            if let Some(p5) = s_sam.tail_4_plus_pending(next_pending) {
                                                if let Some(ref c) = corpus_v3 {
                                                    let (c_lcs, c_k) = c.query(&p5, &mut recalled);
                                                    if c_k >= 2 {
                                                        lcs_len = c_lcs;
                                                        valid_k = c_k;
                                                        tier = 2;
                                                        uniq = 0.95;
                                                    }
                                                }
                                            }
                                        }
                                        publish_sam_hint_scored_with_anchor(
                                            &sam_ctrl.hints[su],
                                            seq_gen,
                                            next_pending,
                                            lcs_len,
                                            valid_k,
                                            if valid_k > 0 { tier } else { 0 },
                                            if valid_k > 0 { uniq } else { 0.0 },
                                            0u32,
                                            anchor_prev,
                                            &recalled,
                                        );
                                    }
                                }
                            }
                        }
                        last_ing_seq = target_seq;
                        sam_ctrl.ingest_read_seq.store(last_ing_seq, Ordering::Release);
                    }
                }

                if did_work {
                    last_active = Instant::now();
                } else {
                    let el = last_active.elapsed();
                    if el < Duration::from_millis(500) {
                        wait_ingest_seq_mwaitx(&sam_ctrl.ingest_write_seq, last_ing_seq, 45_000);
                    } else {
                        wait_ingest_seq_mwaitx(&sam_ctrl.ingest_write_seq, last_ing_seq, 700_000);
                    }
                }
            }
        })
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slot_sam_exact_deep_lcs_and_seqlock_publish() {
        let mut sam = SlotSam::new(42);
        sam.push_token(100);
        sam.push_token(101);
        for t in 200..220 {
            sam.push_token(t);
        }
        for t in [501, 502, 503, 504, 999] {
            sam.push_token(t);
        }
        sam.push_token(100);
        sam.push_token(102);
        for t in 200..220 {
            sam.push_token(t);
        }
        for t in [601, 602, 603, 604, 888] {
            sam.push_token(t);
        }

        sam.push_token(100);
        sam.push_token(101);
        for t in 200..219 {
            sam.push_token(t);
        }
        let mut recalled = [0i32; 16];
        let (lcs, k) = sam.query_next_pending(219, &mut recalled);
        assert_eq!(lcs, 22, "SAM must resolve exact 22-token deep LCS (>16 tok)");
        assert!(k >= 4);
        assert_eq!(&recalled[..4], &[501, 502, 503, 504]);

        let hint: SamSlotHint = unsafe { std::mem::zeroed() };
        publish_sam_hint(&hint, 42, 219, lcs, k, 1, &recalled);
        let s1 = hint.seq1.load(Ordering::Acquire);
        let s2 = hint.seq2.load(Ordering::Acquire);
        assert_eq!(s1, s2);
        assert_eq!(s1 & 1, 0);
        assert_eq!(hint.expected_pending, 219);
        assert_eq!(hint.lcs_len, 22);
        assert_eq!(&hint.recalled[..4], &[501, 502, 503, 504]);
    }

    #[test]
    fn test_rest_dual_corpus_zero_vmlck_hit_ambiguity_and_session() {
        let mut rest = RestDualCorpus::new(None).expect("static REST engine init must succeed");
        let st = rest.stats().expect("stats must succeed");
        assert_eq!(st.vmlck_delta_bytes, 0, "REST Dual-Corpus MUST allocate 0 VmLck bytes");
        assert!(
            st.pageable_allocated_bytes >= 256 * 1024 * 1024
                && st.pageable_allocated_bytes <= 512 * 1024 * 1024,
            "REST pageable RAM must lie in [256 MiB, 512 MiB], got {}",
            st.pageable_allocated_bytes
        );

        let mut repo: Vec<i32> = Vec::new();
        repo.extend_from_slice(&[1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 2001, 2002, 2003, 2004, -1]);
        repo.extend_from_slice(&[3001, 3002, 3003, 3004, 3005, 3006, 4001, 4002, 4003, -1]);
        repo.extend_from_slice(&[3001, 3002, 3003, 3004, 3005, 3006, 5001, 5002, 5003, -1]);
        rest.load_repo_tokens(&repo).expect("load_repo_tokens");

        let mut out = [0i32; 16];
        let hit = rest
            .query_into(&[1001, 1002, 1003, 1004, 1005, 1006, 1007], 1008, &mut out)
            .expect("unique 8-gram must hit repo");
        assert_eq!(hit.0, 8);
        assert_eq!(hit.1, 4);
        assert!(hit.2 >= 0.88);
        assert_eq!(hit.3, 2, "repo source must map to tier 2");
        assert_eq!(&out[..4], &[2001, 2002, 2003, 2004]);

        let amb = rest.query_into(&[3001, 3002, 3003, 3004, 3005], 3006, &mut out);
        assert!(amb.is_none(), "conflicting continuations must be rejected as ambiguous");

        let br_hit = rest
            .query_raw(&[1001, 1002, 1003, 1004, 1005, 1006], 1007, &[1008])
            .expect("query_raw");
        assert_eq!(br_hit.matched, 1);
        assert_eq!(br_hit.tokens[0], 1008);

        rest.append_session(&[1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 9001, 9002, 9003], true);
        let sess_hit = rest
            .query_into(&[1001, 1002, 1003, 1004, 1005, 1006, 1007], 1008, &mut out)
            .expect("session output must hit");
        assert_eq!(sess_hit.3, 3, "session output corpus must map to tier 3");
        assert_eq!(&out[..3], &[9001, 9002, 9003]);

        rest.reset_session();
        let after_reset = rest
            .query_into(&[1001, 1002, 1003, 1004, 1005, 1006, 1007], 1008, &mut out)
            .expect("repo hit must return after reset_session");
        assert_eq!(after_reset.3, 2);
        assert_eq!(&out[..4], &[2001, 2002, 2003, 2004]);
    }

    #[test]
    fn test_slot_tail256_generation_reset_and_kv_self_warm() {
        let mut tail = SlotTail256::new(10);
        tail.push_slice(&[11, 12, 13, 14, 15, 16]);
        assert_eq!(tail.as_slice(), &[11, 12, 13, 14, 15, 16]);
        assert_eq!(tail.last_tok(), 16);

        tail.prepare_generation(11);
        assert!(tail.as_slice().is_empty());
        assert_eq!(tail.last_tok(), -1);

        tail.push_slice(&[101, 102, 103]);
        tail.push_slice(&[104, 105, 106]);
        assert_eq!(tail.as_slice(), &[101, 102, 103, 104, 105, 106]);
    }

    #[test]
    fn test_v4_mode_flag_bitmask_separation() {
        let mf_v4_default = SAM_MODE_FLAG_V4_GPU_SAM;
        assert_ne!(mf_v4_default & SAM_MODE_FLAG_V4_GPU_SAM, 0);
        assert_eq!(
            mf_v4_default & SAM_MODE_FLAG_LOW_MASK,
            0,
            "SAM_MODE_FLAG_V4_GPU_SAM (bit 8) must stay disjoint from low ablation mask 0xFF"
        );
    }
}
