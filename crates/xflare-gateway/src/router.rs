// SPDX-License-Identifier: Apache-2.0
//! Prefix-sticky multi-backend router with:
//! - Rolling `cache_control` / `status` stripping (`strip_volatile_json`)
//! - Single-block text normalization (`[{"type": "text"|"input_text"|"output_text", "text": s}] -> s`)
//! - Pixel-hash substitution for images (100% invariant to PNG re-encoding!)
//! - Cumulative `blake3` prefix chain + `previous_response_id` pinning + session headers
//! - Load-skew spill protection & `exclude_backends` automatic failover

use axum::http::HeaderMap;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const MAX_PREFIX_ITEMS: usize = 512;
const PREFIX_LRU_CAP: usize = 128_000;
const RESP_PIN_CAP: usize = 32_000;
const PREFIX_TTL: Duration = Duration::from_secs(7200);

const SESSION_HEADERS: &[&str] = &[
    "session_id",
    "x-session-id",
    "x-conversation-id",
    "x-thread-id",
];

#[derive(Clone, Debug)]
pub struct BackendSpec {
    #[allow(dead_code)]
    pub index: usize,
    pub addr: String,
}

#[derive(Clone, Debug)]
pub struct RouteLease {
    pub backend_idx: usize,
    pub backend_addr: String,
    #[allow(dead_code)]
    pub reason: &'static str,
    pub prefix_hashes: Vec<[u8; 32]>,
    pub extra_keys: Vec<[u8; 32]>,
}

pub fn strip_volatile_json(
    val: &Value,
    drop_status: bool,
    uri_to_rgb: &HashMap<String, String>,
) -> Value {
    match val {
        Value::String(s) => {
            if let Some(hex) = uri_to_rgb.get(s) {
                Value::String(format!("img:{hex}"))
            } else {
                Value::String(s.clone())
            }
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| strip_volatile_json(v, drop_status, uri_to_rgb))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                if k == "cache_control" || (drop_status && k == "status") {
                    continue;
                }
                if let Some(v) = map.get(k) {
                    out.insert(k.clone(), strip_volatile_json(v, drop_status, uri_to_rgb));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn normalize_content_value(content: &Value, uri_to_rgb: &HashMap<String, String>) -> Value {
    let cleaned = strip_volatile_json(content, false, uri_to_rgb);
    if let Value::Array(arr) = cleaned {
        let mut norm_blocks = Vec::with_capacity(arr.len());
        for block in arr {
            if let Value::Object(mut obj) = block {
                let is_text_like = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| matches!(t, "text" | "input_text" | "output_text"));
                if is_text_like && obj.get("text").is_some_and(Value::is_string) {
                    obj.insert("type".to_string(), Value::String("text".to_string()));
                }
                norm_blocks.push(Value::Object(obj));
            } else {
                norm_blocks.push(block);
            }
        }
        if norm_blocks.len() == 1 {
            if let Value::Object(ref obj) = norm_blocks[0] {
                if obj.len() == 2
                    && obj.get("type").and_then(Value::as_str) == Some("text")
                    && obj.get("text").is_some_and(Value::is_string)
                {
                    return obj.get("text").unwrap().clone();
                }
            }
        }
        return Value::Array(norm_blocks);
    }
    cleaned
}

fn step_hash(prev: &[u8; 32], payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(prev);
    h.update(b"\0");
    h.update(payload);
    *h.finalize().as_bytes()
}

fn canonical_json_bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap_or_default()
}

pub fn extract_routing_keys(
    payload: &Value,
    headers: &HeaderMap,
    uri_to_rgb: &HashMap<String, String>,
) -> (Vec<[u8; 32]>, Vec<[u8; 32]>, Vec<[u8; 32]>) {
    let mut pinned = Vec::new();
    let mut session = Vec::new();
    let mut hashes = Vec::new();

    if let Some(prev_resp) = payload
        .get("previous_response_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let seed = *blake3::hash(b"xflare-resp-id:v1").as_bytes();
        pinned.push(step_hash(&seed, prev_resp.as_bytes()));
    }

    if let Some(pck) = payload
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let seed = *blake3::hash(b"xflare-pcache-key:v1").as_bytes();
        session.push(step_hash(&seed, pck.as_bytes()));
    }

    for hdr_name in SESSION_HEADERS {
        if let Some(v) = headers.get(*hdr_name).and_then(|x| x.to_str().ok()) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                let seed = *blake3::hash(b"xflare-hdr-sess:v1").as_bytes();
                let combined = format!("{hdr_name}:{trimmed}");
                session.push(step_hash(&seed, combined.as_bytes()));
            }
        }
    }

    let mut digest = *blake3::hash(b"xflare-prefix-chain:v1").as_bytes();
    if let Some(tools) = payload.get("tools") {
        let clean = strip_volatile_json(tools, false, uri_to_rgb);
        digest = step_hash(&digest, &canonical_json_bytes(&clean));
    }
    if let Some(sys) = payload.get("system").or_else(|| payload.get("instructions")) {
        let clean = normalize_content_value(sys, uri_to_rgb);
        digest = step_hash(&digest, &canonical_json_bytes(&clean));
    }

    if let Some(msgs) = payload.get("messages").and_then(Value::as_array) {
        let mut seen_non_sys = false;
        for msg in msgs.iter().take(MAX_PREFIX_ITEMS) {
            if let Some(obj) = msg.as_object() {
                let role = obj
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let mut norm = Map::new();
                norm.insert("role".to_string(), Value::String(role.clone()));
                if let Some(c) = obj.get("content") {
                    norm.insert("content".to_string(), normalize_content_value(c, uri_to_rgb));
                }
                for opt in ["name", "tool_call_id", "tool_calls"] {
                    if let Some(v) = obj.get(opt) {
                        norm.insert(opt.to_string(), strip_volatile_json(v, false, uri_to_rgb));
                    }
                }
                digest = step_hash(&digest, &canonical_json_bytes(&Value::Object(norm)));
                if role != "system" && role != "developer" {
                    seen_non_sys = true;
                }
                if seen_non_sys {
                    hashes.push(digest);
                }
            }
        }
    } else if let Some(inp) = payload.get("input") {
        if let Some(s) = inp.as_str() {
            digest = step_hash(&digest, s.as_bytes());
            hashes.push(digest);
        } else if let Some(items) = inp.as_array() {
            let mut seen_non_sys = false;
            for item in items.iter().take(MAX_PREFIX_ITEMS) {
                let clean = strip_volatile_json(item, true, uri_to_rgb);
                let role = clean
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                digest = step_hash(&digest, &canonical_json_bytes(&clean));
                if role != "system" && role != "developer" {
                    seen_non_sys = true;
                }
                if seen_non_sys {
                    hashes.push(digest);
                }
            }
        }
    } else if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
        if prompt.len() >= 64 {
            let bytes = prompt.as_bytes();
            let mut pos = 0;
            for &bound in &[256usize, 1024, 4096] {
                if bound < bytes.len() {
                    digest = step_hash(&digest, &bytes[pos..bound]);
                    hashes.push(digest);
                    pos = bound;
                }
            }
            if pos < bytes.len() {
                digest = step_hash(&digest, &bytes[pos..]);
                hashes.push(digest);
            }
        }
    }

    (pinned, hashes, session)
}

struct LruEntry {
    backend_idx: usize,
    updated_at: Instant,
    epoch: u64,
}

struct RouterInner {
    inflight: Vec<usize>,
    rr_cursor: usize,
    lru: HashMap<[u8; 32], LruEntry>,
    order: VecDeque<([u8; 32], u64)>,
    resp_pins: HashMap<String, (usize, Instant)>,
    next_epoch: u64,
}

pub struct PrefixStickyRouter {
    backends: Vec<BackendSpec>,
    max_inflight: usize,
    max_skew: usize,
    inner: Mutex<RouterInner>,
    pub sticky_hits: AtomicU64,
    pub sticky_misses: AtomicU64,
    pub spill_fallbacks: AtomicU64,
    pub failovers: AtomicU64,
    pub total_requests: AtomicU64,
}

impl PrefixStickyRouter {
    pub fn new(backend_addrs: Vec<String>, max_inflight: usize, max_skew: usize) -> Self {
        let backends: Vec<BackendSpec> = backend_addrs
            .into_iter()
            .enumerate()
            .map(|(index, addr)| BackendSpec { index, addr })
            .collect();
        assert!(!backends.is_empty(), "at least one backend is required");
        let n = backends.len();
        Self {
            backends,
            max_inflight: max_inflight.max(1),
            max_skew: max_skew.max(1),
            inner: Mutex::new(RouterInner {
                inflight: vec![0; n],
                rr_cursor: 0,
                lru: HashMap::new(),
                order: VecDeque::new(),
                resp_pins: HashMap::new(),
                next_epoch: 1,
            }),
            sticky_hits: AtomicU64::new(0),
            sticky_misses: AtomicU64::new(0),
            spill_fallbacks: AtomicU64::new(0),
            failovers: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
        }
    }

    pub fn backends(&self) -> &[BackendSpec] {
        &self.backends
    }

    pub fn acquire(
        &self,
        pinned: &[[u8; 32]],
        hashes: &[[u8; 32]],
        session: &[[u8; 32]],
        exclude: &HashSet<usize>,
    ) -> Option<RouteLease> {
        let now = Instant::now();
        let mut g = self.inner.lock().unwrap();
        let eligible: Vec<usize> = (0..self.backends.len())
            .filter(|i| !exclude.contains(i))
            .collect();
        if eligible.is_empty() {
            return None;
        }
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        if !exclude.is_empty() {
            self.failovers.fetch_add(1, Ordering::Relaxed);
        }

        if eligible.len() == 1 {
            let idx = eligible[0];
            g.inflight[idx] += 1;
            return Some(RouteLease {
                backend_idx: idx,
                backend_addr: self.backends[idx].addr.clone(),
                reason: if exclude.is_empty() {
                    "single_backend"
                } else {
                    "failover_single"
                },
                prefix_hashes: hashes.to_vec(),
                extra_keys: pinned.iter().chain(session.iter()).copied().collect(),
            });
        }

        let mut home: Option<(usize, &'static str)> = None;
        for k in pinned {
            if let Some(ent) = g.lru.get(k) {
                if now.duration_since(ent.updated_at) <= PREFIX_TTL
                    && eligible.contains(&ent.backend_idx)
                {
                    home = Some((ent.backend_idx, "pinned_response_id"));
                    break;
                }
            }
        }

        if home.is_none() {
            for k in hashes.iter().rev() {
                if let Some(ent) = g.lru.get(k) {
                    if now.duration_since(ent.updated_at) <= PREFIX_TTL
                        && eligible.contains(&ent.backend_idx)
                    {
                        home = Some((ent.backend_idx, "prefix_hit"));
                        break;
                    }
                }
            }
        }

        if home.is_none() {
            for k in session {
                if let Some(ent) = g.lru.get(k) {
                    if now.duration_since(ent.updated_at) <= PREFIX_TTL
                        && eligible.contains(&ent.backend_idx)
                    {
                        home = Some((ent.backend_idx, "session_hit"));
                        break;
                    }
                }
            }
        }

        let (chosen, reason) = if let Some((h_idx, hit_reason)) = home {
            let min_load = eligible
                .iter()
                .map(|&i| g.inflight[i])
                .min()
                .unwrap_or(0);
            let h_load = g.inflight[h_idx];
            let overloaded = h_load >= self.max_inflight && min_load < self.max_inflight;
            let skewed = hit_reason != "pinned_response_id"
                && h_load.saturating_sub(min_load) >= self.max_skew;
            if overloaded || skewed {
                let spilled = self.pick_least_loaded_locked(&mut g, &eligible);
                self.spill_fallbacks.fetch_add(1, Ordering::Relaxed);
                (spilled, "overload_spill")
            } else {
                self.sticky_hits.fetch_add(1, Ordering::Relaxed);
                (h_idx, hit_reason)
            }
        } else {
            self.sticky_misses.fetch_add(1, Ordering::Relaxed);
            (self.pick_least_loaded_locked(&mut g, &eligible), "least_loaded_miss")
        };

        g.inflight[chosen] += 1;
        Some(RouteLease {
            backend_idx: chosen,
            backend_addr: self.backends[chosen].addr.clone(),
            reason,
            prefix_hashes: hashes.to_vec(),
            extra_keys: pinned.iter().chain(session.iter()).copied().collect(),
        })
    }

    pub fn release(&self, lease: &RouteLease, succeeded: bool, response_id: Option<&str>) {
        let now = Instant::now();
        let mut g = self.inner.lock().unwrap();
        if lease.backend_idx < g.inflight.len() {
            g.inflight[lease.backend_idx] = g.inflight[lease.backend_idx].saturating_sub(1);
        }
        if !succeeded {
            return;
        }
        let idx = lease.backend_idx;
        for &k in lease.prefix_hashes.iter().chain(lease.extra_keys.iter()) {
            Self::put_lru_locked(&mut g, k, idx, now);
        }
        if let Some(rid) = response_id.filter(|s| !s.is_empty()) {
            let seed = *blake3::hash(b"xflare-resp-id:v1").as_bytes();
            let k = step_hash(&seed, rid.as_bytes());
            Self::put_lru_locked(&mut g, k, idx, now);
            if g.resp_pins.len() >= RESP_PIN_CAP {
                g.resp_pins.clear();
            }
            g.resp_pins.insert(rid.to_string(), (idx, now));
        }
    }

    pub fn lookup_response_backend(&self, resp_id: &str) -> Option<String> {
        let now = Instant::now();
        let g = self.inner.lock().unwrap();
        g.resp_pins.get(resp_id).and_then(|&(idx, ts)| {
            if now.duration_since(ts) <= PREFIX_TTL && idx < self.backends.len() {
                Some(self.backends[idx].addr.clone())
            } else {
                None
            }
        })
    }

    pub fn inflight_snapshot(&self) -> Vec<(String, usize)> {
        let g = self.inner.lock().unwrap();
        self.backends
            .iter()
            .enumerate()
            .map(|(i, b)| (b.addr.clone(), g.inflight[i]))
            .collect()
    }

    fn pick_least_loaded_locked(&self, g: &mut RouterInner, eligible: &[usize]) -> usize {
        let n = eligible.len();
        let start = g.rr_cursor % n;
        let mut best = eligible[start];
        let mut best_load = g.inflight[best];
        for off in 1..n {
            let cand = eligible[(start + off) % n];
            let load = g.inflight[cand];
            if load < best_load {
                best = cand;
                best_load = load;
            }
        }
        g.rr_cursor = (g.rr_cursor + 1) % n;
        best
    }

    fn put_lru_locked(g: &mut RouterInner, key: [u8; 32], backend_idx: usize, now: Instant) {
        let ep = g.next_epoch;
        g.next_epoch += 1;
        g.lru.insert(
            key,
            LruEntry {
                backend_idx,
                updated_at: now,
                epoch: ep,
            },
        );
        g.order.push_back((key, ep));
        while g.lru.len() > PREFIX_LRU_CAP {
            if let Some((old_k, old_ep)) = g.order.pop_front() {
                if g.lru.get(&old_k).is_some_and(|e| e.epoch == old_ep) {
                    g.lru.remove(&old_k);
                }
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strip_volatile_ignores_rolling_cache_control_and_status() {
        let uri_map = HashMap::new();
        let hdrs = HeaderMap::new();
        let req1 = json!({
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "text", "text": "Hello world"}]}
            ]
        });
        let req2 = json!({
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello world", "cache_control": {"type": "ephemeral"}},
                {"role": "assistant", "content": "Hi!"}
            ]
        });
        let (_, h1, _) = extract_routing_keys(&req1, &hdrs, &uri_map);
        let (_, h2, _) = extract_routing_keys(&req2, &hdrs, &uri_map);
        assert_eq!(h1[0], h2[0], "rolling cache_control & single-block text MUST hash identically");
    }

    #[test]
    fn sticky_router_pins_prefix_and_fails_over_on_excluded_backend() {
        let router = PrefixStickyRouter::new(
            vec!["127.0.0.1:30001".to_string(), "127.0.0.1:30002".to_string()],
            16,
            10,
        );
        let uri_map = HashMap::new();
        let hdrs = HeaderMap::new();
        let turn1 = json!({
            "messages": [
                {"role": "user", "content": "Explain suffix automaton"}
            ]
        });
        let (p1, h1, s1) = extract_routing_keys(&turn1, &hdrs, &uri_map);
        let l1 = router.acquire(&p1, &h1, &s1, &HashSet::new()).unwrap();
        let first_idx = l1.backend_idx;
        router.release(&l1, true, Some("resp_abc123"));

        let turn2 = json!({
            "messages": [
                {"role": "user", "content": "Explain suffix automaton"},
                {"role": "assistant", "content": "A SAM is a minimal DFA..."},
                {"role": "user", "content": "Show complexity"}
            ]
        });
        let (p2, h2, s2) = extract_routing_keys(&turn2, &hdrs, &uri_map);
        let l2 = router.acquire(&p2, &h2, &s2, &HashSet::new()).unwrap();
        assert_eq!(l2.backend_idx, first_idx);
        assert_eq!(l2.reason, "prefix_hit");
        router.release(&l2, true, None);

        let mut excl = HashSet::new();
        excl.insert(first_idx);
        let l3 = router.acquire(&p2, &h2, &s2, &excl).unwrap();
        assert_ne!(l3.backend_idx, first_idx);
        router.release(&l3, false, None);
    }
}
