// SPDX-License-Identifier: Apache-2.0
//! `xflare-gateway`: Pure-Rust out-of-process HTTP/SSE gateway & prefix-sticky router for XFlare.
//!
//! Architecture invariants:
//! - Strictly out-of-process reverse proxy (`TCP_NODELAY` inbound & outbound); ZERO `0xFE`
//!   out-of-range sentinel tokens sent to `xflare-serve`, ZERO `Helios` patches, ZERO `libds41_asm.so`.
//! - `CanonicalImageLru`: pixel-level `rgb_blake3 -> canonical_data_uri` rewriting across
//!   OpenAI Chat, Anthropic `/v1/messages`, and OpenAI `/v1/responses` for 100% backend KV hits
//!   even when clients re-encode PNG `lvl=1 -> lvl=9`.
//! - True zero-buffer streaming across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
//!   and `/v1/responses` with Double-Parse Guard and instant upstream disconnect cancellation.
//! - Security hardening: RFC 9112 `CL.TE` smuggling guard, multi-pass path traversal guard,
//!   fail-closed constant-time API key authorizer with `proxy-keys.json` expiry & quota.

mod protocols;
mod router;
mod security;
mod stream;
mod vision_cache;

use crate::protocols::{
    anthropic_to_openai_chat, normalize_responses_tool_choice, openai_chat_to_anthropic_json,
    openai_chat_to_responses_json, responses_to_openai_chat, AnthropicStreamTranslator,
    ResponsesStreamTranslator,
};
use crate::router::{extract_routing_keys, PrefixStickyRouter, RouteLease};
use crate::security::{normalize_v1_path, validate_cl_te_headers, ApiKeyAuthorizer};
use crate::stream::{
    normalize_non_stream_chat_response, ModelStreamProfile, SseDeltaProcessor, ToolNameResolver,
};
use crate::vision_cache::CanonicalImageLru;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, OriginalUri, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

struct Config {
    host: String,
    port: u16,
    backends: Vec<String>,
    api_key: Option<String>,
    api_key_file: Option<PathBuf>,
    keys_file: Option<PathBuf>,
    primary_model: Option<String>,
    aliases: Vec<String>,
    model_profile: ModelStreamProfile,
    image_cache_mib: usize,
    image_cache_max: usize,
    max_inflight: usize,
    max_skew: usize,
    max_body_mib: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8000,
            backends: vec!["127.0.0.1:39504".to_string()],
            api_key: None,
            api_key_file: None,
            keys_file: None,
            primary_model: None,
            aliases: Vec::new(),
            model_profile: ModelStreamProfile::Auto,
            image_cache_mib: 512,
            image_cache_max: 256,
            max_inflight: 16,
            max_skew: 10,
            max_body_mib: 128,
        }
    }
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--help" | "-h" => {
                println!(
                    "xflare-gateway v{} — Pure-Rust out-of-process HTTP/SSE gateway for XFlare\n\
                     Options:\n\
                       --host <ADDR>             Listen host (default: 127.0.0.1)\n\
                       --port <PORT>             Listen port (default: 8000)\n\
                       --backends <H:P[,H:P]>    Upstream xflare-serve backends (default: 127.0.0.1:39504)\n\
                       --api-key <KEY>           Inline master API key\n\
                       --api-key-file <PATH>     Master API key file\n\
                       --keys-file <PATH>        Sub-keys JSON file (proxy-keys.json)\n\
                       --primary-model <NAME>    Force upstream model name rewrite\n\
                       --aliases <A[,B]>         Extra model aliases advertised on /v1/models\n\
                       --model-profile <PROF>    auto | deepseek | glm | passthrough (default: auto)\n\
                       --image-cache-mib <MIB>   CanonicalImageLru max memory MiB (default: 512)\n\
                       --image-cache-max <N>     CanonicalImageLru max entries (default: 256)\n\
                       --max-inflight <N>        Per-backend inflight spill threshold (default: 16)\n\
                       --max-skew <N>            Cross-backend inflight skew spill threshold (default: 10)\n\
                       --max-body-mib <MIB>      Max HTTP request body MiB (default: 128)",
                    env!("CARGO_PKG_VERSION")
                );
                std::process::exit(0);
            }
            "--host" => cfg.host = next_val(&mut i, "--host")?,
            "--port" => {
                cfg.port = next_val(&mut i, "--port")?
                    .parse()
                    .map_err(|_| "invalid --port".to_string())?;
            }
            "--backends" => {
                let raw = next_val(&mut i, "--backends")?;
                cfg.backends = raw
                    .split(',')
                    .map(|s| s.trim().trim_start_matches("http://").trim_end_matches('/').to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if cfg.backends.is_empty() {
                    return Err("--backends cannot be empty".to_string());
                }
            }
            "--api-key" => cfg.api_key = Some(next_val(&mut i, "--api-key")?),
            "--api-key-file" => cfg.api_key_file = Some(PathBuf::from(next_val(&mut i, "--api-key-file")?)),
            "--keys-file" => cfg.keys_file = Some(PathBuf::from(next_val(&mut i, "--keys-file")?)),
            "--primary-model" => cfg.primary_model = Some(next_val(&mut i, "--primary-model")?),
            "--aliases" => {
                let raw = next_val(&mut i, "--aliases")?;
                cfg.aliases = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--model-profile" => {
                cfg.model_profile = ModelStreamProfile::parse(&next_val(&mut i, "--model-profile")?);
            }
            "--image-cache-mib" => {
                cfg.image_cache_mib = next_val(&mut i, "--image-cache-mib")?
                    .parse()
                    .map_err(|_| "invalid --image-cache-mib".to_string())?;
            }
            "--image-cache-max" => {
                cfg.image_cache_max = next_val(&mut i, "--image-cache-max")?
                    .parse()
                    .map_err(|_| "invalid --image-cache-max".to_string())?;
            }
            "--max-inflight" => {
                cfg.max_inflight = next_val(&mut i, "--max-inflight")?
                    .parse()
                    .map_err(|_| "invalid --max-inflight".to_string())?;
            }
            "--max-skew" => {
                cfg.max_skew = next_val(&mut i, "--max-skew")?
                    .parse()
                    .map_err(|_| "invalid --max-skew".to_string())?;
            }
            "--max-body-mib" => {
                cfg.max_body_mib = next_val(&mut i, "--max-body-mib")?
                    .parse()
                    .map_err(|_| "invalid --max-body-mib".to_string())?;
            }
            other => return Err(format!("unknown CLI flag: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

struct GatewayState {
    router: Arc<PrefixStickyRouter>,
    vision: Arc<CanonicalImageLru>,
    auth: Arc<ApiKeyAuthorizer>,
    primary_model: Option<String>,
    discovered_model: RwLock<Option<String>>,
    aliases: HashSet<String>,
    model_profile: ModelStreamProfile,
    req_seq: AtomicU64,
    upstream_errors: AtomicU64,
    client_cancels: AtomicU64,
}

impl GatewayState {
    fn next_id(&self, prefix: &str) -> String {
        let seq = self.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{prefix}_{:08x}_{seq}", unix_secs())
    }

    fn effective_upstream_model(&self, requested: &str) -> Option<String> {
        let req_trimmed = requested.trim();
        let req_clean = strip_ctx_suffix(req_trimmed);
        if let Some(ref forced) = self.primary_model {
            if req_clean.is_empty()
                || req_clean.eq_ignore_ascii_case("auto")
                || self.aliases.contains(req_clean)
                || self.aliases.contains(req_trimmed)
            {
                return Some(forced.clone());
            }
        }
        if req_clean.is_empty() || req_clean.eq_ignore_ascii_case("auto") {
            if let Some(ref d) = *self.discovered_model.read().unwrap() {
                return Some(d.clone());
            }
            return self.primary_model.clone();
        }
        if self.aliases.contains(req_clean) || self.aliases.contains(req_trimmed) {
            if let Some(ref d) = *self.discovered_model.read().unwrap() {
                return Some(d.clone());
            }
        }
        if req_clean != req_trimmed {
            return Some(req_clean.to_string());
        }
        None
    }

    fn check_security(&self, raw_path: &str, headers: &HeaderMap) -> Result<(), Response> {
        if let Err(reason) = validate_cl_te_headers(headers) {
            return Err(api_error(StatusCode::BAD_REQUEST, reason, "invalid_framing"));
        }
        if raw_path.starts_with("/v1") && normalize_v1_path(raw_path).is_none() {
            return Err(api_error(
                StatusCode::NOT_FOUND,
                "invalid /v1 path",
                "invalid_path",
            ));
        }
        if let Err((status, msg)) = self.auth.authorize(headers) {
            return Err(api_error(status, msg, "auth_error"));
        }
        Ok(())
    }
}

/// Normalize third-party OpenAI `/v1/chat/completions` client quirks in-place without
/// altering valid multimodal or structured requests:
/// - `role: "developer"` -> `"system"`
/// - Flatten pure-text `role: "tool"` content arrays / JSON objects into strings (preserving images & `tool_error`)
/// - Backfill missing `tool_call_id` on `role: "tool"` from preceding `assistant.tool_calls`
/// - Normalize flat `tool_choice` objects
/// - Ensure `stream_options.include_usage = true` when `stream: true` and `stream_options` is omitted
fn normalize_openai_chat_request(payload: &mut Value) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };
    if obj.get("stream").and_then(Value::as_bool) == Some(true)
        && obj.get("stream_options").map_or(true, Value::is_null)
    {
        obj.insert("stream_options".to_string(), json!({"include_usage": true}));
    }
    if let Some(tc) = obj.get("tool_choice").cloned() {
        let norm = normalize_responses_tool_choice(&tc);
        if norm != tc {
            obj.insert("tool_choice".to_string(), norm);
        }
    }
    let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let mut last_call_ids: Vec<String> = Vec::new();
    let mut tool_idx: usize = 0;
    for msg in msgs.iter_mut() {
        let Some(m) = msg.as_object_mut() else {
            continue;
        };
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if role == "developer" {
            m.insert("role".to_string(), json!("system"));
        } else if role == "assistant" {
            last_call_ids.clear();
            tool_idx = 0;
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        last_call_ids.push(id.to_string());
                    }
                }
            }
        } else if role == "tool" {
            let missing_id = m
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .map_or(true, str::is_empty);
            if missing_id {
                if let Some(inferred) = last_call_ids.get(tool_idx) {
                    m.insert("tool_call_id".to_string(), json!(inferred));
                }
            }
            tool_idx += 1;

            if let Some(c) = m.get("content") {
                match c {
                    Value::Array(parts) => {
                        let all_plain_text = !parts.is_empty()
                            && parts.iter().all(|p| {
                                p.get("type").and_then(Value::as_str) == Some("text")
                                    && p.get("text").and_then(Value::as_str).is_some()
                            });
                        if all_plain_text {
                            let joined: Vec<&str> = parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect();
                            m.insert("content".to_string(), json!(joined.join("\n")));
                        }
                    }
                    Value::Object(_) => {
                        let s = serde_json::to_string(c).unwrap_or_default();
                        m.insert("content".to_string(), json!(s));
                    }
                    Value::Null => {
                        m.insert("content".to_string(), json!(""));
                    }
                    _ => {}
                }
            }
        } else {
            last_call_ids.clear();
            tool_idx = 0;
        }
    }
}

fn strip_ctx_suffix(name: &str) -> &str {
    if let Some(open) = name.rfind('[') {
        if name.ends_with(']') {
            let inner = &name[open + 1..name.len() - 1];
            if inner.len() >= 2
                && inner[..inner.len() - 1].bytes().all(|b| b.is_ascii_digit())
                && matches!(inner.as_bytes()[inner.len() - 1], b'k' | b'K' | b'm' | b'M')
            {
                return &name[..open];
            }
        }
    }
    name
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn api_error(status: StatusCode, msg: impl Into<String>, code: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": "invalid_request_error",
                "code": code
            }
        })),
    )
        .into_response()
}

fn anthropic_error(status: StatusCode, msg: impl Into<String>, err_type: &str) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg.into()
            }
        })),
    )
        .into_response()
}

/// Custom TCP listener enforcing `TCP_NODELAY = true` on every accepted socket.
struct NoDelayListener {
    inner: TcpListener,
}

struct NoDelayStream(TcpStream);

impl AsyncRead for NoDelayStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl AsyncWrite for NoDelayStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

impl axum::serve::Listener for NoDelayListener {
    type Io = NoDelayStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.inner.accept().await {
                Ok((stream, addr)) => {
                    let _ = stream.set_nodelay(true);
                    return (NoDelayStream(stream), addr);
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.inner.local_addr()
    }
}

/// Open a `TCP_NODELAY` HTTP/1.1 connection to an upstream backend and send a request.
/// Returns `(status, headers, incoming_body, conn_abort_handle)` so dropping the stream
/// immediately aborts the connection driver and closes the TCP socket!
async fn send_upstream_http1(
    addr: &str,
    method: Method,
    path: &str,
    body_bytes: Bytes,
    content_type: Option<&str>,
) -> Result<(StatusCode, HeaderMap, Incoming, tokio::task::JoinHandle<()>), String> {
    let stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .map_err(|_| format!("connect timeout to {addr}"))?
        .map_err(|e| format!("connect failed to {addr}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| format!("HTTP/1.1 handshake failed to {addr}: {e}"))?;
    let conn_handle = tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut req_builder = hyper::Request::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, addr)
        .header(header::CONNECTION, "close");
    if let Some(ct) = content_type {
        req_builder = req_builder.header(header::CONTENT_TYPE, ct);
    }
    let req = req_builder
        .body(Full::new(body_bytes))
        .map_err(|e| format!("build upstream request failed: {e}"))?;

    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| format!("upstream request to {addr} failed: {e}"))?;
    let (parts, body) = resp.into_parts();
    Ok((parts.status, parts.headers, body, conn_handle))
}

/// Acquire a backend lease with failover on connection errors.
async fn send_with_failover(
    state: &GatewayState,
    method: Method,
    path: &str,
    body_bytes: Bytes,
    pinned: &[[u8; 32]],
    hashes: &[[u8; 32]],
    session: &[[u8; 32]],
) -> Result<(RouteLease, StatusCode, HeaderMap, Incoming, tokio::task::JoinHandle<()>), String> {
    let mut excluded = HashSet::new();
    let mut last_err = "no healthy backends".to_string();
    let max_attempts = state.router.backends().len().max(1);
    for _ in 0..max_attempts {
        let Some(lease) = state.router.acquire(pinned, hashes, session, &excluded) else {
            break;
        };
        match send_upstream_http1(
            &lease.backend_addr,
            method.clone(),
            path,
            body_bytes.clone(),
            Some("application/json"),
        )
        .await
        {
            Ok((status, hdrs, body, handle)) => {
                if status.is_server_error() && excluded.len() + 1 < max_attempts {
                    handle.abort();
                    excluded.insert(lease.backend_idx);
                    state.router.release(&lease, false, None);
                    state.upstream_errors.fetch_add(1, Ordering::Relaxed);
                    last_err = format!("upstream {} returned {status}", lease.backend_addr);
                    continue;
                }
                return Ok((lease, status, hdrs, body, handle));
            }
            Err(e) => {
                excluded.insert(lease.backend_idx);
                state.router.release(&lease, false, None);
                state.upstream_errors.fetch_add(1, Ordering::Relaxed);
                last_err = e;
            }
        }
    }
    Err(last_err)
}

async fn read_full_body(body: Incoming) -> Result<Bytes, String> {
    body.collect()
        .await
        .map(|c| c.to_bytes())
        .map_err(|e| format!("failed reading upstream body: {e}"))
}

async fn handle_health(State(state): State<Arc<GatewayState>>) -> impl IntoResponse {
    let vc = state.vision.stats();
    let backends: Vec<String> = state
        .router
        .backends()
        .iter()
        .map(|b| b.addr.clone())
        .collect();
    Json(json!({
        "status": "ok",
        "gateway": "xflare-gateway",
        "version": env!("CARGO_PKG_VERSION"),
        "backends": backends,
        "image_cache_entries": vc.entries,
        "image_cache_hits": vc.hits,
        "image_cache_rewrites": vc.rewrites,
    }))
}

async fn handle_metrics(State(state): State<Arc<GatewayState>>, uri: Uri) -> Response {
    let vc = state.vision.stats();
    let inflight = state.router.inflight_snapshot();
    let wants_json = uri
        .query()
        .is_some_and(|q| q.split('&').any(|kv| kv.eq_ignore_ascii_case("format=json")));
    if wants_json {
        return Json(json!({
            "gateway": "xflare-gateway",
            "version": env!("CARGO_PKG_VERSION"),
            "requests_total": state.router.total_requests.load(Ordering::Relaxed),
            "sticky_hits": state.router.sticky_hits.load(Ordering::Relaxed),
            "sticky_misses": state.router.sticky_misses.load(Ordering::Relaxed),
            "spill_fallbacks": state.router.spill_fallbacks.load(Ordering::Relaxed),
            "failovers": state.router.failovers.load(Ordering::Relaxed),
            "upstream_errors": state.upstream_errors.load(Ordering::Relaxed),
            "client_cancels": state.client_cancels.load(Ordering::Relaxed),
            "inflight": inflight,
            "vision_cache": {
                "entries": vc.entries,
                "used_bytes": vc.used_bytes,
                "max_entries": vc.max_entries,
                "max_bytes": vc.max_bytes,
                "hits": vc.hits,
                "misses": vc.misses,
                "rewrites": vc.rewrites,
                "fast_raw_hits": vc.fast_raw_hits
            }
        }))
        .into_response();
    }
    let body = format!(
        "# TYPE xflare_gateway_requests_total counter\n\
         xflare_gateway_requests_total {}\n\
         # TYPE xflare_gateway_sticky_hits_total counter\n\
         xflare_gateway_sticky_hits_total {}\n\
         # TYPE xflare_gateway_sticky_misses_total counter\n\
         xflare_gateway_sticky_misses_total {}\n\
         # TYPE xflare_gateway_failovers_total counter\n\
         xflare_gateway_failovers_total {}\n\
         # TYPE xflare_gateway_client_cancels_total counter\n\
         xflare_gateway_client_cancels_total {}\n\
         # TYPE xflare_gateway_image_cache_entries gauge\n\
         xflare_gateway_image_cache_entries {}\n\
         # TYPE xflare_gateway_image_cache_hits_total counter\n\
         xflare_gateway_image_cache_hits_total {}\n\
         # TYPE xflare_gateway_image_cache_rewrites_total counter\n\
         xflare_gateway_image_cache_rewrites_total {}\n",
        state.router.total_requests.load(Ordering::Relaxed),
        state.router.sticky_hits.load(Ordering::Relaxed),
        state.router.sticky_misses.load(Ordering::Relaxed),
        state.router.failovers.load(Ordering::Relaxed),
        state.client_cancels.load(Ordering::Relaxed),
        vc.entries,
        vc.hits,
        vc.rewrites,
    );
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        body,
    )
        .into_response()
}

async fn handle_list_models(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
) -> Response {
    if let Err(r) = state.check_security(orig_uri.path(), &headers) {
        return r;
    }
    for b in state.router.backends() {
        if let Ok((status, _, body, handle)) =
            send_upstream_http1(&b.addr, Method::GET, "/v1/models", Bytes::new(), None).await
        {
            let raw = read_full_body(body).await.unwrap_or_default();
            handle.abort();
            if status.is_success() {
                if let Ok(mut parsed) = serde_json::from_slice::<Value>(&raw) {
                    if let Some(arr) = parsed.get_mut("data").and_then(Value::as_array_mut) {
                        if let Some(first_id) =
                            arr.first().and_then(|m| m.get("id")).and_then(Value::as_str)
                        {
                            *state.discovered_model.write().unwrap() = Some(first_id.to_string());
                        }
                        let mut existing: HashSet<String> = arr
                            .iter()
                            .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                            .collect();
                        for alias in &state.aliases {
                            if existing.insert(alias.clone()) {
                                arr.push(json!({
                                    "id": alias,
                                    "object": "model",
                                    "created": unix_secs(),
                                    "owned_by": "xflare-gateway"
                                }));
                            }
                        }
                    }
                    return Json(parsed).into_response();
                }
            }
        }
    }
    let mut data = Vec::new();
    if let Some(ref pm) = state.primary_model {
        data.push(json!({"id": pm, "object": "model", "created": unix_secs(), "owned_by": "xflare-gateway"}));
    }
    for alias in &state.aliases {
        data.push(json!({"id": alias, "object": "model", "created": unix_secs(), "owned_by": "xflare-gateway"}));
    }
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn handle_get_model(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
    Path(model): Path<String>,
) -> Response {
    if let Err(r) = state.check_security(orig_uri.path(), &headers) {
        return r;
    }
    Json(json!({
        "id": model,
        "object": "model",
        "created": unix_secs(),
        "owned_by": "xflare-gateway"
    }))
    .into_response()
}

async fn handle_chat_completions(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(r) = state.check_security(orig_uri.path(), &headers) {
        return r;
    }
    let mut payload: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"), "bad_json"),
    };

    // 1. Normalize third-party OpenAI Chat client quirks & canonicalize images in-place.
    normalize_openai_chat_request(&mut payload);
    let uri_to_rgb = state.vision.canonicalize_openai_payload(&mut payload);
    let tool_resolver = ToolNameResolver::from_openai_payload(&payload);

    let req_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if let Some(rewritten) = state.effective_upstream_model(&req_model) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".to_string(), json!(rewritten));
        }
    }
    let effective_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&req_model)
        .to_string();
    let is_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let profile = state.model_profile.resolve_for_model(&effective_model);

    let (pinned, hashes, session) = extract_routing_keys(&payload, &headers, &uri_to_rgb);
    let out_bytes = Bytes::from(serde_json::to_vec(&payload).unwrap_or_default());

    let (lease, status, _hdrs, up_body, conn_handle) = match send_with_failover(
        &state,
        Method::POST,
        "/v1/chat/completions",
        out_bytes,
        &pinned,
        &hashes,
        &session,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_GATEWAY, e, "upstream_unavailable"),
    };

    if !status.is_success() || !is_stream {
        let raw = match read_full_body(up_body).await {
            Ok(b) => b,
            Err(e) => {
                conn_handle.abort();
                state.router.release(&lease, false, None);
                return api_error(StatusCode::BAD_GATEWAY, e, "upstream_read_error");
            }
        };
        conn_handle.abort();
        state.router.release(&lease, status.is_success(), None);
        if status.is_success() {
            if let Ok(mut parsed) = serde_json::from_slice::<Value>(&raw) {
                normalize_non_stream_chat_response(&mut parsed, profile, Some(&tool_resolver));
                return (status, Json(parsed)).into_response();
            }
        }
        return (
            status,
            [(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
            raw,
        )
            .into_response();
    }

    // TRUE zero-buffer streaming with Double-Parse Guard & instant client-disconnect cancel!
    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let req_id = state.next_id("chat");
    let st_clone = Arc::clone(&state);
    tokio::spawn(async move {
        let mut proc = SseDeltaProcessor::with_tool_resolver(req_id, profile, tool_resolver);
        let mut body = up_body;
        let mut line_buf = Vec::<u8>::new();
        let mut completed_ok = false;

        'outer: loop {
            let next_frame = tokio::select! {
                biased;
                _ = tx.closed() => {
                    st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                    break 'outer;
                }
                f = body.frame() => f,
            };
            match next_frame {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        line_buf.extend_from_slice(data);
                        while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                            let line_bytes: Vec<u8> = line_buf.drain(..=nl).collect();
                            let line = String::from_utf8_lossy(&line_bytes);
                            let trimmed = line.trim();
                            if !trimmed.starts_with("data:") {
                                continue;
                            }
                            let payload_str = trimmed[5..].trim();
                            if payload_str.is_empty() {
                                continue;
                            }
                            if payload_str == "[DONE]" {
                                let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
                                completed_ok = true;
                                break 'outer;
                            }
                            if let Ok(parsed) = serde_json::from_str::<Value>(payload_str) {
                                for out_chunk in proc.process_chat_chunk(parsed) {
                                    let s = serde_json::to_string(&out_chunk).unwrap_or_default();
                                    if tx.send(Ok(SseEvent::default().data(s))).is_err() {
                                        st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                                        break 'outer;
                                    }
                                }
                            } else if tx.send(Ok(SseEvent::default().data(payload_str))).is_err() {
                                st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                                break 'outer;
                            }
                        }
                    }
                }
                Some(Err(_)) => break 'outer,
                None => {
                    for out_chunk in proc.flush_chat_eof() {
                        let s = serde_json::to_string(&out_chunk).unwrap_or_default();
                        if tx.send(Ok(SseEvent::default().data(s))).is_err() {
                            st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                            break 'outer;
                        }
                    }
                    completed_ok = true;
                    break 'outer;
                }
            }
        }
        drop(body);
        conn_handle.abort();
        st_clone.router.release(&lease, completed_ok, None);
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn handle_completions(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(r) = state.check_security(orig_uri.path(), &headers) {
        return r;
    }
    let mut payload: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"), "bad_json"),
    };
    let req_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if let Some(rewritten) = state.effective_upstream_model(&req_model) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".to_string(), json!(rewritten));
        }
    }
    let is_stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let empty_map = HashMap::new();
    let (pinned, hashes, session) = extract_routing_keys(&payload, &headers, &empty_map);
    let out_bytes = Bytes::from(serde_json::to_vec(&payload).unwrap_or_default());

    let (lease, status, _hdrs, up_body, conn_handle) = match send_with_failover(
        &state,
        Method::POST,
        "/v1/completions",
        out_bytes,
        &pinned,
        &hashes,
        &session,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_GATEWAY, e, "upstream_unavailable"),
    };

    if !status.is_success() || !is_stream {
        let raw = read_full_body(up_body).await.unwrap_or_default();
        conn_handle.abort();
        state.router.release(&lease, status.is_success(), None);
        return (
            status,
            [(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
            raw,
        )
            .into_response();
    }

    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let st_clone = Arc::clone(&state);
    tokio::spawn(async move {
        let mut body = up_body;
        let mut line_buf = Vec::<u8>::new();
        let mut ok = false;
        'outer: loop {
            let next_frame = tokio::select! {
                biased;
                _ = tx.closed() => {
                    st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                    break 'outer;
                }
                f = body.frame() => f,
            };
            match next_frame {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        line_buf.extend_from_slice(data);
                        while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                            let lb: Vec<u8> = line_buf.drain(..=nl).collect();
                            let line = String::from_utf8_lossy(&lb);
                            let trimmed = line.trim();
                            if let Some(rest) = trimmed.strip_prefix("data:") {
                                let d = rest.trim();
                                if d.is_empty() {
                                    continue;
                                }
                                if tx.send(Ok(SseEvent::default().data(d))).is_err() {
                                    st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                                    break 'outer;
                                }
                                if d == "[DONE]" {
                                    ok = true;
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
                Some(Err(_)) => break 'outer,
                None => {
                    ok = true;
                    break 'outer;
                }
            }
        }
        drop(body);
        conn_handle.abort();
        st_clone.router.release(&lease, ok, None);
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn handle_anthropic_messages(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(r) = state.check_security(orig_uri.path(), &headers) {
        return r;
    }
    let req_val: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                format!("invalid JSON: {e}"),
                "invalid_request_error",
            )
        }
    };
    let (mut oai_payload, uri_to_rgb, is_stream, req_model) =
        match anthropic_to_openai_chat(&req_val, &state.vision) {
            Ok(v) => v,
            Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
        };
    if let Some(rewritten) = state.effective_upstream_model(&req_model) {
        if let Some(obj) = oai_payload.as_object_mut() {
            obj.insert("model".to_string(), json!(rewritten));
        }
    }
    let effective_model = oai_payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&req_model)
        .to_string();
    let resp_model = if req_model.is_empty() {
        effective_model.clone()
    } else {
        req_model.clone()
    };
    let profile = state.model_profile.resolve_for_model(&effective_model);
    let tool_resolver = ToolNameResolver::from_openai_payload(&oai_payload);
    let (pinned, hashes, session) = extract_routing_keys(&oai_payload, &headers, &uri_to_rgb);
    let out_bytes = Bytes::from(serde_json::to_vec(&oai_payload).unwrap_or_default());

    let (lease, status, _hdrs, up_body, conn_handle) = match send_with_failover(
        &state,
        Method::POST,
        "/v1/chat/completions",
        out_bytes,
        &pinned,
        &hashes,
        &session,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_GATEWAY, e, "api_error"),
    };

    let msg_id = state.next_id("msg");
    if !status.is_success() || !is_stream {
        let raw = match read_full_body(up_body).await {
            Ok(b) => b,
            Err(e) => {
                conn_handle.abort();
                state.router.release(&lease, false, None);
                return anthropic_error(StatusCode::BAD_GATEWAY, e, "api_error");
            }
        };
        conn_handle.abort();
        state.router.release(&lease, status.is_success(), None);
        if !status.is_success() {
            return anthropic_error(
                status,
                String::from_utf8_lossy(&raw).into_owned(),
                "api_error",
            );
        }
        let mut parsed: Value = match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return anthropic_error(
                    StatusCode::BAD_GATEWAY,
                    format!("upstream non-JSON: {e}"),
                    "api_error",
                )
            }
        };
        normalize_non_stream_chat_response(&mut parsed, profile, Some(&tool_resolver));
        let anth_json = openai_chat_to_anthropic_json(&parsed, &resp_model, &msg_id);
        return (StatusCode::OK, Json(anth_json)).into_response();
    }

    // TRUE zero-buffer streaming for Anthropic `/v1/messages`!
    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let st_clone = Arc::clone(&state);
    tokio::spawn(async move {
        let mut proc = SseDeltaProcessor::with_tool_resolver(msg_id.clone(), profile, tool_resolver);
        let mut trans = AnthropicStreamTranslator::new(msg_id, resp_model);
        let mut body = up_body;
        let mut line_buf = Vec::<u8>::new();
        let mut ok = false;

        for (ev_name, ev_val) in trans.start_frames() {
            let s = serde_json::to_string(&ev_val).unwrap_or_default();
            if tx
                .send(Ok(SseEvent::default().event(ev_name).data(s)))
                .is_err()
            {
                drop(body);
                conn_handle.abort();
                st_clone.router.release(&lease, false, None);
                return;
            }
        }

        'outer: loop {
            let next_frame = tokio::select! {
                biased;
                _ = tx.closed() => {
                    st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                    break 'outer;
                }
                f = body.frame() => f,
            };
            match next_frame {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        line_buf.extend_from_slice(data);
                        while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                            let lb: Vec<u8> = line_buf.drain(..=nl).collect();
                            let line = String::from_utf8_lossy(&lb);
                            let trimmed = line.trim();
                            let Some(rest) = trimmed.strip_prefix("data:") else {
                                continue;
                            };
                            let payload_str = rest.trim();
                            if payload_str.is_empty() {
                                continue;
                            }
                            if payload_str == "[DONE]" {
                                ok = true;
                                break 'outer;
                            }
                            if let Ok(parsed) = serde_json::from_str::<Value>(payload_str) {
                                for nev in proc.process_normalized(parsed) {
                                    for (ev_name, ev_val) in trans.push_event(nev) {
                                        let s = serde_json::to_string(&ev_val).unwrap_or_default();
                                        if tx
                                            .send(Ok(SseEvent::default().event(ev_name).data(s)))
                                            .is_err()
                                        {
                                            st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Some(Err(_)) => break 'outer,
                None => {
                    ok = true;
                    break 'outer;
                }
            }
        }

        if ok {
            for nev in proc.flush_normalized_eof() {
                for (ev_name, ev_val) in trans.push_event(nev) {
                    let s = serde_json::to_string(&ev_val).unwrap_or_default();
                    let _ = tx.send(Ok(SseEvent::default().event(ev_name).data(s)));
                }
            }
            for (ev_name, ev_val) in trans.finish_frames() {
                let s = serde_json::to_string(&ev_val).unwrap_or_default();
                let _ = tx.send(Ok(SseEvent::default().event(ev_name).data(s)));
            }
        }
        drop(body);
        conn_handle.abort();
        st_clone.router.release(&lease, ok, None);
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn handle_responses(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(r) = state.check_security(orig_uri.path(), &headers) {
        return r;
    }
    let req_val: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"), "bad_json"),
    };
    let (mut oai_payload, uri_to_rgb, is_stream, req_model) =
        match responses_to_openai_chat(&req_val, &state.vision) {
            Ok(v) => v,
            Err(e) => return api_error(StatusCode::BAD_REQUEST, e, "invalid_request"),
        };
    if let Some(rewritten) = state.effective_upstream_model(&req_model) {
        if let Some(obj) = oai_payload.as_object_mut() {
            obj.insert("model".to_string(), json!(rewritten));
        }
    }
    let effective_model = oai_payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&req_model)
        .to_string();
    let resp_model = if req_model.is_empty() {
        effective_model.clone()
    } else {
        req_model.clone()
    };
    let profile = state.model_profile.resolve_for_model(&effective_model);
    let tool_resolver = ToolNameResolver::from_openai_payload(&oai_payload);
    let (pinned, hashes, session) = extract_routing_keys(&req_val, &headers, &uri_to_rgb);
    let out_bytes = Bytes::from(serde_json::to_vec(&oai_payload).unwrap_or_default());

    let (lease, status, _hdrs, up_body, conn_handle) = match send_with_failover(
        &state,
        Method::POST,
        "/v1/chat/completions",
        out_bytes,
        &pinned,
        &hashes,
        &session,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_GATEWAY, e, "upstream_unavailable"),
    };

    let resp_id = state.next_id("resp");
    let created_at = unix_secs();

    if !status.is_success() || !is_stream {
        let raw = match read_full_body(up_body).await {
            Ok(b) => b,
            Err(e) => {
                conn_handle.abort();
                state.router.release(&lease, false, None);
                return api_error(StatusCode::BAD_GATEWAY, e, "upstream_read_error");
            }
        };
        conn_handle.abort();
        state
            .router
            .release(&lease, status.is_success(), Some(&resp_id));
        if !status.is_success() {
            return (
                status,
                [(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
                raw,
            )
                .into_response();
        }
        let mut parsed: Value = match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("upstream non-JSON: {e}"),
                    "bad_upstream",
                )
            }
        };
        normalize_non_stream_chat_response(&mut parsed, profile, Some(&tool_resolver));
        let resp_json = openai_chat_to_responses_json(&parsed, &resp_model, &resp_id, created_at);
        return (StatusCode::OK, Json(resp_json)).into_response();
    }

    // TRUE zero-buffer streaming for OpenAI `/v1/responses`!
    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let st_clone = Arc::clone(&state);
    tokio::spawn(async move {
        let mut proc = SseDeltaProcessor::with_tool_resolver(resp_id.clone(), profile, tool_resolver);
        let mut trans = ResponsesStreamTranslator::new(resp_id.clone(), resp_model, created_at);
        let mut body = up_body;
        let mut line_buf = Vec::<u8>::new();
        let mut ok = false;

        for (ev_name, ev_val) in trans.start_frames() {
            let s = serde_json::to_string(&ev_val).unwrap_or_default();
            if tx
                .send(Ok(SseEvent::default().event(ev_name).data(s)))
                .is_err()
            {
                drop(body);
                conn_handle.abort();
                st_clone.router.release(&lease, false, None);
                return;
            }
        }

        'outer: loop {
            let next_frame = tokio::select! {
                biased;
                _ = tx.closed() => {
                    st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                    break 'outer;
                }
                f = body.frame() => f,
            };
            match next_frame {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        line_buf.extend_from_slice(data);
                        while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                            let lb: Vec<u8> = line_buf.drain(..=nl).collect();
                            let line = String::from_utf8_lossy(&lb);
                            let trimmed = line.trim();
                            let Some(rest) = trimmed.strip_prefix("data:") else {
                                continue;
                            };
                            let payload_str = rest.trim();
                            if payload_str.is_empty() {
                                continue;
                            }
                            if payload_str == "[DONE]" {
                                ok = true;
                                break 'outer;
                            }
                            if let Ok(parsed) = serde_json::from_str::<Value>(payload_str) {
                                for nev in proc.process_normalized(parsed) {
                                    for (ev_name, ev_val) in trans.push_event(nev) {
                                        let s = serde_json::to_string(&ev_val).unwrap_or_default();
                                        if tx
                                            .send(Ok(SseEvent::default().event(ev_name).data(s)))
                                            .is_err()
                                        {
                                            st_clone.client_cancels.fetch_add(1, Ordering::Relaxed);
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Some(Err(_)) => break 'outer,
                None => {
                    ok = true;
                    break 'outer;
                }
            }
        }

        if ok {
            for nev in proc.flush_normalized_eof() {
                for (ev_name, ev_val) in trans.push_event(nev) {
                    let s = serde_json::to_string(&ev_val).unwrap_or_default();
                    let _ = tx.send(Ok(SseEvent::default().event(ev_name).data(s)));
                }
            }
            for (ev_name, ev_val) in trans.finish_frames() {
                let s = serde_json::to_string(&ev_val).unwrap_or_default();
                let _ = tx.send(Ok(SseEvent::default().event(ev_name).data(s)));
            }
            let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
        }
        drop(body);
        conn_handle.abort();
        st_clone.router.release(&lease, ok, Some(&resp_id));
    });

    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn handle_fallback(
    State(state): State<Arc<GatewayState>>,
    OriginalUri(orig_uri): OriginalUri,
    headers: HeaderMap,
) -> Response {
    if let Err(reason) = validate_cl_te_headers(&headers) {
        return api_error(StatusCode::BAD_REQUEST, reason, "invalid_framing");
    }
    let path = orig_uri.path();
    if path.starts_with("/v1") && normalize_v1_path(path).is_none() {
        return api_error(StatusCode::NOT_FOUND, "invalid /v1 path", "invalid_path");
    }
    // Check pinned response lookup `/v1/responses/<id>` if someone probes it
    if let Some(rest) = path.strip_prefix("/v1/responses/") {
        let rid = rest.split('/').next().unwrap_or("");
        if let Some(addr) = state.router.lookup_response_backend(rid) {
            return Json(json!({"id": rid, "backend": addr, "status": "completed"})).into_response();
        }
    }
    api_error(
        StatusCode::NOT_FOUND,
        format!("endpoint not found: {path}"),
        "not_found",
    )
}

#[tokio::main]
async fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[xflare-gateway] argument error: {e}");
            std::process::exit(2);
        }
    };

    let state = Arc::new(GatewayState {
        router: Arc::new(PrefixStickyRouter::new(
            cfg.backends.clone(),
            cfg.max_inflight,
            cfg.max_skew,
        )),
        vision: Arc::new(CanonicalImageLru::new(
            cfg.image_cache_max,
            cfg.image_cache_mib.saturating_mul(1024 * 1024),
        )),
        auth: Arc::new(ApiKeyAuthorizer::new(
            cfg.api_key,
            cfg.api_key_file,
            cfg.keys_file,
        )),
        primary_model: cfg.primary_model,
        discovered_model: RwLock::new(None),
        aliases: cfg.aliases.into_iter().collect(),
        model_profile: cfg.model_profile,
        req_seq: AtomicU64::new(0),
        upstream_errors: AtomicU64::new(0),
        client_cancels: AtomicU64::new(0),
    });

    let app = Router::new()
        .route("/health", get(handle_health))
        .route("/healthz", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_list_models))
        .route("/v1/models/{*model}", get(handle_get_model))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/v1/responses", post(handle_responses))
        .fallback(any(handle_fallback))
        .layer(DefaultBodyLimit::max(cfg.max_body_mib.saturating_mul(1024 * 1024)))
        .with_state(Arc::clone(&state));

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[xflare-gateway] failed to bind {bind_addr}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "[xflare-gateway] v{} listening on http://{} -> backends={:?} (image_cache={}MiB/{} entries, auth={})",
        env!("CARGO_PKG_VERSION"),
        bind_addr,
        cfg.backends,
        cfg.image_cache_mib,
        cfg.image_cache_max,
        state.auth.is_enabled(),
    );

    let nd_listener = NoDelayListener { inner: listener };
    let shutdown = async {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                sig.recv().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate => {},
        }
        eprintln!("[xflare-gateway] graceful shutdown signal received");
    };

    if let Err(e) = axum::serve(nd_listener, app)
        .with_graceful_shutdown(shutdown)
        .await
    {
        eprintln!("[xflare-gateway] server error: {e}");
        std::process::exit(1);
    }
}


#[cfg(test)]
mod chat_norm_tests {
    use super::*;

    #[test]
    fn normalizes_developer_role_missing_tool_call_id_text_arrays_and_stream_usage() {
        let mut req = json!({
            "model": "DeepSeek-V4.1-Flash",
            "stream": true,
            "tool_choice": {"type": "function", "name": "read_file"},
            "messages": [
                {"role": "developer", "content": "Be strict."},
                {"role": "user", "content": "Read a.py"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                        {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "content": [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}]},
                {"role": "tool", "tool_call_id": "", "content": {"ok": true}}
            ]
        });
        normalize_openai_chat_request(&mut req);
        assert_eq!(req["stream_options"]["include_usage"], true);
        assert_eq!(
            req["tool_choice"],
            json!({"type": "function", "function": {"name": "read_file"}})
        );
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[3]["tool_call_id"], "call_a");
        assert_eq!(msgs[3]["content"], "line 1\nline 2");
        assert_eq!(msgs[4]["tool_call_id"], "call_b");
        assert_eq!(msgs[4]["content"], "{\"ok\":true}");
    }
}
