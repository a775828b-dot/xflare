// SPDX-License-Identifier: Apache-2.0
//! Gateway security controls:
//! - Multi-pass URL path traversal normalization (`normalize_v1_path`)
//! - RFC 9112 `Content-Length` / `Transfer-Encoding` smuggling rejection (`validate_cl_te_headers`)
//! - Fail-closed constant-time API key authorizer with master key + `proxy-keys.json` expiry & quota

use axum::http::{header, HeaderMap, StatusCode};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Decode percent-encoded octets (one pass). Invalid `%XX` sequences are left literal.
fn percent_decode_once(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// URL-decode (up to 3 passes), reject traversal / backslash / control chars, and normalize `/v1/...`.
pub fn normalize_v1_path(raw_path: &str) -> Option<String> {
    if raw_path.is_empty() {
        return None;
    }
    let mut cur = raw_path.to_string();
    let mut stabilized = false;
    for _ in 0..3 {
        let nxt = percent_decode_once(&cur);
        if nxt == cur {
            stabilized = true;
            break;
        }
        cur = nxt;
    }
    if !stabilized && percent_decode_once(&cur) != cur {
        return None;
    }
    if cur.contains('\\') || cur.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return None;
    }
    for seg in cur.split('/') {
        if seg == "." || seg == ".." {
            return None;
        }
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in cur.split('/') {
        if !seg.is_empty() {
            parts.push(seg);
        }
    }
    let norm = if parts.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", parts.join("/"))
    };
    if !norm.starts_with("/v1/") {
        return None;
    }
    Some(norm)
}

/// RFC 9112 smuggling guard:
/// - Rejects requests carrying BOTH `Content-Length` and `Transfer-Encoding`
/// - Rejects multiple conflicting or non-ASCII-digit `Content-Length` values
/// - Rejects any `Transfer-Encoding` token other than `chunked`
pub fn validate_cl_te_headers(headers: &HeaderMap) -> Result<(), &'static str> {
    let cl_vals: Vec<&str> = headers
        .get_all(header::CONTENT_LENGTH)
        .iter()
        .map(|v| v.to_str().unwrap_or("\u{FFFD}"))
        .collect();
    let te_vals: Vec<&str> = headers
        .get_all(header::TRANSFER_ENCODING)
        .iter()
        .map(|v| v.to_str().unwrap_or("\u{FFFD}"))
        .collect();

    if !cl_vals.is_empty() && !te_vals.is_empty() {
        return Err("conflicting Content-Length and Transfer-Encoding headers (CL.TE rejected)");
    }

    if !te_vals.is_empty() {
        let mut tokens: Vec<String> = Vec::new();
        for raw in te_vals {
            for part in raw.split(',') {
                let t = part.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    tokens.push(t);
                }
            }
        }
        if tokens.len() != 1 || tokens[0] != "chunked" {
            return Err("unsupported Transfer-Encoding header");
        }
        return Ok(());
    }

    if !cl_vals.is_empty() {
        let mut parsed: Option<&str> = None;
        for raw in cl_vals {
            for part in raw.split(',') {
                let t = part.trim();
                if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
                    return Err("invalid Content-Length header");
                }
                if let Some(prev) = parsed {
                    if prev != t {
                        return Err("conflicting multiple Content-Length headers");
                    }
                } else {
                    parsed = Some(t);
                }
            }
        }
        if parsed.is_none() {
            return Err("empty Content-Length header");
        }
    }

    Ok(())
}

/// Constant-time byte comparison to prevent API-key timing leaks.
#[inline]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Clone, Debug, Deserialize)]
struct KeyEntryFile {
    #[serde(default)]
    keys: Vec<KeyEntry>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct KeyEntry {
    pub id: String,
    pub key: String,
    #[serde(default)]
    pub expires_at: u64,
    #[serde(default)]
    pub max_requests: u64,
}

#[derive(Clone, Debug)]
pub struct AuthSuccess {
    #[allow(dead_code)]
    pub key_id: String,
}

#[derive(Debug)]
struct AuthorizerInner {
    request_counts: HashMap<String, u64>,
}

/// Fail-closed API key authorizer supporting:
/// - Inline master key (`--api-key`)
/// - Master key file (`--api-key-file`, hot-reloaded on read)
/// - Sub-key JSON file (`--keys-file`, `proxy-keys.json` format with `expires_at` + `max_requests`)
pub struct ApiKeyAuthorizer {
    inline_master_key: Option<String>,
    master_key_file: Option<PathBuf>,
    keys_file: Option<PathBuf>,
    inner: Mutex<AuthorizerInner>,
}

impl ApiKeyAuthorizer {
    pub fn new(
        inline_master_key: Option<String>,
        master_key_file: Option<PathBuf>,
        keys_file: Option<PathBuf>,
    ) -> Self {
        let inline = inline_master_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            inline_master_key: inline,
            master_key_file,
            keys_file,
            inner: Mutex::new(AuthorizerInner {
                request_counts: HashMap::new(),
            }),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.inline_master_key.is_some()
            || self.master_key_file.is_some()
            || self.keys_file.is_some()
    }

    fn collect_entries(&self) -> Vec<KeyEntry> {
        let mut out = Vec::new();
        if let Some(ref k) = self.inline_master_key {
            out.push(KeyEntry {
                id: "master".to_string(),
                key: k.clone(),
                expires_at: 0,
                max_requests: 0,
            });
        }
        if let Some(ref p) = self.master_key_file {
            if let Ok(raw) = std::fs::read_to_string(p) {
                let k = raw.trim();
                if !k.is_empty() {
                    out.push(KeyEntry {
                        id: "master-file".to_string(),
                        key: k.to_string(),
                        expires_at: 0,
                        max_requests: 0,
                    });
                }
            }
        }
        if let Some(ref p) = self.keys_file {
            if let Ok(raw) = std::fs::read_to_string(p) {
                if let Ok(parsed) = serde_json::from_str::<KeyEntryFile>(&raw) {
                    out.extend(parsed.keys);
                }
            }
        }
        out
    }

    pub fn extract_token(headers: &HeaderMap) -> Option<&str> {
        if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
            let trimmed = auth.trim();
            if let Some(tok) = trimmed
                .strip_prefix("Bearer ")
                .or_else(|| trimmed.strip_prefix("bearer "))
                .or_else(|| trimmed.strip_prefix("BEARER "))
            {
                let tok = tok.trim();
                if !tok.is_empty() {
                    return Some(tok);
                }
            }
        }
        if let Some(xkey) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
            let tok = xkey.trim();
            if !tok.is_empty() {
                return Some(tok);
            }
        }
        None
    }

    pub fn authorize(&self, headers: &HeaderMap) -> Result<AuthSuccess, (StatusCode, &'static str)> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.authorize_at(headers, now)
    }

    pub fn authorize_at(
        &self,
        headers: &HeaderMap,
        now_unix_s: u64,
    ) -> Result<AuthSuccess, (StatusCode, &'static str)> {
        if !self.is_enabled() {
            return Ok(AuthSuccess {
                key_id: "anonymous".to_string(),
            });
        }
        let Some(token) = Self::extract_token(headers) else {
            return Err((StatusCode::UNAUTHORIZED, "missing API key"));
        };
        let entries = self.collect_entries();
        if entries.is_empty() {
            return Err((StatusCode::UNAUTHORIZED, "API key store unavailable"));
        }
        let mut matched: Option<KeyEntry> = None;
        for entry in entries {
            if ct_eq(token.as_bytes(), entry.key.as_bytes()) {
                matched = Some(entry);
            }
        }
        let Some(entry) = matched else {
            return Err((StatusCode::UNAUTHORIZED, "invalid API key"));
        };
        if entry.expires_at > 0 && now_unix_s >= entry.expires_at {
            return Err((StatusCode::UNAUTHORIZED, "API key expired"));
        }
        let mut guard = self.inner.lock().unwrap();
        let count = guard.request_counts.entry(entry.id.clone()).or_insert(0);
        if entry.max_requests > 0 && *count >= entry.max_requests {
            return Err((StatusCode::PAYMENT_REQUIRED, "API key request quota exceeded"));
        }
        *count += 1;
        Ok(AuthSuccess { key_id: entry.id })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn normalize_v1_path_blocks_traversal_and_control_chars() {
        assert_eq!(
            normalize_v1_path("/v1/chat/completions"),
            Some("/v1/chat/completions".to_string())
        );
        assert_eq!(
            normalize_v1_path("/v1//responses/resp_123"),
            Some("/v1/responses/resp_123".to_string())
        );
        assert_eq!(normalize_v1_path("/v1/../etc/passwd"), None);
        assert_eq!(normalize_v1_path("/v1/%2e%2e/secret"), None);
        assert_eq!(normalize_v1_path("/v1/%252e%252e/secret"), None);
        assert_eq!(normalize_v1_path("/v1/chat\\completions"), None);
        assert_eq!(normalize_v1_path("/v1/chat\ncompletions"), None);
        assert_eq!(normalize_v1_path("/admin/keys"), None);
    }

    #[test]
    fn validate_cl_te_rejects_smuggling_variants() {
        let mut h = HeaderMap::new();
        h.insert(header::CONTENT_LENGTH, HeaderValue::from_static("42"));
        assert!(validate_cl_te_headers(&h).is_ok());

        h.insert(header::TRANSFER_ENCODING, HeaderValue::from_static("chunked"));
        assert!(validate_cl_te_headers(&h).is_err());

        let mut h2 = HeaderMap::new();
        h2.append(header::CONTENT_LENGTH, HeaderValue::from_static("10"));
        h2.append(header::CONTENT_LENGTH, HeaderValue::from_static("20"));
        assert!(validate_cl_te_headers(&h2).is_err());

        let mut h3 = HeaderMap::new();
        h3.insert(header::CONTENT_LENGTH, HeaderValue::from_static("10abc"));
        assert!(validate_cl_te_headers(&h3).is_err());

        let mut h4 = HeaderMap::new();
        h4.insert(header::TRANSFER_ENCODING, HeaderValue::from_static("gzip, chunked"));
        assert!(validate_cl_te_headers(&h4).is_err());

        let mut h5 = HeaderMap::new();
        h5.insert(header::TRANSFER_ENCODING, HeaderValue::from_static("chunked"));
        assert!(validate_cl_te_headers(&h5).is_ok());
    }

    #[test]
    fn authorizer_enforces_expiry_and_quota() {
        let tmp = std::env::temp_dir().join(format!(
            "xflare_gw_keys_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"version":1,"keys":[
                {"id":"k_exp","key":"xfk_expired","expires_at":1000,"max_requests":0},
                {"id":"k_lim","key":"xfk_limited","expires_at":0,"max_requests":2}
            ]}"#,
        )
        .unwrap();

        let auth = ApiKeyAuthorizer::new(Some("xfk_master".to_string()), None, Some(tmp.clone()));
        let empty = HeaderMap::new();
        assert_eq!(auth.authorize_at(&empty, 2000).unwrap_err().0, StatusCode::UNAUTHORIZED);

        let mut hm = HeaderMap::new();
        hm.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer xfk_master"));
        assert_eq!(auth.authorize_at(&hm, 2000).unwrap().key_id, "master");

        let mut he = HeaderMap::new();
        he.insert("x-api-key", HeaderValue::from_static("xfk_expired"));
        assert_eq!(auth.authorize_at(&he, 2000).unwrap_err().0, StatusCode::UNAUTHORIZED);

        let mut hl = HeaderMap::new();
        hl.insert("x-api-key", HeaderValue::from_static("xfk_limited"));
        assert!(auth.authorize_at(&hl, 2000).is_ok());
        assert!(auth.authorize_at(&hl, 2000).is_ok());
        assert_eq!(auth.authorize_at(&hl, 2000).unwrap_err().0, StatusCode::PAYMENT_REQUIRED);

        let _ = std::fs::remove_file(&tmp);
    }
}
