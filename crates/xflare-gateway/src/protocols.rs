// SPDX-License-Identifier: Apache-2.0
//! Protocol translators for:
//! 1. Anthropic Messages (`/v1/messages`) — request + **TRUE zero-buffer SSE streaming** + non-stream JSON
//! 2. OpenAI Responses (`/v1/responses`) — request + **TRUE zero-buffer SSE streaming** + non-stream JSON
//!
//! All inbound images across OpenAI Chat, Anthropic `image.source`, and Responses `input_image`
//! pass through the shared `CanonicalImageLru` so PNG re-encoding (`lvl=1 -> lvl=9`) produces
//! byte-for-byte identical Data-URIs for 100% backend prefix KV cache hits!

use crate::stream::{NormalizedChunkEvent, UsageSummary};
use crate::vision_cache::CanonicalImageLru;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

/// Strip trailing context-window tag like `[512k]` or `[1m]` from a model name.
pub fn strip_ctx_suffix(name: &str) -> &str {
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

/// Normalize Responses-style flat `tool_choice` into OpenAI Chat Completions format:
/// - `{"type": "auto"|"none"|"required"}` -> `"auto"|"none"|"required"`
/// - `{"type": "function", "name": "foo"}` -> `{"type": "function", "function": {"name": "foo"}}`
pub fn normalize_responses_tool_choice(tc: &Value) -> Value {
    let Some(obj) = tc.as_object() else { return tc.clone(); };
    match obj.get("type").and_then(Value::as_str) {
        Some(mode @ ("auto" | "none" | "required")) => json!(mode),
        Some("function") if obj.get("function").is_none() => {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                json!({"type": "function", "function": {"name": name}})
            } else {
                tc.clone()
            }
        }
        _ => tc.clone(),
    }
}

fn translate_responses_tool_choice(tc: &Value, resolver: &ToolNameResolver) -> Value {
    let norm = normalize_responses_tool_choice(tc);
    if let Some(obj) = norm.as_object() {
        if obj.get("type").and_then(Value::as_str) == Some("function") {
            if let Some(name) = obj.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
                return json!({"type": "function", "function": {"name": resolver.resolve_declared(name)}});
            }
        }
    }
    norm
}

/// Normalize third-party OpenAI `/v1/chat/completions` client quirks in-place without
/// altering valid multimodal or structured requests:
/// - Strip trailing `[512k]` / `[1m]` model context-window tags
/// - Rewrite `role: "developer"` -> `"system"`
/// - Backfill missing/empty `tool_call_id` on `role: "tool"` from preceding `assistant.tool_calls`
/// - Flatten pure-text `role: "tool"` content arrays / JSON objects into strings (preserving images!)
/// - Normalize `content: null` -> `""` on `assistant` messages carrying `tool_calls`
/// - Normalize flat `tool_choice` objects & ensure `stream_options.include_usage = true`
pub fn normalize_openai_chat_request(payload: &mut Value) {
    let Some(obj) = payload.as_object_mut() else { return; };
    if let Some(model) = obj.get("model").and_then(Value::as_str).map(str::to_string) {
        let clean = strip_ctx_suffix(model.trim()).to_string();
        if clean != model {
            obj.insert("model".to_string(), json!(clean));
        }
    }
    if obj.get("stream").and_then(Value::as_bool) == Some(true) {
        let opts = obj.entry("stream_options".to_string()).or_insert_with(|| Value::Object(Map::new()));
        if !opts.is_object() { *opts = Value::Object(Map::new()); }
        if let Some(o) = opts.as_object_mut() { o.insert("include_usage".to_string(), json!(true)); }
    }
    if let Some(tc) = obj.get("tool_choice").cloned() {
        let norm = normalize_responses_tool_choice(&tc);
        if norm != tc { obj.insert("tool_choice".to_string(), norm); }
    }
    let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) else { return; };
    let mut last_call_ids: Vec<String> = Vec::new();
    let mut tool_idx: usize = 0;
    for msg in msgs.iter_mut() {
        let Some(m) = msg.as_object_mut() else { continue; };
        let role = m.get("role").and_then(Value::as_str).unwrap_or("").to_string();
        if role == "developer" {
            m.insert("role".to_string(), json!("system"));
            last_call_ids.clear();
            tool_idx = 0;
        } else if role == "assistant" {
            last_call_ids.clear();
            tool_idx = 0;
            let has_tc = m.get("tool_calls").and_then(Value::as_array).is_some_and(|a| !a.is_empty());
            if has_tc && matches!(m.get("content"), None | Some(Value::Null)) {
                m.insert("content".to_string(), json!(""));
            }
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        last_call_ids.push(id.to_string());
                    }
                }
            }
        } else if role == "tool" {
            let missing_id = m.get("tool_call_id").and_then(Value::as_str).map(str::trim).map_or(true, str::is_empty);
            if missing_id {
                if let Some(inferred) = last_call_ids.get(tool_idx) {
                    m.insert("tool_call_id".to_string(), json!(inferred));
                }
            }
            tool_idx += 1;
            if let Some(c) = m.get("content") {
                match c {
                    Value::Array(parts) => {
                        let all_plain_text = !parts.is_empty() && parts.iter().all(|p| {
                            p.is_string() || (matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text" | "output_text")) && p.get("text").and_then(Value::as_str).is_some())
                        });
                        if all_plain_text {
                            let joined: Vec<&str> = parts.iter().filter_map(|p| p.as_str().or_else(|| p.get("text").and_then(Value::as_str))).collect();
                            m.insert("content".to_string(), json!(joined.join("\n")));
                        }
                    }
                    Value::Object(_) => {
                        let s = serde_json::to_string(c).unwrap_or_default();
                        m.insert("content".to_string(), json!(s));
                    }
                    Value::Null => { m.insert("content".to_string(), json!("")); }
                    _ => {}
                }
            }
        } else {
            last_call_ids.clear();
            tool_idx = 0;
        }
    }
}

/// Unambiguous bidirectional MCP / namespaced tool-name canonicalizer (superset of PR #7 + v0.9.0).
#[derive(Clone, Debug, Default)]
pub struct ToolNameResolver {
    exact_names: HashSet<String>,
    strong_aliases: HashMap<String, Option<String>>,
    bare_aliases: HashMap<String, Option<String>>,
    lower_strong_aliases: HashMap<String, Option<String>>,
    lower_bare_aliases: HashMap<String, Option<String>>,
}

impl ToolNameResolver {
    fn insert_alias(map: &mut HashMap<String, Option<String>>, alias: String, declared: &str) {
        if alias.is_empty() || alias == declared { return; }
        match map.get_mut(&alias) {
            None => { map.insert(alias, Some(declared.to_string())); }
            Some(slot) if slot.as_deref() != Some(declared) => { *slot = None; }
            _ => {}
        }
    }
    fn insert_lower_alias(map: &mut HashMap<String, Option<String>>, alias: &str, declared: &str) {
        if alias.is_empty() { return; }
        let key = alias.to_ascii_lowercase();
        match map.get_mut(&key) {
            None => { map.insert(key, Some(declared.to_string())); }
            Some(slot) if slot.as_deref() != Some(declared) => { *slot = None; }
            _ => {}
        }
    }
    fn extract_tool_name(tool: &Value) -> Option<&str> {
        let obj = tool.as_object()?;
        obj.get("function").and_then(|f| f.get("name"))
            .or_else(|| obj.get("name"))
            .and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
    }
    pub fn from_request(req: &Value) -> Self {
        let Some(tools) = req.get("tools").and_then(Value::as_array) else { return Self::default(); };
        let names: Vec<String> = tools.iter().filter_map(|t| Self::extract_tool_name(t).map(str::to_string)).collect();
        Self::from_names(&names)
    }
    #[allow(dead_code)]
    pub fn from_openai_payload(payload: &Value) -> Self { Self::from_request(payload) }
    pub fn from_names(names: &[String]) -> Self {
        let mut r = Self::default();
        for n in names {
            let t = n.trim();
            if !t.is_empty() { r.exact_names.insert(t.to_string()); }
        }
        let snap: Vec<String> = r.exact_names.iter().cloned().collect();
        for name in &snap {
            let (mut s_seen, mut b_seen) = (HashSet::new(), HashSet::new());
            let mut add_s = |c: String| {
                if !c.is_empty() && s_seen.insert(c.clone()) {
                    Self::insert_alias(&mut r.strong_aliases, c.clone(), name);
                    Self::insert_lower_alias(&mut r.lower_strong_aliases, &c, name);
                }
            };
            let mut add_b = |c: String| {
                if !c.is_empty() && b_seen.insert(c.clone()) {
                    Self::insert_alias(&mut r.bare_aliases, c.clone(), name);
                    Self::insert_lower_alias(&mut r.lower_bare_aliases, &c, name);
                }
            };
            add_s(name.clone());
            add_s(name.replace('.', "_"));
            add_s(name.replace('.', "__"));
            add_s(name.replace('-', "_"));
            add_s(name.replace('_', "-"));
            if let Some(rest) = name.strip_prefix("mcp__") {
                if let Some((srv, tp)) = rest.split_once("__") {
                    if !srv.is_empty() && !tp.is_empty() {
                        for sv in [srv.to_string(), srv.replace('-', "_"), srv.replace('_', "-")] {
                            for tv in [tp.to_string(), tp.replace('-', "_"), tp.replace('_', "-")] {
                                add_s(format!("mcp__{sv}__{tv}"));
                                add_s(format!("{sv}.{tv}"));
                                add_s(format!("{sv}_{tv}"));
                                add_s(format!("{sv}:{tv}"));
                                add_s(format!("{sv}/{tv}"));
                            }
                        }
                        for tv in [tp.to_string(), tp.replace('-', "_"), tp.replace('_', "-")] { add_b(tv); }
                    }
                }
            }
            for sep in ['.', '/', ':'] {
                if let Some((ns, tail)) = name.rsplit_once(sep) {
                    if !ns.is_empty() && !tail.is_empty() {
                        for sv in [ns.to_string(), ns.replace('-', "_"), ns.replace('_', "-")] {
                            for tv in [tail.to_string(), tail.replace('-', "_"), tail.replace('_', "-")] {
                                add_s(format!("mcp__{sv}__{tv}"));
                                add_s(format!("{sv}.{tv}"));
                                add_s(format!("{sv}_{tv}"));
                            }
                        }
                        for tv in [tail.to_string(), tail.replace('-', "_"), tail.replace('_', "-")] { add_b(tv); }
                    }
                }
            }
        }
        r
    }
    pub fn is_empty(&self) -> bool { self.exact_names.is_empty() }
    pub fn resolve<'a>(&'a self, emitted: &str) -> Option<&'a str> {
        let trimmed = emitted.trim();
        if self.exact_names.is_empty() || trimmed.is_empty() || self.exact_names.contains(trimmed) { return None; }
        let stripped = trimmed.strip_prefix("functions.").or_else(|| trimmed.strip_prefix("multi_tool_use.")).unwrap_or(trimmed);
        if let Some(exact) = self.exact_names.get(stripped) { return Some(exact.as_str()); }
        let s_cands = [trimmed.to_string(), stripped.to_string(), stripped.replace('-', "_"), stripped.replace('_', "-"), stripped.replace('.', "_"), stripped.replace('.', "__")];
        for c in &s_cands { if let Some(Some(d)) = self.strong_aliases.get(c) { return Some(d.as_str()); } }
        for c in &s_cands { if let Some(Some(d)) = self.lower_strong_aliases.get(&c.to_ascii_lowercase()) { return Some(d.as_str()); } }
        let b_cands = [stripped.to_string(), stripped.replace('-', "_"), stripped.replace('_', "-")];
        for c in &b_cands { if let Some(Some(d)) = self.bare_aliases.get(c) { return Some(d.as_str()); } }
        for c in &b_cands { if let Some(Some(d)) = self.lower_bare_aliases.get(&c.to_ascii_lowercase()) { return Some(d.as_str()); } }
        None
    }
    pub fn resolve_declared(&self, raw: &str) -> String {
        let t = raw.trim();
        self.resolve(t).map(str::to_string).unwrap_or_else(|| t.to_string())
    }
    pub fn rewrite_tool_calls_array(&self, tcs: &mut [Value]) {
        if self.is_empty() { return; }
        for tc in tcs.iter_mut() {
            if let Some(f) = tc.get_mut("function").and_then(Value::as_object_mut) {
                if let Some(name) = f.get("name").and_then(Value::as_str).map(str::to_string) {
                    if let Some(res) = self.resolve(&name) { f.insert("name".to_string(), json!(res)); }
                }
            }
        }
    }
    pub fn resolve_responses_call(&self, raw: &str) -> (Option<String>, String) {
        let trimmed = raw.trim();
        let mapped = self.resolve_declared(trimmed);
        for cand in [mapped.as_str(), trimmed] {
            if let Some(rest) = cand.strip_prefix("mcp__") {
                if let Some((srv, tool)) = rest.split_once("__") {
                    if !srv.is_empty() && !tool.is_empty() {
                        return (Some(format!("mcp__{}", srv.replace('-', "_"))), tool.to_string());
                    }
                }
            }
            if let Some((ns, tool)) = cand.split_once('.') {
                if !ns.is_empty() && !tool.is_empty() {
                    let pfx = if matches!(ns, "functions"|"multi_tool_use"|"codex_app"|"tool_search"|"image_gen"|"web") { "" } else { "mcp__" };
                    return (Some(format!("{pfx}{}", ns.replace('-', "_"))), tool.to_string());
                }
            }
        }
        (None, mapped)
    }
    #[allow(dead_code)]
    pub fn rewrite_chat_response(&self, resp: &mut Value) {
        if self.is_empty() { return; }
        if let Some(choices) = resp.get_mut("choices").and_then(Value::as_array_mut) {
            for ch in choices {
                if let Some(tcs) = ch.get_mut("message").and_then(|m| m.get_mut("tool_calls")).and_then(Value::as_array_mut) {
                    self.rewrite_tool_calls_array(tcs);
                }
            }
        }
    }
    pub fn rewrite_chat_chunk(&self, chunk: &mut Value) {
        if self.is_empty() { return; }
        if let Some(choices) = chunk.get_mut("choices").and_then(Value::as_array_mut) {
            for ch in choices {
                if let Some(tcs) = ch.get_mut("delta").and_then(|d| d.get_mut("tool_calls")).and_then(Value::as_array_mut) {
                    self.rewrite_tool_calls_array(tcs);
                }
            }
        }
    }
}

/// Translate Anthropic `/v1/messages` request JSON into OpenAI `/v1/chat/completions` JSON.
/// Returns `(openai_payload, uri_to_rgb_map, client_wants_stream, requested_model)`.
pub fn anthropic_to_openai_chat(
    req: &Value,
    vision: &CanonicalImageLru,
) -> Result<(Value, HashMap<String, String>, bool, String), String> {
    let Some(obj) = req.as_object() else {
        return Err("request body must be a JSON object".to_string());
    };
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut uri_to_rgb = HashMap::new();
    let mut oai_msgs: Vec<Value> = Vec::new();

    // 1. Optional top-level `system` (string or array of text blocks)
    if let Some(sys) = obj.get("system") {
        let sys_text = flatten_anthropic_text_blocks(sys);
        if !sys_text.is_empty() {
            oai_msgs.push(json!({"role": "system", "content": sys_text}));
        }
    }

    // 2. Messages
    let msgs = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "Anthropic request missing 'messages' array".to_string())?;

    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = m.get("content");
        match content {
            Some(Value::String(s)) => {
                oai_msgs.push(json!({"role": role, "content": s}));
            }
            Some(Value::Array(blocks)) => {
                if role == "assistant" {
                    let mut thinking_parts = Vec::new();
                    let mut text_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                        match btype {
                            "thinking" => {
                                if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                    if !t.is_empty() { thinking_parts.push(t.to_string()); }
                                }
                            }
                            "text" => {
                                if let Some(t) = b.get("text").and_then(Value::as_str) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            "tool_use" => {
                                let id = b
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("toolu_0")
                                    .to_string();
                                let name = b
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                let args = serde_json::to_string(&input)
                                    .unwrap_or_else(|_| "{}".to_string());
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args}
                                }));
                            }
                            _ => {}
                        }
                    }
                    let mut msg_obj = Map::new();
                    msg_obj.insert("role".to_string(), json!("assistant"));
                    if !thinking_parts.is_empty() {
                        msg_obj.insert("reasoning_content".to_string(), json!(thinking_parts.join("")));
                    }
                    msg_obj.insert("content".to_string(), json!(text_parts.join("")));
                    if !tool_calls.is_empty() {
                        msg_obj.insert("tool_calls".to_string(), Value::Array(tool_calls));
                    }
                    oai_msgs.push(Value::Object(msg_obj));
                } else {
                    // Keep all `tool_result` blocks contiguous right after `assistant.tool_calls`
                    // so interleaved `<system-reminder>` text blocks never split tool groups.
                    let mut tool_msgs: Vec<Value> = Vec::new();
                    let mut user_parts: Vec<Value> = Vec::new();
                    let mut has_image = false;
                    for b in blocks {
                        let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                        match btype {
                            "tool_result" => {
                                let tcid = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                                let content_str = match b.get("content") {
                                    Some(Value::String(s)) => s.clone(),
                                    Some(other) => flatten_anthropic_text_blocks(other),
                                    None => String::new(),
                                };
                                let mut tmsg = Map::new();
                                tmsg.insert("role".to_string(), json!("tool"));
                                tmsg.insert("tool_call_id".to_string(), json!(tcid));
                                tmsg.insert("content".to_string(), json!(content_str));
                                if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                                    tmsg.insert("is_error".to_string(), json!(true));
                                }
                                tool_msgs.push(Value::Object(tmsg));
                            }
                            "text" => {
                                if let Some(t) = b.get("text").and_then(Value::as_str) {
                                    user_parts.push(json!({"type": "text", "text": t}));
                                }
                            }
                            "image" => {
                                if let Some(src) = b.get("source").and_then(Value::as_object) {
                                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                                    if stype == "base64" {
                                        let mt = src
                                            .get("media_type")
                                            .and_then(Value::as_str)
                                            .unwrap_or("image/png");
                                        let data =
                                            src.get("data").and_then(Value::as_str).unwrap_or("");
                                        let (canon_uri, rgb_hex) =
                                            vision.canonicalize_anthropic_base64(mt, data);
                                        if let Some(hex) = rgb_hex {
                                            uri_to_rgb.insert(canon_uri.clone(), hex);
                                        }
                                        user_parts.push(json!({
                                            "type": "image_url",
                                            "image_url": {"url": canon_uri}
                                        }));
                                        has_image = true;
                                    } else if stype == "url" {
                                        if let Some(u) = src.get("url").and_then(Value::as_str) {
                                            user_parts.push(json!({
                                                "type": "image_url",
                                                "image_url": {"url": u}
                                            }));
                                            has_image = true;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    oai_msgs.extend(tool_msgs);
                    if !user_parts.is_empty() {
                        flush_user_parts(&mut oai_msgs, &mut user_parts, has_image);
                    }
                }
            }
            _ => {
                oai_msgs.push(json!({"role": role, "content": ""}));
            }
        }
    }

    let mut out = Map::new();
    out.insert("model".to_string(), json!(model));
    out.insert("messages".to_string(), Value::Array(oai_msgs));
    out.insert("stream".to_string(), json!(stream));
    if stream {
        out.insert("stream_options".to_string(), json!({"include_usage": true}));
    }
    if let Some(mt) = obj.get("max_tokens").and_then(Value::as_u64) {
        out.insert("max_tokens".to_string(), json!(mt));
    }
    if let Some(t) = obj.get("temperature") {
        out.insert("temperature".to_string(), t.clone());
    }
    if let Some(p) = obj.get("top_p") {
        out.insert("top_p".to_string(), p.clone());
    }
    if let Some(stops) = obj.get("stop_sequences") {
        out.insert("stop".to_string(), stops.clone());
    }
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mut oai_tools = Vec::with_capacity(tools.len());
        for t in tools {
            let name = t.get("name").and_then(Value::as_str).unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
            let schema = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            oai_tools.push(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": schema
                }
            }));
        }
        if !oai_tools.is_empty() {
            out.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }
    if let Some(tc) = obj.get("tool_choice").and_then(Value::as_object) {
        match tc.get("type").and_then(Value::as_str) {
            Some("auto") => {
                out.insert("tool_choice".to_string(), json!("auto"));
            }
            Some("any") => {
                out.insert("tool_choice".to_string(), json!("required"));
            }
            Some("none") => {
                out.insert("tool_choice".to_string(), json!("none"));
            }
            Some("tool") => {
                if let Some(n) = tc.get("name").and_then(Value::as_str) {
                    out.insert(
                        "tool_choice".to_string(),
                        json!({"type": "function", "function": {"name": n}}),
                    );
                }
            }
            _ => {}
        }
    }

    Ok((Value::Object(out), uri_to_rgb, stream, model))
}

fn flatten_anthropic_text_blocks(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut parts = Vec::new();
            for b in arr {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    parts.push(t);
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn flush_user_parts(oai_msgs: &mut Vec<Value>, parts: &mut Vec<Value>, has_image: bool) {
    if !has_image && parts.len() == 1 {
        if let Some(t) = parts[0].get("text").and_then(Value::as_str) {
            oai_msgs.push(json!({"role": "user", "content": t}));
            parts.clear();
            return;
        }
    }
    let taken = std::mem::take(parts);
    oai_msgs.push(json!({"role": "user", "content": taken}));
}

fn map_anthropic_stop_reason(oai_fr: Option<&str>, saw_tools: bool) -> &'static str {
    if saw_tools || oai_fr == Some("tool_calls") {
        return "tool_use";
    }
    match oai_fr {
        Some("length") => "max_tokens",
        Some("stop_sequence") => "stop_sequence",
        _ => "end_turn",
    }
}

/// Non-streaming OpenAI Chat Completions JSON -> Anthropic Messages JSON.
pub fn openai_chat_to_anthropic_json(oai: &Value, resp_model: &str, msg_id: &str) -> Value {
    let ch0 = oai
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first());
    let msg = ch0.and_then(|c| c.get("message"));
    let finish_reason = ch0
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str);

    let mut content_blocks: Vec<Value> = Vec::new();
    if let Some(r) = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        content_blocks.push(json!({"type": "thinking", "thinking": r}));
    }
    if let Some(t) = msg
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        content_blocks.push(json!({"type": "text", "text": t}));
    }
    let mut saw_tools = false;
    if let Some(tcs) = msg.and_then(|m| m.get("tool_calls")).and_then(Value::as_array) {
        for (i, tc) in tcs.iter().enumerate() {
            saw_tools = true;
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("toolu_{msg_id}_{i}"));
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let args_raw = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let input_val: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input_val,
            }));
        }
    }

    let mut usage = UsageSummary::default();
    if let Some(u) = oai.get("usage") {
        usage.update_from_value(u);
    }

    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": resp_model,
        "content": content_blocks,
        "stop_reason": map_anthropic_stop_reason(finish_reason, saw_tools),
        "stop_sequence": null,
        "usage": {
            "input_tokens": usage.prompt_tokens.saturating_sub(usage.cached_tokens),
            "output_tokens": usage.completion_tokens,
            "cache_read_input_tokens": usage.cached_tokens,
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthBlockKind {
    None,
    Thinking,
    Text,
    ToolUse(usize),
}

/// Zero-buffer TRUE streaming translator: Normalized OpenAI SSE deltas -> Anthropic Messages SSE frames.
pub struct AnthropicStreamTranslator {
    msg_id: String,
    model: String,
    started: bool,
    finished: bool,
    cur_block: AnthBlockKind,
    next_block_idx: usize,
    active_block_idx: usize,
    tool_map: HashMap<usize, (usize, String, String)>,
    saw_tools: bool,
    finish_reason: Option<String>,
    usage: UsageSummary,
}

impl AnthropicStreamTranslator {
    pub fn new(msg_id: String, model: String) -> Self {
        Self {
            msg_id,
            model,
            started: false,
            finished: false,
            cur_block: AnthBlockKind::None,
            next_block_idx: 0,
            active_block_idx: 0,
            tool_map: HashMap::new(),
            saw_tools: false,
            finish_reason: None,
            usage: UsageSummary::default(),
        }
    }

    pub fn start_frames(&mut self) -> Vec<(String, Value)> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        vec![(
            "message_start".to_string(),
            json!({
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_read_input_tokens": 0
                    }
                }
            }),
        )]
    }

    fn close_current_block(&mut self, out: &mut Vec<(String, Value)>) {
        if self.cur_block != AnthBlockKind::None {
            out.push((
                "content_block_stop".to_string(),
                json!({
                    "type": "content_block_stop",
                    "index": self.active_block_idx
                }),
            ));
            self.cur_block = AnthBlockKind::None;
        }
    }

    pub fn push_event(&mut self, ev: NormalizedChunkEvent) -> Vec<(String, Value)> {
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start_frames());
        }
        match ev {
            NormalizedChunkEvent::Reasoning(r) => {
                if self.cur_block != AnthBlockKind::Thinking {
                    self.close_current_block(&mut out);
                    let idx = self.next_block_idx;
                    self.next_block_idx += 1;
                    self.active_block_idx = idx;
                    self.cur_block = AnthBlockKind::Thinking;
                    out.push((
                        "content_block_start".to_string(),
                        json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "thinking", "thinking": ""}
                        }),
                    ));
                }
                out.push((
                    "content_block_delta".to_string(),
                    json!({
                        "type": "content_block_delta",
                        "index": self.active_block_idx,
                        "delta": {"type": "thinking_delta", "thinking": r}
                    }),
                ));
            }
            NormalizedChunkEvent::Content(t) => {
                if self.cur_block != AnthBlockKind::Text {
                    self.close_current_block(&mut out);
                    let idx = self.next_block_idx;
                    self.next_block_idx += 1;
                    self.active_block_idx = idx;
                    self.cur_block = AnthBlockKind::Text;
                    out.push((
                        "content_block_start".to_string(),
                        json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "text", "text": ""}
                        }),
                    ));
                }
                out.push((
                    "content_block_delta".to_string(),
                    json!({
                        "type": "content_block_delta",
                        "index": self.active_block_idx,
                        "delta": {"type": "text_delta", "text": t}
                    }),
                ));
            }
            NormalizedChunkEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                self.saw_tools = true;
                if !self.tool_map.contains_key(&index) {
                    self.close_current_block(&mut out);
                    let bidx = self.next_block_idx;
                    self.next_block_idx += 1;
                    self.active_block_idx = bidx;
                    self.cur_block = AnthBlockKind::ToolUse(index);
                    let call_id = id.unwrap_or_else(|| format!("toolu_{}_{}", self.msg_id, index));
                    let fname = name.unwrap_or_default();
                    self.tool_map.insert(index, (bidx, call_id.clone(), fname.clone()));
                    out.push((
                        "content_block_start".to_string(),
                        json!({
                            "type": "content_block_start",
                            "index": bidx,
                            "content_block": {
                                "type": "tool_use",
                                "id": call_id,
                                "name": fname,
                                "input": {}
                            }
                        }),
                    ));
                }
                if let Some(arg) = arguments_delta {
                    if let Some(&(bidx, _, _)) = self.tool_map.get(&index) {
                        out.push((
                            "content_block_delta".to_string(),
                            json!({
                                "type": "content_block_delta",
                                "index": bidx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": arg
                                }
                            }),
                        ));
                    }
                }
            }
            NormalizedChunkEvent::FinishReason(fr) => {
                self.finish_reason = Some(fr);
            }
            NormalizedChunkEvent::Usage(u) => {
                self.usage = u;
            }
        }
        out
    }

    pub fn finish_frames(&mut self) -> Vec<(String, Value)> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start_frames());
        }
        self.close_current_block(&mut out);
        let sr = map_anthropic_stop_reason(self.finish_reason.as_deref(), self.saw_tools);
        out.push((
            "message_delta".to_string(),
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": sr, "stop_sequence": null},
                "usage": {
                    "input_tokens": self.usage.prompt_tokens.saturating_sub(self.usage.cached_tokens),
                    "output_tokens": self.usage.completion_tokens,
                    "cache_read_input_tokens": self.usage.cached_tokens,
                }
            }),
        ));
        out.push(("message_stop".to_string(), json!({"type": "message_stop"})));
        out
    }
}

/// Translate OpenAI `/v1/responses` request JSON into OpenAI `/v1/chat/completions` JSON.
/// When `stream: true`, strictly preserves `stream: true` + `stream_options.include_usage = true`
/// so `/v1/responses` streams token-by-token with zero buffering!
pub fn responses_to_openai_chat(
    req: &Value,
    vision: &CanonicalImageLru,
) -> Result<(Value, HashMap<String, String>, bool, String), String> {
    let Some(obj) = req.as_object() else {
        return Err("request body must be a JSON object".to_string());
    };
    let tool_resolver = ToolNameResolver::from_request(req);
    let raw_model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let model = strip_ctx_suffix(raw_model.trim()).to_string();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut uri_to_rgb = HashMap::new();
    let mut oai_msgs: Vec<Value> = Vec::new();
    let mut any_image = false;

    if let Some(instr) = obj.get("instructions").and_then(Value::as_str) {
        if !instr.is_empty() {
            oai_msgs.push(json!({"role": "system", "content": instr}));
        }
    }

    let inp = obj
        .get("input")
        .ok_or_else(|| "Responses request missing 'input'".to_string())?;
    match inp {
        Value::String(s) => {
            oai_msgs.push(json!({"role": "user", "content": s}));
        }
        Value::Array(items) => {
            // Buffer plaintext assistant reasoning so it merges onto the following assistant
            // message or coalesced parallel `function_call` group (preserving multi-turn prefix KV!).
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                if let Some(s) = item.as_str() {
                    pending_reasoning = None;
                    oai_msgs.push(json!({"role": "user", "content": s}));
                    continue;
                }
                let Some(iobj) = item.as_object() else { continue; };
                let itype = iobj.get("type").and_then(Value::as_str).unwrap_or("");
                match itype {
                    "reasoning" => {
                        let rtxt = extract_responses_reasoning_text(iobj);
                        if !rtxt.is_empty() {
                            match pending_reasoning.as_mut() {
                                Some(existing) => existing.push_str(&rtxt),
                                None => pending_reasoning = Some(rtxt),
                            }
                        }
                    }
                    "item_reference" => { continue; }
                    "function_call" | "custom_tool_call" => {
                        let call_id = iobj.get("call_id").or_else(|| iobj.get("id")).and_then(Value::as_str).unwrap_or("call_0");
                        let raw_name = iobj.get("name").and_then(Value::as_str).unwrap_or("");
                        let ns = iobj.get("namespace").and_then(Value::as_str).unwrap_or("");
                        let combined = if !ns.is_empty() && !raw_name.contains("__") && !raw_name.contains('.') {
                            if ns.starts_with("mcp__") { format!("{ns}__{raw_name}") } else { format!("{ns}.{raw_name}") }
                        } else {
                            raw_name.to_string()
                        };
                        let resolved_name = tool_resolver.resolve_declared(&combined);
                        let arguments = iobj.get("arguments").or_else(|| iobj.get("input")).map(|v| match v {
                            Value::String(s) => s.clone(),
                            Value::Null => "{}".to_string(),
                            other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                        }).unwrap_or_else(|| "{}".to_string());
                        let tc = json!({"id": call_id, "type": "function", "function": {"name": resolved_name, "arguments": arguments}});
                        let merged = if let Some(last_obj) = oai_msgs.last_mut().and_then(Value::as_object_mut) {
                            if last_obj.get("role").and_then(Value::as_str) == Some("assistant") {
                                if let Some(r) = pending_reasoning.take() {
                                    let comb = match last_obj.get("reasoning_content").and_then(Value::as_str) {
                                        Some(prev) if !prev.is_empty() => format!("{prev}{r}"),
                                        _ => r,
                                    };
                                    last_obj.insert("reasoning_content".to_string(), json!(comb));
                                }
                                if matches!(last_obj.get("content"), None | Some(Value::Null)) {
                                    last_obj.insert("content".to_string(), json!(""));
                                }
                                match last_obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
                                    Some(arr) => arr.push(tc.clone()),
                                    None => { last_obj.insert("tool_calls".to_string(), Value::Array(vec![tc.clone()])); }
                                }
                                true
                            } else { false }
                        } else { false };
                        if !merged {
                            let mut amsg = Map::new();
                            amsg.insert("role".to_string(), json!("assistant"));
                            if let Some(r) = pending_reasoning.take() {
                                amsg.insert("reasoning_content".to_string(), json!(r));
                            }
                            amsg.insert("content".to_string(), json!(""));
                            amsg.insert("tool_calls".to_string(), Value::Array(vec![tc]));
                            oai_msgs.push(Value::Object(amsg));
                        }
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        pending_reasoning = None;
                        let call_id = iobj.get("call_id").and_then(Value::as_str).unwrap_or("");
                        let output = match iobj.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(parts)) => {
                                let texts: Vec<&str> = parts.iter().filter_map(|p| p.get("text").or_else(|| p.get("output_text")).and_then(Value::as_str)).collect();
                                if !texts.is_empty() { texts.join("\n") } else { serde_json::to_string(parts).unwrap_or_default() }
                            }
                            Some(v) => serde_json::to_string(v).unwrap_or_default(),
                            None => String::new(),
                        };
                        let mut tmsg = Map::new();
                        tmsg.insert("role".to_string(), json!("tool"));
                        tmsg.insert("tool_call_id".to_string(), json!(call_id));
                        tmsg.insert("content".to_string(), json!(output));
                        if iobj.get("is_error").and_then(Value::as_bool) == Some(true) {
                            tmsg.insert("is_error".to_string(), json!(true));
                        }
                        oai_msgs.push(Value::Object(tmsg));
                    }
                    _ => {
                        let Some(role) = iobj.get("role").and_then(Value::as_str).or_else(|| if itype == "message" { Some("user") } else { None }) else {
                            continue;
                        };
                        let norm_role = if role == "developer" { "system" } else { role };
                        if norm_role != "assistant" { pending_reasoning = None; }
                        let mut msg_val = match iobj.get("content") {
                            Some(Value::String(s)) => json!({"role": norm_role, "content": s}),
                            Some(Value::Array(parts)) => {
                                let mut out_parts = Vec::new();
                                let mut has_img = false;
                                for p in parts {
                                    let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                                    match ptype {
                                        "input_text" | "output_text" | "text" => {
                                            if let Some(t) = p.get("text").and_then(Value::as_str) {
                                                out_parts.push(json!({"type": "text", "text": t}));
                                            }
                                        }
                                        "input_image" | "image_url" => {
                                            let raw_url = match p.get("image_url") {
                                                Some(Value::String(u)) => Some(u.as_str()),
                                                Some(Value::Object(m)) => m.get("url").and_then(Value::as_str),
                                                _ => p.get("url").and_then(Value::as_str),
                                            };
                                            if let Some(u) = raw_url {
                                                let final_url = if let Some(res) = vision.canonicalize_data_uri(u) {
                                                    let cu = res.canonical_uri.to_string();
                                                    uri_to_rgb.insert(cu.clone(), res.rgb_blake3_hex);
                                                    cu
                                                } else { u.to_string() };
                                                out_parts.push(json!({"type": "image_url", "image_url": {"url": final_url}}));
                                                has_img = true;
                                                any_image = true;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if !has_img {
                                    let joined: Vec<&str> = out_parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect();
                                    json!({"role": norm_role, "content": joined.join("\n")})
                                } else {
                                    json!({"role": norm_role, "content": out_parts})
                                }
                            }
                            _ => json!({"role": norm_role, "content": ""}),
                        };
                        if norm_role == "assistant" {
                            if let Some(r) = pending_reasoning.take() {
                                if let Some(m) = msg_val.as_object_mut() {
                                    m.insert("reasoning_content".to_string(), json!(r));
                                }
                            }
                        }
                        oai_msgs.push(msg_val);
                    }
                }
            }
        }
        _ => return Err("Responses 'input' must be string or array".to_string()),
    }

    let mut out = Map::new();
    out.insert("model".to_string(), json!(model));
    out.insert("messages".to_string(), Value::Array(oai_msgs));
    // TRUE streaming: pass stream=true directly upstream, never buffer stream=false!
    out.insert("stream".to_string(), json!(stream));
    if stream {
        out.insert("stream_options".to_string(), json!({"include_usage": true}));
    }
    if let Some(mt) = obj
        .get("max_output_tokens")
        .or_else(|| obj.get("max_tokens"))
        .and_then(Value::as_u64)
    {
        out.insert("max_tokens".to_string(), json!(mt));
    } else if any_image {
        // Bounded default output budget when images are present and max_output_tokens is omitted.
        out.insert("max_tokens".to_string(), json!(8192));
    }
    if let Some(t) = obj.get("temperature") {
        out.insert("temperature".to_string(), t.clone());
    }
    if let Some(p) = obj.get("top_p") {
        out.insert("top_p".to_string(), p.clone());
    }
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let mut oai_tools = Vec::with_capacity(tools.len());
        for t in tools {
            if t.get("function").is_some() {
                oai_tools.push(t.clone());
            } else if t.get("type").and_then(Value::as_str) == Some("function") {
                let name = t.get("name").and_then(Value::as_str).unwrap_or("");
                if name.is_empty() {
                    continue;
                }
                let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
                let params = t
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                oai_tools.push(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": params
                    }
                }));
            }
        }
        if !oai_tools.is_empty() {
            out.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }
    if let Some(tc) = obj.get("tool_choice") {
        out.insert(
            "tool_choice".to_string(),
            translate_responses_tool_choice(tc, &tool_resolver),
        );
    }

    Ok((Value::Object(out), uri_to_rgb, stream, model))
}

/// Extract plaintext reasoning from a Responses API `{"type": "reasoning", ...}` item.
fn extract_responses_reasoning_text(item: &Map<String, Value>) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for key in ["content", "summary"] {
        if let Some(arr) = item.get(key).and_then(Value::as_array) {
            for p in arr {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    if !t.is_empty() { parts.push(t); }
                }
            }
            if !parts.is_empty() { break; }
        } else if let Some(s) = item.get(key).and_then(Value::as_str) {
            if !s.is_empty() { parts.push(s); break; }
        }
    }
    parts.join("\n")
}

/// Non-streaming OpenAI Chat Completions JSON -> OpenAI Responses JSON.
#[allow(dead_code)]
pub fn openai_chat_to_responses_json(
    oai: &Value,
    resp_model: &str,
    resp_id: &str,
    created_at: u64,
) -> Value {
    openai_chat_to_responses_json_with_tools(
        oai,
        resp_model,
        resp_id,
        created_at,
        &ToolNameResolver::default(),
    )
}

/// Non-streaming OpenAI Chat Completions JSON -> OpenAI Responses JSON with MCP namespace split.
pub fn openai_chat_to_responses_json_with_tools(
    oai: &Value,
    resp_model: &str,
    resp_id: &str,
    created_at: u64,
    tool_resolver: &ToolNameResolver,
) -> Value {
    let ch0 = oai
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first());
    let msg = ch0.and_then(|c| c.get("message"));
    let mut output_items: Vec<Value> = Vec::new();
    let mut output_text = String::new();

    if let Some(r) = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        output_items.push(json!({
            "id": format!("rs_{resp_id}"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": r}]
        }));
    }
    if let Some(t) = msg
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        output_text.push_str(t);
        output_items.push(json!({
            "id": format!("msg_{resp_id}"),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": t, "annotations": []}]
        }));
    }
    if let Some(tcs) = msg.and_then(|m| m.get("tool_calls")).and_then(Value::as_array) {
        for (i, tc) in tcs.iter().enumerate() {
            let call_id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{resp_id}_{i}"));
            let func = tc.get("function");
            let raw_name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let args = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let (ns_opt, short_name) = tool_resolver.resolve_responses_call(raw_name);
            let mut item = Map::new();
            item.insert("id".to_string(), json!(format!("fc_{resp_id}_{i}")));
            item.insert("type".to_string(), json!("function_call"));
            item.insert("call_id".to_string(), json!(call_id));
            if let Some(ns) = ns_opt {
                item.insert("namespace".to_string(), json!(ns));
            }
            item.insert("name".to_string(), json!(short_name));
            item.insert("arguments".to_string(), json!(args));
            item.insert("status".to_string(), json!("completed"));
            output_items.push(Value::Object(item));
        }
    }

    let mut usage = UsageSummary::default();
    if let Some(u) = oai.get("usage") {
        usage.update_from_value(u);
    }

    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "model": resp_model,
        "output": output_items,
        "output_text": output_text,
        "usage": {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            "input_tokens_details": {
                "cached_tokens": usage.cached_tokens
            }
        }
    })
}

struct RespToolState {
    output_index: usize,
    item_id: String,
    call_id: String,
    namespace: Option<String>,
    name: String,
    arguments: String,
}

/// Zero-buffer TRUE streaming translator for OpenAI `/v1/responses` (`stream: true`).
pub struct ResponsesStreamTranslator {
    resp_id: String,
    model: String,
    created_at: u64,
    started: bool,
    finished: bool,
    next_output_idx: usize,
    reasoning_idx: Option<usize>,
    reasoning_buf: String,
    msg_idx: Option<usize>,
    text_buf: String,
    tools: HashMap<usize, RespToolState>,
    tool_order: Vec<usize>,
    usage: UsageSummary,
    tool_resolver: ToolNameResolver,
}

impl ResponsesStreamTranslator {
    #[allow(dead_code)]
    pub fn new(resp_id: String, model: String, created_at: u64) -> Self {
        Self::with_tool_resolver(resp_id, model, created_at, ToolNameResolver::default())
    }

    pub fn with_tool_resolver(
        resp_id: String,
        model: String,
        created_at: u64,
        tool_resolver: ToolNameResolver,
    ) -> Self {
        Self {
            resp_id,
            model,
            created_at,
            started: false,
            finished: false,
            next_output_idx: 0,
            reasoning_idx: None,
            reasoning_buf: String::new(),
            msg_idx: None,
            text_buf: String::new(),
            tools: HashMap::new(),
            tool_order: Vec::new(),
            usage: UsageSummary::default(),
            tool_resolver,
        }
    }

    pub fn start_frames(&mut self) -> Vec<(String, Value)> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let base = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "model": self.model,
            "output": []
        });
        vec![
            (
                "response.created".to_string(),
                json!({"type": "response.created", "response": base}),
            ),
            (
                "response.in_progress".to_string(),
                json!({"type": "response.in_progress", "response": base}),
            ),
        ]
    }

    pub fn push_event(&mut self, ev: NormalizedChunkEvent) -> Vec<(String, Value)> {
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start_frames());
        }
        match ev {
            NormalizedChunkEvent::Reasoning(r) => {
                let ridx = match self.reasoning_idx {
                    Some(i) => i,
                    None => {
                        let i = self.next_output_idx;
                        self.next_output_idx += 1;
                        self.reasoning_idx = Some(i);
                        out.push((
                            "response.output_item.added".to_string(),
                            json!({
                                "type": "response.output_item.added",
                                "output_index": i,
                                "item": {
                                    "id": format!("rs_{}", self.resp_id),
                                    "type": "reasoning",
                                    "status": "in_progress",
                                    "summary": []
                                }
                            }),
                        ));
                        i
                    }
                };
                self.reasoning_buf.push_str(&r);
                out.push((
                    "response.reasoning_summary_text.delta".to_string(),
                    json!({
                        "type": "response.reasoning_summary_text.delta",
                        "item_id": format!("rs_{}", self.resp_id),
                        "output_index": ridx,
                        "summary_index": 0,
                        "delta": r
                    }),
                ));
            }
            NormalizedChunkEvent::Content(t) => {
                let midx = match self.msg_idx {
                    Some(i) => i,
                    None => {
                        let i = self.next_output_idx;
                        self.next_output_idx += 1;
                        self.msg_idx = Some(i);
                        let item_id = format!("msg_{}", self.resp_id);
                        out.push((
                            "response.output_item.added".to_string(),
                            json!({
                                "type": "response.output_item.added",
                                "output_index": i,
                                "item": {
                                    "id": item_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "in_progress",
                                    "content": []
                                }
                            }),
                        ));
                        out.push((
                            "response.content_part.added".to_string(),
                            json!({
                                "type": "response.content_part.added",
                                "item_id": format!("msg_{}", self.resp_id),
                                "output_index": i,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []}
                            }),
                        ));
                        i
                    }
                };
                self.text_buf.push_str(&t);
                out.push((
                    "response.output_text.delta".to_string(),
                    json!({
                        "type": "response.output_text.delta",
                        "item_id": format!("msg_{}", self.resp_id),
                        "output_index": midx,
                        "content_index": 0,
                        "delta": t
                    }),
                ));
            }
            NormalizedChunkEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                if !self.tools.contains_key(&index) {
                    let oidx = self.next_output_idx;
                    self.next_output_idx += 1;
                    let item_id = format!("fc_{}_{}", self.resp_id, index);
                    let call_id =
                        id.unwrap_or_else(|| format!("call_{}_{}", self.resp_id, index));
                    let raw_fname = name.unwrap_or_default();
                    let (ns_opt, fname) = self.tool_resolver.resolve_responses_call(&raw_fname);
                    let mut item_obj = Map::new();
                    item_obj.insert("id".to_string(), json!(item_id));
                    item_obj.insert("type".to_string(), json!("function_call"));
                    item_obj.insert("call_id".to_string(), json!(call_id));
                    if let Some(ref ns) = ns_opt {
                        item_obj.insert("namespace".to_string(), json!(ns));
                    }
                    item_obj.insert("name".to_string(), json!(fname));
                    item_obj.insert("arguments".to_string(), json!(""));
                    item_obj.insert("status".to_string(), json!("in_progress"));
                    out.push((
                        "response.output_item.added".to_string(),
                        json!({
                            "type": "response.output_item.added",
                            "output_index": oidx,
                            "item": Value::Object(item_obj)
                        }),
                    ));
                    self.tools.insert(
                        index,
                        RespToolState {
                            output_index: oidx,
                            item_id,
                            call_id,
                            namespace: ns_opt,
                            name: fname,
                            arguments: String::new(),
                        },
                    );
                    self.tool_order.push(index);
                }
                if let Some(arg) = arguments_delta {
                    if let Some(ts) = self.tools.get_mut(&index) {
                        ts.arguments.push_str(&arg);
                        out.push((
                            "response.function_call_arguments.delta".to_string(),
                            json!({
                                "type": "response.function_call_arguments.delta",
                                "item_id": ts.item_id,
                                "output_index": ts.output_index,
                                "call_id": ts.call_id,
                                "delta": arg
                            }),
                        ));
                    }
                }
            }
            NormalizedChunkEvent::Usage(u) => {
                self.usage = u;
            }
            NormalizedChunkEvent::FinishReason(_) => {}
        }
        out
    }

    pub fn finish_frames(&mut self) -> Vec<(String, Value)> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start_frames());
        }

        let mut final_items: Vec<(usize, Value)> = Vec::new();

        if let Some(ridx) = self.reasoning_idx {
            let item = json!({
                "id": format!("rs_{}", self.resp_id),
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": self.reasoning_buf}]
            });
            out.push((
                "response.output_item.done".to_string(),
                json!({"type": "response.output_item.done", "output_index": ridx, "item": item}),
            ));
            final_items.push((ridx, item));
        }

        if let Some(midx) = self.msg_idx {
            let item_id = format!("msg_{}", self.resp_id);
            out.push((
                "response.output_text.done".to_string(),
                json!({
                    "type": "response.output_text.done",
                    "item_id": item_id,
                    "output_index": midx,
                    "content_index": 0,
                    "text": self.text_buf
                }),
            ));
            let item = json!({
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": self.text_buf, "annotations": []}]
            });
            out.push((
                "response.output_item.done".to_string(),
                json!({"type": "response.output_item.done", "output_index": midx, "item": item}),
            ));
            final_items.push((midx, item));
        }

        for idx in &self.tool_order {
            if let Some(ts) = self.tools.get(idx) {
                let mut args_done = Map::new();
                args_done.insert(
                    "type".to_string(),
                    json!("response.function_call_arguments.done"),
                );
                args_done.insert("item_id".to_string(), json!(ts.item_id));
                args_done.insert("output_index".to_string(), json!(ts.output_index));
                args_done.insert("call_id".to_string(), json!(ts.call_id));
                if let Some(ref ns) = ts.namespace {
                    args_done.insert("namespace".to_string(), json!(ns));
                }
                args_done.insert("name".to_string(), json!(ts.name));
                args_done.insert("arguments".to_string(), json!(ts.arguments));
                out.push((
                    "response.function_call_arguments.done".to_string(),
                    Value::Object(args_done),
                ));
                let mut item_obj = Map::new();
                item_obj.insert("id".to_string(), json!(ts.item_id));
                item_obj.insert("type".to_string(), json!("function_call"));
                item_obj.insert("call_id".to_string(), json!(ts.call_id));
                if let Some(ref ns) = ts.namespace {
                    item_obj.insert("namespace".to_string(), json!(ns));
                }
                item_obj.insert("name".to_string(), json!(ts.name));
                item_obj.insert("arguments".to_string(), json!(ts.arguments));
                item_obj.insert("status".to_string(), json!("completed"));
                let item = Value::Object(item_obj);
                out.push((
                    "response.output_item.done".to_string(),
                    json!({
                        "type": "response.output_item.done",
                        "output_index": ts.output_index,
                        "item": item
                    }),
                ));
                final_items.push((ts.output_index, item));
            }
        }

        final_items.sort_by_key(|(i, _)| *i);
        let output: Vec<Value> = final_items.into_iter().map(|(_, v)| v).collect();

        out.push((
            "response.completed".to_string(),
            json!({
                "type": "response.completed",
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "completed",
                    "model": self.model,
                    "output": output,
                    "output_text": self.text_buf,
                    "usage": {
                        "input_tokens": self.usage.prompt_tokens,
                        "output_tokens": self.usage.completion_tokens,
                        "total_tokens": self.usage.prompt_tokens + self.usage.completion_tokens,
                        "input_tokens_details": {
                            "cached_tokens": self.usage.cached_tokens
                        }
                    }
                }
            }),
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::{ImageEncoder, Rgb, RgbImage};

    fn make_png_b64(comp: CompressionType) -> String {
        let mut img = RgbImage::new(32, 32);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = Rgb([(x * 7) as u8, (y * 5) as u8, 42]);
        }
        let mut buf = Vec::new();
        PngEncoder::new_with_quality(&mut buf, comp, FilterType::NoFilter)
            .write_image(img.as_raw(), 32, 32, image::ExtendedColorType::Rgb8)
            .unwrap();
        base64::engine::general_purpose::STANDARD.encode(&buf)
    }

    #[test]
    fn cross_protocol_image_canonicalization_matches_chat_anthropic_and_responses() {
        let lru = CanonicalImageLru::new(16, 16 * 1024 * 1024);
        let b64_lvl1 = make_png_b64(CompressionType::Fast);
        let b64_lvl9 = make_png_b64(CompressionType::Best);
        assert_ne!(b64_lvl1, b64_lvl9);

        let uri1 = format!("data:image/png;base64,{b64_lvl1}");
        let uri9 = format!("data:image/png;base64,{b64_lvl9}");

        // 1. Seed via OpenAI Chat with lvl1
        let mut chat = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri1}}]}]
        });
        let _ = lru.canonicalize_openai_payload(&mut chat);
        let canon = chat["messages"][0]["content"][0]["image_url"]["url"]
            .as_str()
            .unwrap()
            .to_string();

        // 2. Anthropic Messages with lvl9 -> MUST rewrite to exact `canon`!
        let anth_req = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "max_tokens": 64,
            "stream": true,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_lvl9}},
                    {"type": "text", "text": "describe"}
                ]
            }]
        });
        let (oai_from_anth, _, is_stream, _) = anthropic_to_openai_chat(&anth_req, &lru).unwrap();
        assert!(is_stream);
        assert_eq!(
            oai_from_anth["messages"][0]["content"][0]["image_url"]["url"],
            canon
        );

        // 3. OpenAI Responses with lvl9 -> MUST rewrite to exact `canon` AND preserve stream=true!
        let resp_req = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": true,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": uri9},
                    {"type": "input_text", "text": "describe"}
                ]
            }]
        });
        let (oai_from_resp, _, resp_stream, _) = responses_to_openai_chat(&resp_req, &lru).unwrap();
        assert!(resp_stream);
        assert_eq!(oai_from_resp["stream"], true);
        assert_eq!(
            oai_from_resp["messages"][0]["content"][0]["image_url"]["url"],
            canon
        );
    }

    #[test]
    fn responses_and_anthropic_stream_translators_emit_incremental_deltas() {
        let mut anth = AnthropicStreamTranslator::new("msg_1".into(), "m".into());
        let mut resp = ResponsesStreamTranslator::new("resp_1".into(), "m".into(), 1700000000);

        let evs = vec![
            NormalizedChunkEvent::Reasoning("plan".into()),
            NormalizedChunkEvent::Content("hello ".into()),
            NormalizedChunkEvent::ToolCallDelta {
                index: 0,
                id: Some("call_1".into()),
                name: Some("calc".into()),
                arguments_delta: Some("{\"x\":1}".into()),
            },
            NormalizedChunkEvent::Usage(UsageSummary {
                prompt_tokens: 100,
                completion_tokens: 12,
                cached_tokens: 80,
            }),
            NormalizedChunkEvent::FinishReason("tool_calls".into()),
        ];

        let mut anth_types = Vec::new();
        let mut resp_types = Vec::new();
        for ev in evs {
            for (t, _) in anth.push_event(ev.clone()) {
                anth_types.push(t);
            }
            for (t, _) in resp.push_event(ev) {
                resp_types.push(t);
            }
        }
        for (t, _) in anth.finish_frames() {
            anth_types.push(t);
        }
        for (t, _) in resp.finish_frames() {
            resp_types.push(t);
        }

        assert!(anth_types.contains(&"message_start".to_string()));
        assert!(anth_types.contains(&"content_block_delta".to_string()));
        assert!(anth_types.contains(&"message_stop".to_string()));
        assert!(resp_types.contains(&"response.created".to_string()));
        assert!(resp_types.contains(&"response.reasoning_summary_text.delta".to_string()));
        assert!(resp_types.contains(&"response.output_text.delta".to_string()));
        assert!(resp_types.contains(&"response.function_call_arguments.delta".to_string()));
        assert!(resp_types.contains(&"response.completed".to_string()));
    }

    #[test]
    fn responses_skips_reasoning_coalesces_parallel_calls_and_handles_tool_choice_and_image_budget() {
        let lru = CanonicalImageLru::new(16, 16 * 1024 * 1024);
        let b64 = make_png_b64(CompressionType::Fast);
        let uri = format!("data:image/png;base64,{b64}");
        let req = json!({
            "model": "GLM-5.4-NVFP4[512k]",
            "stream": true,
            "tools": [
                {"type": "function", "name": "mcp__fs__read_file", "parameters": {"type": "object"}},
                {"type": "function", "name": "mcp__git__status", "parameters": {"type": "object"}}
            ],
            "tool_choice": {"type": "function", "name": "read_file"},
            "input": [
                {"role": "developer", "content": "Follow rules."},
                {"role": "user", "content": [{"type": "input_image", "image_url": uri}, {"type": "input_text", "text": "inspect"}]},
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "thinking..."}]},
                {"type": "item_reference", "id": "ref_1"},
                {"type": "function_call", "call_id": "c1", "namespace": "mcp__fs", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"},
                {"type": "function_call", "call_id": "c2", "namespace": "mcp__git", "name": "status", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": {"ok": true}},
                {"type": "function_call_output", "call_id": "c2", "output": "clean"}
            ]
        });

        let (oai, _, is_stream, model) = responses_to_openai_chat(&req, &lru).unwrap();
        assert!(is_stream);
        assert_eq!(model, "GLM-5.4-NVFP4");
        assert_eq!(oai["model"], "GLM-5.4-NVFP4");
        assert_eq!(oai["max_tokens"], 8192);
        assert_eq!(
            oai["tool_choice"],
            json!({"type": "function", "function": {"name": "mcp__fs__read_file"}})
        );
        let msgs = oai["messages"].as_array().unwrap();
        // Expect exactly 5 messages: system, user(image+text), ONE coalesced assistant(2 tool_calls), tool(c1), tool(c2).
        // Zero bogus empty user messages from reasoning / item_reference!
        assert_eq!(msgs.len(), 5, "msgs={msgs:?}");
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["reasoning_content"], "thinking...");
        let tcs = msgs[2]["tool_calls"].as_array().unwrap();
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["id"], "c1");
        assert_eq!(tcs[0]["function"]["name"], "mcp__fs__read_file");
        assert_eq!(tcs[1]["id"], "c2");
        assert_eq!(tcs[1]["function"]["name"], "mcp__git__status");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["content"], "{\"ok\":true}");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["content"], "clean");
    }

    #[test]
    fn sanitize_openai_chat_rewrites_developer_suffix_tool_content_and_usage() {
        let mut payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214[1m]",
            "stream": true,
            "messages": [
                {"role": "developer", "content": "sys instructions"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}]},
                {"role": "tool", "tool_call_id": "c2", "content": {"exit_code": 0}}
            ]
        });
        normalize_openai_chat_request(&mut payload);
        assert_eq!(payload["model"], "DeepSeek-V4.1-Flash-1214");
        assert_eq!(payload["stream_options"]["include_usage"], true);
        let msgs = payload["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["content"], "");
        assert_eq!(msgs[2]["content"], "line1\nline2");
        assert_eq!(msgs[3]["content"], "{\"exit_code\":0}");
    }

    #[test]
    fn mcp_tool_name_aliases_resolve_for_chat_anthropic_and_responses() {
        let req = json!({
            "tools": [
                {"type": "function", "function": {"name": "mcp__my-fs__read_file"}},
                {"type": "function", "function": {"name": "mcp__srv_a__ping"}},
                {"type": "function", "function": {"name": "mcp__srv_b__ping"}}
            ]
        });
        let resolver = ToolNameResolver::from_request(&req);
        assert_eq!(resolver.resolve_declared("read_file"), "mcp__my-fs__read_file");
        assert_eq!(resolver.resolve_declared("my_fs.read_file"), "mcp__my-fs__read_file");
        assert_eq!(resolver.resolve_declared("functions.read_file"), "mcp__my-fs__read_file");
        assert_eq!(resolver.resolve_declared("multi_tool_use.my-fs.read_file"), "mcp__my-fs__read_file");
        // Ambiguous bare `ping` across two servers must NOT be guessed!
        assert_eq!(resolver.resolve_declared("ping"), "ping");
        // Disambiguated server.tool works
        assert_eq!(resolver.resolve_declared("srv_b.ping"), "mcp__srv_b__ping");

        // Non-streaming Responses JSON splits namespace + name
        let mut oai_resp = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"p\":\"x\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        resolver.rewrite_chat_response(&mut oai_resp);
        assert_eq!(
            oai_resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "mcp__my-fs__read_file"
        );
        let resp_json = openai_chat_to_responses_json_with_tools(&oai_resp, "m", "r1", 1, &resolver);
        assert_eq!(resp_json["output"][0]["namespace"], "mcp__my_fs");
        assert_eq!(resp_json["output"][0]["name"], "read_file");

        // Streaming Responses translator splits namespace + name across added / args.done / item.done / completed
        let mut trans = ResponsesStreamTranslator::with_tool_resolver(
            "r2".into(),
            "m".into(),
            1,
            resolver,
        );
        let evs1 = trans.push_event(NormalizedChunkEvent::ToolCallDelta {
            index: 0,
            id: Some("c1".into()),
            name: Some("read_file".into()),
            arguments_delta: Some("{\"a\":1}".into()),
        });
        let added = evs1
            .iter()
            .find(|(t, _)| t == "response.output_item.added")
            .unwrap();
        assert_eq!(added.1["item"]["namespace"], "mcp__my_fs");
        assert_eq!(added.1["item"]["name"], "read_file");

        let fin = trans.finish_frames();
        let args_done = fin
            .iter()
            .find(|(t, _)| t == "response.function_call_arguments.done")
            .unwrap();
        assert_eq!(args_done.1["namespace"], "mcp__my_fs");
        assert_eq!(args_done.1["name"], "read_file");

        let item_done = fin
            .iter()
            .find(|(t, _)| t == "response.output_item.done")
            .unwrap();
        assert_eq!(item_done.1["item"]["namespace"], "mcp__my_fs");
        assert_eq!(item_done.1["item"]["name"], "read_file");

        let completed = fin
            .iter()
            .find(|(t, _)| t == "response.completed")
            .unwrap();
        assert_eq!(completed.1["response"]["output"][0]["namespace"], "mcp__my_fs");
        assert_eq!(completed.1["response"]["output"][0]["name"], "read_file");
    }

    #[test]
    fn responses_coalesces_reasoning_and_parallel_calls_without_empty_user_turn() {
        let lru = CanonicalImageLru::new(16, 16 * 1024 * 1024);
        let req = json!({
            "model": "DeepSeek-V4.1-Flash",
            "instructions": "Be concise.",
            "tool_choice": {"type": "function", "name": "read_file"},
            "input": [
                {"role": "user", "content": "Read a.py and b.py"},
                {"type": "reasoning", "id": "rs_1", "status": "completed", "summary": [{"type": "summary_text", "text": "Need both files"}]},
                {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.py\"}"},
                {"type": "custom_tool_call", "call_id": "c2", "name": "read_file", "input": {"path": "b.py"}},
                {"type": "function_call_output", "call_id": "c1", "output": "A=1"},
                {"type": "custom_tool_call_output", "call_id": "c2", "is_error": true, "output": [{"type": "output_text", "text": "B=2"}]},
                {"type": "item_reference", "id": "ir_unknown"}
            ]
        });
        let (oai, _, _, _) = responses_to_openai_chat(&req, &lru).unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5, "msgs={msgs:?}");
        assert_eq!(msgs[2]["reasoning_content"], "Need both files");
        assert_eq!(msgs[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[4]["is_error"], true);
        assert_eq!(msgs[4]["content"], "B=2");
        assert_eq!(oai["tool_choice"], json!({"type": "function", "function": {"name": "read_file"}}));
    }

    #[test]
    fn anthropic_preserves_thinking_is_error_contiguous_tools_and_uncached_usage() {
        let lru = CanonicalImageLru::new(16, 16 * 1024 * 1024);
        let req = json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 128,
            "messages": [
                {"role": "user", "content": "Run two tools"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "step 1"},
                    {"type": "tool_use", "id": "tu_1", "name": "t1", "input": {}},
                    {"type": "tool_use", "id": "tu_2", "name": "t2", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "is_error": true, "content": "boom"},
                    {"type": "text", "text": "<system-reminder>hi</system-reminder>"},
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": "ok"}
                ]}
            ]
        });
        let (oai, _, _, _) = anthropic_to_openai_chat(&req, &lru).unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[1]["reasoning_content"], "step 1");
        assert_eq!(msgs[2]["tool_call_id"], "tu_1");
        assert_eq!(msgs[2]["is_error"], true);
        assert_eq!(msgs[3]["tool_call_id"], "tu_2");
        assert_eq!(msgs[4]["role"], "user");

        let oai_resp = json!({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3216, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 3200}}});
        let anth_resp = openai_chat_to_anthropic_json(&oai_resp, "m", "msg_1");
        assert_eq!(anth_resp["usage"]["input_tokens"], 16);
        assert_eq!(anth_resp["usage"]["cache_read_input_tokens"], 3200);
        let mut tr = AnthropicStreamTranslator::new("msg_1".into(), "m".into());
        tr.push_event(NormalizedChunkEvent::Usage(UsageSummary { prompt_tokens: 3216, completion_tokens: 12, cached_tokens: 3200 }));
        let fin = tr.finish_frames();
        let md = fin.iter().find(|(k, _)| k == "message_delta").unwrap();
        assert_eq!(md.1["usage"]["input_tokens"], 16);
    }

    #[test]
    fn normalizes_developer_missing_tool_call_id_and_preserves_tool_images() {
        let mut req = json!({
            "model": "DeepSeek-V4.1-Flash[1m]",
            "stream": true,
            "tool_choice": {"type": "function", "name": "read_file"},
            "messages": [
                {"role": "developer", "content": "Be strict."},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}
                ]},
                {"role": "tool", "content": [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}]},
                {"role": "tool", "tool_call_id": "", "content": [{"type": "text", "text": "img"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}
            ]
        });
        normalize_openai_chat_request(&mut req);
        assert_eq!(req["model"], "DeepSeek-V4.1-Flash");
        assert_eq!(req["stream_options"]["include_usage"], true);
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["content"], "");
        assert_eq!(msgs[2]["tool_call_id"], "call_a");
        assert_eq!(msgs[2]["content"], "line 1\nline 2");
        assert_eq!(msgs[3]["tool_call_id"], "call_b");
        assert!(msgs[3]["content"].is_array());
    }
}
