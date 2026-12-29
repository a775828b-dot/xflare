// SPDX-License-Identifier: Apache-2.0
//! Zero-buffer `<｜DSML｜>` & `<think>` streaming FSM with **Double-Parse Guard**.
//!
//! Critical invariant (`XFlare v0.8.0`):
//! Unpatched `xflare-serve` (Helios) often ALREADY parses structured `delta.tool_calls` and
//! `delta.reasoning_content` internally. If the gateway sees structured `delta.tool_calls` or
//! `delta.reasoning_content` from upstream, `SseDeltaProcessor` IMMEDIATELY latches
//! `bypass_fsm = true` and runs zero-buffer passthrough (`< 20 us`) without ever double-parsing.
//! Only when raw `<｜DSML｜` or `<think>` tags remain embedded inside `delta.content` (and
//! the active `ModelStreamProfile` is `DeepSeekV41`) does `DsmlStreamFsm` split them into
//! structured reasoning, text, and immediate zero-buffer tool argument deltas.

use crate::protocols::ToolNameResolver;
use serde_json::{json, Map, Value};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelStreamProfile {
    Auto,
    DeepSeekV41,
    Glm,
    Passthrough,
}

impl ModelStreamProfile {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "deepseek" | "deepseek-v4.1" | "ds41" => Self::DeepSeekV41,
            "glm" | "glm54" | "glm-5.4" => Self::Glm,
            "passthrough" | "none" | "off" => Self::Passthrough,
            _ => Self::Auto,
        }
    }

    pub fn resolve_for_model(self, model_name: &str) -> Self {
        if self != Self::Auto {
            return self;
        }
        let lower = model_name.to_ascii_lowercase();
        if lower.contains("deepseek") || lower.contains("ds41") {
            Self::DeepSeekV41
        } else if lower.contains("glm") {
            Self::Glm
        } else {
            Self::Passthrough
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArguments {
        index: usize,
        arguments_delta: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FsmState {
    Reasoning,
    Content,
    InCallsBlock,
    InInvokeHeader,
    InInvokeBody,
    InParamHeader,
    InParamValue {
        name: String,
        is_string: bool,
        value_buf: String,
    },
}

pub struct DsmlStreamFsm {
    req_id: String,
    state: FsmState,
    pending: String,
    call_index: usize,
    in_call_open: bool,
    call_param_count: usize,
    total_tool_calls: usize,
}

impl DsmlStreamFsm {
    pub fn new(req_id: String, start_in_thinking: bool) -> Self {
        Self {
            req_id,
            state: if start_in_thinking {
                FsmState::Reasoning
            } else {
                FsmState::Content
            },
            pending: String::new(),
            call_index: 0,
            in_call_open: false,
            call_param_count: 0,
            total_tool_calls: 0,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.total_tool_calls > 0
    }

    pub fn push_text(&mut self, piece: &str) -> Vec<StreamEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(piece);
        let mut events = Vec::new();
        self.drain(&mut events, false);
        events
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(&mut events, true);
        if self.in_call_open {
            let closer = if self.call_param_count == 0 {
                "{}".to_string()
            } else {
                "}".to_string()
            };
            events.push(StreamEvent::ToolCallArguments {
                index: self.call_index,
                arguments_delta: closer,
            });
            self.in_call_open = false;
        }
        events
    }

    fn drain(&mut self, events: &mut Vec<StreamEvent>, eof: bool) {
        loop {
            match &mut self.state {
                FsmState::Reasoning => {
                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        if pos > 0 {
                            events.push(StreamEvent::Reasoning(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.state = FsmState::Content;
                        continue;
                    }
                    if let Some((pos, _)) = find_calls_open_span(&self.pending) {
                        if pos > 0 {
                            events.push(StreamEvent::Reasoning(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos);
                        self.state = FsmState::Content;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(&self.pending, &[THINK_CLOSE, "<｜DSML｜"])
                    };
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        events.push(StreamEvent::Reasoning(self.pending[..emit_len].to_string()));
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                FsmState::Content => {
                    if self.pending.starts_with(THINK_OPEN) {
                        self.pending.drain(..THINK_OPEN.len());
                        self.state = FsmState::Reasoning;
                        continue;
                    }
                    if let Some(pos) = self.pending.find(THINK_OPEN) {
                        if pos > 0 {
                            events.push(StreamEvent::Content(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos + THINK_OPEN.len());
                        self.state = FsmState::Reasoning;
                        continue;
                    }
                    if let Some((start, end)) = find_calls_open_span(&self.pending) {
                        if start > 0 {
                            let mut text = self.pending[..start].to_string();
                            if text.ends_with("\n\n") {
                                text.truncate(text.len() - 2);
                            }
                            if !text.is_empty() {
                                events.push(StreamEvent::Content(text));
                            }
                        }
                        self.pending.drain(..end);
                        self.state = FsmState::InCallsBlock;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(
                            &self.pending,
                            &[
                                "\n\n<｜DSML｜ calls>",
                                "\n\n<｜DSML｜ tool_calls>",
                                "\n\n<｜DSML｜ function_calls>",
                                "\n\n<｜DSML｜tool_calls>",
                                "\n\n<｜DSML｜function_calls>",
                                "<｜DSML｜ calls>",
                                "<｜DSML｜ tool_calls>",
                                "<｜DSML｜ function_calls>",
                                "<｜DSML｜tool_calls>",
                                "<｜DSML｜function_calls>",
                                THINK_OPEN,
                            ],
                        )
                    };
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        events.push(StreamEvent::Content(self.pending[..emit_len].to_string()));
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                FsmState::InCallsBlock => {
                    let trimmed = self.pending.trim_start_matches(['\n', '\r', ' ', '\t']);
                    let trim_len = self.pending.len() - trimmed.len();
                    if trim_len > 0 {
                        self.pending.drain(..trim_len);
                    }
                    if let Some(end) = match_calls_close(&self.pending) {
                        self.pending.drain(..end);
                        self.state = FsmState::Content;
                        continue;
                    }
                    if let Some(end) = match_invoke_open_prefix(&self.pending) {
                        self.pending.drain(..end);
                        self.state = FsmState::InInvokeHeader;
                        continue;
                    }
                    if eof && !self.pending.is_empty() {
                        self.pending.clear();
                    }
                    break;
                }
                FsmState::InInvokeHeader => {
                    if let Some(gt) = self.pending.find('>') {
                        let attrs = self.pending[..gt].to_string();
                        self.pending.drain(..gt + 1);
                        let name = extract_attr(&attrs, "name").unwrap_or_default();
                        let idx = self.total_tool_calls;
                        self.call_index = idx;
                        self.total_tool_calls += 1;
                        self.in_call_open = true;
                        self.call_param_count = 0;
                        let call_id = format!("call_{}_{}", self.req_id, idx);
                        events.push(StreamEvent::ToolCallStart {
                            index: idx,
                            id: call_id,
                            name,
                        });
                        self.state = FsmState::InInvokeBody;
                        continue;
                    }
                    break;
                }
                FsmState::InInvokeBody => {
                    let trimmed = self.pending.trim_start_matches(['\n', '\r', ' ', '\t']);
                    let trim_len = self.pending.len() - trimmed.len();
                    if trim_len > 0 {
                        self.pending.drain(..trim_len);
                    }
                    if let Some(end) = match_invoke_close(&self.pending) {
                        self.pending.drain(..end);
                        if self.in_call_open {
                            let closer = if self.call_param_count == 0 {
                                "{}".to_string()
                            } else {
                                "}".to_string()
                            };
                            events.push(StreamEvent::ToolCallArguments {
                                index: self.call_index,
                                arguments_delta: closer,
                            });
                            self.in_call_open = false;
                        }
                        self.state = FsmState::InCallsBlock;
                        continue;
                    }
                    if let Some(end) = match_param_open_prefix(&self.pending) {
                        self.pending.drain(..end);
                        self.state = FsmState::InParamHeader;
                        continue;
                    }
                    break;
                }
                FsmState::InParamHeader => {
                    if let Some(gt) = self.pending.find('>') {
                        let attrs = self.pending[..gt].to_string();
                        self.pending.drain(..gt + 1);
                        let name = extract_attr(&attrs, "name").unwrap_or_default();
                        let is_string = extract_attr(&attrs, "string")
                            .map(|v| v.eq_ignore_ascii_case("true"))
                            .unwrap_or(true);
                        self.state = FsmState::InParamValue {
                            name,
                            is_string,
                            value_buf: String::new(),
                        };
                        continue;
                    }
                    break;
                }
                FsmState::InParamValue {
                    name,
                    is_string,
                    value_buf,
                } => {
                    if let Some((start, end)) = find_param_close_span(&self.pending) {
                        value_buf.push_str(&self.pending[..start]);
                        self.pending.drain(..end);
                        let key_json =
                            serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string());
                        let val_json = if *is_string {
                            serde_json::to_string(value_buf.as_str())
                                .unwrap_or_else(|_| "\"\"".to_string())
                        } else {
                            let trimmed = value_buf.trim();
                            if serde_json::from_str::<Value>(trimmed).is_ok() {
                                trimmed.to_string()
                            } else {
                                serde_json::to_string(value_buf.as_str())
                                    .unwrap_or_else(|_| "\"\"".to_string())
                            }
                        };
                        let prefix = if self.call_param_count == 0 { "{" } else { ", " };
                        self.call_param_count += 1;
                        let delta = format!("{prefix}{key_json}: {val_json}");
                        events.push(StreamEvent::ToolCallArguments {
                            index: self.call_index,
                            arguments_delta: delta,
                        });
                        self.state = FsmState::InInvokeBody;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(
                            &self.pending,
                            &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"],
                        )
                    };
                    let take_len = self.pending.len() - keep;
                    if take_len > 0 {
                        value_buf.push_str(&self.pending[..take_len]);
                        self.pending.drain(..take_len);
                    }
                    break;
                }
            }
        }
    }
}

fn find_calls_open_span(s: &str) -> Option<(usize, usize)> {
    const TAGS: &[&str] = &[
        "<｜DSML｜ calls>",
        "<｜DSML｜ tool_calls>",
        "<｜DSML｜ function_calls>",
        "<｜DSML｜tool_calls>",
        "<｜DSML｜function_calls>",
    ];
    let mut best: Option<(usize, usize)> = None;
    for tag in TAGS {
        if let Some(pos) = s.find(tag) {
            let cand = (pos, pos + tag.len());
            if best.is_none_or(|b| cand.0 < b.0) {
                best = Some(cand);
            }
        }
    }
    best
}

fn match_calls_close(s: &str) -> Option<usize> {
    for tag in [
        "</｜DSML｜ calls>",
        "</｜DSML｜ tool_calls>",
        "</｜DSML｜ function_calls>",
        "</｜DSML｜tool_calls>",
        "</｜DSML｜function_calls>",
    ] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn match_invoke_open_prefix(s: &str) -> Option<usize> {
    for tag in ["<｜DSML｜ invoke", "<｜DSML｜invoke"] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn match_invoke_close(s: &str) -> Option<usize> {
    for tag in ["</｜DSML｜ invoke>", "</｜DSML｜invoke>"] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn match_param_open_prefix(s: &str) -> Option<usize> {
    for tag in ["<｜DSML｜ parameter", "<｜DSML｜parameter"] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn find_param_close_span(s: &str) -> Option<(usize, usize)> {
    const TAGS: &[&str] = &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];
    let mut best: Option<(usize, usize)> = None;
    for tag in TAGS {
        if let Some(pos) = s.find(tag) {
            let cand = (pos, pos + tag.len());
            if best.is_none_or(|b| cand.0 < b.0) {
                best = Some(cand);
            }
        }
    }
    best
}

fn extract_attr(attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn partial_suffix_len(s: &str, needles: &[&str]) -> usize {
    let sb = s.as_bytes();
    let mut max_keep = 0usize;
    for needle in needles {
        let nb = needle.as_bytes();
        let limit = sb.len().min(nb.len().saturating_sub(1));
        for k in (1..=limit).rev() {
            if k <= max_keep {
                break;
            }
            if sb[sb.len() - k..] == nb[..k] {
                max_keep = k;
                break;
            }
        }
    }
    while max_keep < sb.len() && !s.is_char_boundary(sb.len() - max_keep) {
        max_keep += 1;
    }
    max_keep
}

/// Normalize OpenAI `usage` object so `prompt_cache_hit_tokens` and
/// `prompt_tokens_details.cached_tokens` always agree.
pub fn normalize_usage_value(usage: &mut Value) {
    let Some(obj) = usage.as_object_mut() else {
        return;
    };
    let hit_top = obj.get("prompt_cache_hit_tokens").and_then(Value::as_u64);
    let hit_details = obj
        .get("prompt_tokens_details")
        .and_then(Value::as_object)
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);

    if let Some(cached) = hit_top.or(hit_details) {
        if hit_top.is_none() {
            obj.insert("prompt_cache_hit_tokens".to_string(), json!(cached));
        }
        if hit_details.is_none() {
            let details = obj
                .entry("prompt_tokens_details".to_string())
                .or_insert_with(|| json!({}));
            if let Some(dobj) = details.as_object_mut() {
                dobj.insert("cached_tokens".to_string(), json!(cached));
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct UsageSummary {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
}

impl UsageSummary {
    pub fn update_from_value(&mut self, usage: &Value) {
        if let Some(obj) = usage.as_object() {
            if let Some(p) = obj.get("prompt_tokens").and_then(Value::as_u64) {
                self.prompt_tokens = p;
            }
            if let Some(c) = obj.get("completion_tokens").and_then(Value::as_u64) {
                self.completion_tokens = c;
            }
            if let Some(h) = obj
                .get("prompt_cache_hit_tokens")
                .and_then(Value::as_u64)
                .or_else(|| {
                    obj.get("prompt_tokens_details")
                        .and_then(Value::as_object)
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(Value::as_u64)
                })
            {
                self.cached_tokens = h;
            }
        }
    }
}

/// Normalized event extracted from a single upstream OpenAI SSE chunk, ready for either
/// OpenAI Chat passthrough, Anthropic Messages streaming, or OpenAI Responses streaming.
#[derive(Clone, Debug)]
pub enum NormalizedChunkEvent {
    Reasoning(String),
    Content(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: Option<String>,
    },
    FinishReason(String),
    Usage(UsageSummary),
}


#[derive(Clone, Debug, PartialEq, Eq)]
enum GlmFsmState {
    Reasoning,
    Content,
    InToolName,
    InToolBody,
    InArgKey { key_buf: String },
    InArgValWait { key: String },
    InArgVal { key: String, val_buf: String },
}

/// Zero-buffer `<think>` + `<tool_call>{name}<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
/// streaming FSM for `GLM-5.4` (`ModelStreamProfile::Glm`), matching `glm54/contract.py:GLM_ARGUMENT_TAGS`.
pub struct GlmStreamFsm {
    req_id: String,
    state: GlmFsmState,
    pending: String,
    call_index: usize,
    in_call_open: bool,
    call_param_count: usize,
    total_tool_calls: usize,
}

impl GlmStreamFsm {
    pub fn new(req_id: String, start_in_thinking: bool) -> Self {
        Self {
            req_id,
            state: if start_in_thinking {
                GlmFsmState::Reasoning
            } else {
                GlmFsmState::Content
            },
            pending: String::new(),
            call_index: 0,
            in_call_open: false,
            call_param_count: 0,
            total_tool_calls: 0,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.total_tool_calls > 0
    }

    pub fn push_text(&mut self, piece: &str) -> Vec<StreamEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(piece);
        let mut events = Vec::new();
        self.drain(&mut events, false);
        events
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(&mut events, true);
        if self.in_call_open {
            let closer = if self.call_param_count == 0 { "{}" } else { "}" };
            events.push(StreamEvent::ToolCallArguments {
                index: self.call_index,
                arguments_delta: closer.to_string(),
            });
            self.in_call_open = false;
        }
        events
    }

    fn drain(&mut self, events: &mut Vec<StreamEvent>, eof: bool) {
        const TC_OPEN: &str = "<tool_call>";
        const TC_CLOSE: &str = "</tool_call>";
        const AK_OPEN: &str = "<arg_key>";
        const AK_CLOSE: &str = "</arg_key>";
        const AV_OPEN: &str = "<arg_value>";
        const AV_CLOSE: &str = "</arg_value>";
        const STOP_MARKERS: &[&str] = &["<|user|>", "<|system|>", "<|observation|>"];

        loop {
            match &mut self.state {
                GlmFsmState::Reasoning => {
                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        if pos > 0 {
                            events.push(StreamEvent::Reasoning(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.state = GlmFsmState::Content;
                        continue;
                    }
                    if let Some(pos) = self.pending.find(TC_OPEN) {
                        if pos > 0 {
                            events.push(StreamEvent::Reasoning(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos);
                        self.state = GlmFsmState::Content;
                        continue;
                    }
                    let keep = if eof { 0 } else { partial_suffix_len(&self.pending, &[THINK_CLOSE, TC_OPEN]) };
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        events.push(StreamEvent::Reasoning(self.pending[..emit_len].to_string()));
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                GlmFsmState::Content => {
                    // Strip leaked GLM message-end markers if present at head
                    let mut stripped = false;
                    for m in STOP_MARKERS {
                        if self.pending.starts_with(m) {
                            self.pending.drain(..m.len());
                            stripped = true;
                            break;
                        }
                    }
                    if stripped {
                        continue;
                    }
                    if self.pending.starts_with(THINK_OPEN) {
                        self.pending.drain(..THINK_OPEN.len());
                        self.state = GlmFsmState::Reasoning;
                        continue;
                    }
                    if self.pending.starts_with(TC_OPEN) {
                        self.pending.drain(..TC_OPEN.len());
                        self.state = GlmFsmState::InToolName;
                        continue;
                    }
                    let mut next_tag: Option<usize> = None;
                    for tag in [THINK_OPEN, TC_OPEN, "<|user|>", "<|system|>", "<|observation|>"] {
                        if let Some(pos) = self.pending.find(tag) {
                            if next_tag.is_none_or(|b| pos < b) {
                                next_tag = Some(pos);
                            }
                        }
                    }
                    if let Some(pos) = next_tag {
                        if pos > 0 {
                            events.push(StreamEvent::Content(self.pending[..pos].to_string()));
                            self.pending.drain(..pos);
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(&self.pending, &[THINK_OPEN, TC_OPEN, "<|user|>", "<|system|>", "<|observation|>"])
                    };
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        events.push(StreamEvent::Content(self.pending[..emit_len].to_string()));
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                GlmFsmState::InToolName => {
                    let ak_pos = self.pending.find(AK_OPEN);
                    let tc_pos = self.pending.find(TC_CLOSE);
                    let boundary = match (ak_pos, tc_pos) {
                        (Some(a), Some(b)) => Some((a.min(b), a <= b)),
                        (Some(a), None) => Some((a, true)),
                        (None, Some(b)) => Some((b, false)),
                        (None, None) => None,
                    };
                    if let Some((pos, is_ak)) = boundary {
                        let name = self.pending[..pos].trim().to_string();
                        self.pending.drain(..pos);
                        if !name.is_empty() {
                            let idx = self.total_tool_calls;
                            self.call_index = idx;
                            self.total_tool_calls += 1;
                            self.in_call_open = true;
                            self.call_param_count = 0;
                            events.push(StreamEvent::ToolCallStart {
                                index: idx,
                                id: format!("call_{}_{}", self.req_id, idx),
                                name,
                            });
                        }
                        if is_ak {
                            self.pending.drain(..AK_OPEN.len());
                            self.state = GlmFsmState::InArgKey { key_buf: String::new() };
                        } else {
                            self.state = GlmFsmState::InToolBody;
                        }
                        continue;
                    }
                    if eof && !self.pending.trim().is_empty() {
                        let name = self.pending.trim().to_string();
                        self.pending.clear();
                        let idx = self.total_tool_calls;
                        self.call_index = idx;
                        self.total_tool_calls += 1;
                        self.in_call_open = true;
                        self.call_param_count = 0;
                        events.push(StreamEvent::ToolCallStart {
                            index: idx,
                            id: format!("call_{}_{}", self.req_id, idx),
                            name,
                        });
                    }
                    break;
                }
                GlmFsmState::InToolBody => {
                    let trimmed_len = self.pending.len() - self.pending.trim_start().len();
                    if trimmed_len > 0 {
                        self.pending.drain(..trimmed_len);
                    }
                    if self.pending.starts_with(AK_OPEN) {
                        self.pending.drain(..AK_OPEN.len());
                        self.state = GlmFsmState::InArgKey { key_buf: String::new() };
                        continue;
                    }
                    if self.pending.starts_with(TC_CLOSE) {
                        self.pending.drain(..TC_CLOSE.len());
                        if self.in_call_open {
                            let closer = if self.call_param_count == 0 { "{}" } else { "}" };
                            events.push(StreamEvent::ToolCallArguments {
                                index: self.call_index,
                                arguments_delta: closer.to_string(),
                            });
                            self.in_call_open = false;
                        }
                        self.state = GlmFsmState::Content;
                        continue;
                    }
                    break;
                }
                GlmFsmState::InArgKey { key_buf } => {
                    if let Some(pos) = self.pending.find(AK_CLOSE) {
                        key_buf.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + AK_CLOSE.len());
                        let key = key_buf.trim().to_string();
                        self.state = GlmFsmState::InArgValWait { key };
                        continue;
                    }
                    let keep = if eof { 0 } else { partial_suffix_len(&self.pending, &[AK_CLOSE]) };
                    let take = self.pending.len() - keep;
                    if take > 0 {
                        key_buf.push_str(&self.pending[..take]);
                        self.pending.drain(..take);
                    }
                    break;
                }
                GlmFsmState::InArgValWait { key } => {
                    let trimmed_len = self.pending.len() - self.pending.trim_start().len();
                    if trimmed_len > 0 {
                        self.pending.drain(..trimmed_len);
                    }
                    if self.pending.starts_with(AV_OPEN) {
                        self.pending.drain(..AV_OPEN.len());
                        let k = std::mem::take(key);
                        self.state = GlmFsmState::InArgVal { key: k, val_buf: String::new() };
                        continue;
                    }
                    break;
                }
                GlmFsmState::InArgVal { key, val_buf } => {
                    if let Some(pos) = self.pending.find(AV_CLOSE) {
                        val_buf.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + AV_CLOSE.len());
                        let raw_val = val_buf.trim();
                        let val_json = match serde_json::from_str::<Value>(raw_val) {
                            Ok(v) if !v.is_string() => serde_json::to_string(&v).unwrap_or_else(|_| json!(raw_val).to_string()),
                            _ => json!(val_buf.as_str()).to_string(),
                        };
                        let key_json = json!(key.as_str()).to_string();
                        let prefix = if self.call_param_count == 0 { "{" } else { ", " };
                        self.call_param_count += 1;
                        events.push(StreamEvent::ToolCallArguments {
                            index: self.call_index,
                            arguments_delta: format!("{prefix}{key_json}: {val_json}"),
                        });
                        self.state = GlmFsmState::InToolBody;
                        continue;
                    }
                    let keep = if eof { 0 } else { partial_suffix_len(&self.pending, &[AV_CLOSE]) };
                    let take = self.pending.len() - keep;
                    if take > 0 {
                        val_buf.push_str(&self.pending[..take]);
                        self.pending.drain(..take);
                    }
                    break;
                }
            }
        }
    }
}

enum ActiveFsm {
    Dsml(DsmlStreamFsm),
    Glm(GlmStreamFsm),
}

impl ActiveFsm {
    fn push_text(&mut self, piece: &str) -> Vec<StreamEvent> {
        match self {
            Self::Dsml(f) => f.push_text(piece),
            Self::Glm(f) => f.push_text(piece),
        }
    }
    fn finish(&mut self) -> Vec<StreamEvent> {
        match self {
            Self::Dsml(f) => f.finish(),
            Self::Glm(f) => f.finish(),
        }
    }
    fn has_tool_calls(&self) -> bool {
        match self {
            Self::Dsml(f) => f.has_tool_calls(),
            Self::Glm(f) => f.has_tool_calls(),
        }
    }
}

/// Double-Parse-Guarded SSE processor for upstream OpenAI Chat chunks.
pub struct SseDeltaProcessor {
    profile: ModelStreamProfile,
    bypass_fsm: bool,
    fsm: Option<ActiveFsm>,
    req_id: String,
    tool_resolver: ToolNameResolver,
    pub usage: UsageSummary,
}

impl SseDeltaProcessor {
    #[allow(dead_code)]
    pub fn new(req_id: String, profile: ModelStreamProfile) -> Self {
        Self::with_tool_resolver(req_id, profile, ToolNameResolver::default())
    }

    pub fn with_tool_resolver(
        req_id: String,
        profile: ModelStreamProfile,
        tool_resolver: ToolNameResolver,
    ) -> Self {
        Self {
            profile,
            bypass_fsm: !matches!(profile, ModelStreamProfile::DeepSeekV41 | ModelStreamProfile::Glm),
            fsm: None,
            req_id,
            tool_resolver,
            usage: UsageSummary::default(),
        }
    }

    /// Process one upstream OpenAI SSE JSON chunk for `/v1/chat/completions` passthrough.
    /// Returns zero or more output OpenAI JSON chunks (usually 1 in passthrough mode).
    pub fn process_chat_chunk(&mut self, mut chunk: Value) -> Vec<Value> {
        if let Some(u) = chunk.get_mut("usage") {
            if !u.is_null() {
                normalize_usage_value(u);
                self.usage.update_from_value(u);
            }
        }
        let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
            return vec![chunk];
        };
        if choices.is_empty() {
            return vec![chunk];
        }
        let delta = choices[0].get("delta").and_then(Value::as_object);
        let has_native_tc = delta
            .and_then(|d| d.get("tool_calls"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        let has_native_rc = delta
            .and_then(|d| d.get("reasoning_content"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());

        // Double-Parse Guard: upstream already emitted structured tool_calls or reasoning_content!
        if has_native_tc || has_native_rc {
            self.bypass_fsm = true;
            self.tool_resolver.rewrite_chat_chunk(&mut chunk);
            return vec![chunk];
        }
        if self.bypass_fsm {
            self.tool_resolver.rewrite_chat_chunk(&mut chunk);
            return vec![chunk];
        }

        let content_opt = delta
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let finish_reason = choices[0]
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_string);

        // Engage FSM lazily only when raw model markup appears or FSM is already active
        if self.fsm.is_none() {
            let needs_fsm = match self.profile {
                ModelStreamProfile::DeepSeekV41 => content_opt.as_deref().is_some_and(|c| {
                    c.contains(THINK_OPEN)
                        || c.contains(THINK_CLOSE)
                        || c.contains("｜DSML｜")
                        || partial_suffix_len(c, &[THINK_OPEN, THINK_CLOSE, "<｜DSML｜", "｜DSML｜"]) > 0
                }),
                ModelStreamProfile::Glm => content_opt.as_deref().is_some_and(|c| {
                    c.contains(THINK_OPEN)
                        || c.contains(THINK_CLOSE)
                        || c.contains("<tool_call>")
                        || c.contains("<|user|>")
                        || c.contains("<|system|>")
                        || c.contains("<|observation|>")
                        || partial_suffix_len(
                            c,
                            &[
                                THINK_OPEN,
                                THINK_CLOSE,
                                "<tool_call>",
                                "<|user|>",
                                "<|system|>",
                                "<|observation|>",
                            ],
                        ) > 0
                }),
                _ => false,
            };
            if !needs_fsm {
                return vec![chunk];
            }
            let start_think = content_opt
                .as_deref()
                .is_some_and(|c| c.contains("</think>") && !c.contains("<think>"));
            self.fsm = Some(match self.profile {
                ModelStreamProfile::Glm => ActiveFsm::Glm(GlmStreamFsm::new(self.req_id.clone(), start_think)),
                _ => ActiveFsm::Dsml(DsmlStreamFsm::new(self.req_id.clone(), start_think)),
            });
        }

        let fsm = self.fsm.as_mut().unwrap();
        let mut evs = if let Some(ref c) = content_opt {
            fsm.push_text(c)
        } else {
            Vec::new()
        };
        if finish_reason.is_some() {
            evs.extend(fsm.finish());
        }

        let mut out_chunks = Vec::new();
        for ev in evs {
            let mut c_clone = chunk.clone();
            if let Some(ch0) = c_clone
                .get_mut("choices")
                .and_then(Value::as_array_mut)
                .and_then(|a| a.first_mut())
                .and_then(Value::as_object_mut)
            {
                let mut new_delta = Map::new();
                match ev {
                    StreamEvent::Reasoning(r) => {
                        new_delta.insert("reasoning_content".to_string(), json!(r));
                    }
                    StreamEvent::Content(t) => {
                        new_delta.insert("content".to_string(), json!(t));
                    }
                    StreamEvent::ToolCallStart { index, id, name } => {
                        let resolved = self.tool_resolver.resolve_declared(&name);
                        new_delta.insert(
                            "tool_calls".to_string(),
                            json!([{
                                "index": index,
                                "id": id,
                                "type": "function",
                                "function": {"name": resolved, "arguments": ""}
                            }]),
                        );
                    }
                    StreamEvent::ToolCallArguments {
                        index,
                        arguments_delta,
                    } => {
                        new_delta.insert(
                            "tool_calls".to_string(),
                            json!([{
                                "index": index,
                                "function": {"arguments": arguments_delta}
                            }]),
                        );
                    }
                }
                ch0.insert("delta".to_string(), Value::Object(new_delta));
                ch0.insert("finish_reason".to_string(), Value::Null);
            }
            if let Some(obj) = c_clone.as_object_mut() {
                obj.remove("usage");
            }
            out_chunks.push(c_clone);
        }

        if let Some(fr) = finish_reason {
            let mut fin = chunk;
            let eff_fr = if fr == "stop" && fsm.has_tool_calls() {
                "tool_calls".to_string()
            } else {
                fr
            };
            if let Some(ch0) = fin
                .get_mut("choices")
                .and_then(Value::as_array_mut)
                .and_then(|a| a.first_mut())
                .and_then(Value::as_object_mut)
            {
                ch0.insert("delta".to_string(), json!({}));
                ch0.insert("finish_reason".to_string(), json!(eff_fr));
            }
            out_chunks.push(fin);
        }

        out_chunks
    }

    /// Process one upstream OpenAI SSE JSON chunk into protocol-agnostic `NormalizedChunkEvent`s
    /// for Anthropic `/v1/messages` and OpenAI `/v1/responses` true streaming translators.
    pub fn process_normalized(&mut self, chunk: Value) -> Vec<NormalizedChunkEvent> {
        let chunks = self.process_chat_chunk(chunk);
        let mut events = Vec::new();
        for c in chunks {
            if let Some(u) = c.get("usage") {
                if !u.is_null() {
                    let mut sum = self.usage.clone();
                    sum.update_from_value(u);
                    self.usage = sum.clone();
                    events.push(NormalizedChunkEvent::Usage(sum));
                }
            }
            if let Some(ch0) = c
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            {
                if let Some(delta) = ch0.get("delta").and_then(Value::as_object) {
                    if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                        if !r.is_empty() {
                            events.push(NormalizedChunkEvent::Reasoning(r.to_string()));
                        }
                    }
                    if let Some(t) = delta.get("content").and_then(Value::as_str) {
                        if !t.is_empty() {
                            events.push(NormalizedChunkEvent::Content(t.to_string()));
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            let id = tc.get("id").and_then(Value::as_str).map(str::to_string);
                            let func = tc.get("function").and_then(Value::as_object);
                            let name = func
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let args = func
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string);
                            events.push(NormalizedChunkEvent::ToolCallDelta {
                                index: idx,
                                id,
                                name,
                                arguments_delta: args,
                            });
                        }
                    }
                }
                if let Some(fr) = ch0.get("finish_reason").and_then(Value::as_str) {
                    events.push(NormalizedChunkEvent::FinishReason(fr.to_string()));
                }
            }
        }
        events
    }

    pub fn flush_chat_eof(&mut self) -> Vec<Value> {
        let evs = self.fsm.as_mut().map(|f| f.finish()).unwrap_or_default();
        let mut out = Vec::with_capacity(evs.len());
        for ev in evs {
            let mut new_delta = Map::new();
            match ev {
                StreamEvent::Reasoning(r) => {
                    new_delta.insert("reasoning_content".to_string(), json!(r));
                }
                StreamEvent::Content(t) => {
                    new_delta.insert("content".to_string(), json!(t));
                }
                StreamEvent::ToolCallStart { index, id, name } => {
                    let resolved = self.tool_resolver.resolve_declared(&name);
                    new_delta.insert(
                        "tool_calls".to_string(),
                        json!([{
                            "index": index,
                            "id": id,
                            "type": "function",
                            "function": {"name": resolved, "arguments": ""}
                        }]),
                    );
                }
                StreamEvent::ToolCallArguments {
                    index,
                    arguments_delta,
                } => {
                    new_delta.insert(
                        "tool_calls".to_string(),
                        json!([{
                            "index": index,
                            "function": {"arguments": arguments_delta}
                        }]),
                    );
                }
            }
            out.push(json!({
                "id": self.req_id,
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": Value::Object(new_delta),
                    "finish_reason": null
                }]
            }));
        }
        out
    }

    pub fn flush_normalized_eof(&mut self) -> Vec<NormalizedChunkEvent> {
        let evs = self.fsm.as_mut().map(|f| f.finish()).unwrap_or_default();
        let mut out = Vec::with_capacity(evs.len());
        for ev in evs {
            match ev {
                StreamEvent::Reasoning(r) => out.push(NormalizedChunkEvent::Reasoning(r)),
                StreamEvent::Content(t) => out.push(NormalizedChunkEvent::Content(t)),
                StreamEvent::ToolCallStart { index, id, name } => {
                    let resolved = self.tool_resolver.resolve_declared(&name);
                    out.push(NormalizedChunkEvent::ToolCallDelta {
                        index,
                        id: Some(id),
                        name: Some(resolved),
                        arguments_delta: None,
                    });
                }
                StreamEvent::ToolCallArguments {
                    index,
                    arguments_delta,
                } => {
                    out.push(NormalizedChunkEvent::ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments_delta: Some(arguments_delta),
                    });
                }
            }
        }
        out
    }
}

/// Apply Double-Parse-Guarded cleanup to a non-streaming OpenAI Chat Completions JSON response.
pub fn normalize_non_stream_chat_response(resp: &mut Value, profile: ModelStreamProfile, tool_resolver: Option<&ToolNameResolver>) {
    if let Some(u) = resp.get_mut("usage") {
        if !u.is_null() {
            normalize_usage_value(u);
        }
    }
    let Some(ch0) = resp
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .and_then(|a| a.first_mut())
    else {
        return;
    };
    let Some(msg) = ch0.get_mut("message").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(tr) = tool_resolver {
        if let Some(tcs) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
            tr.rewrite_tool_calls_array(tcs);
        }
    }
    if !matches!(profile, ModelStreamProfile::DeepSeekV41 | ModelStreamProfile::Glm) {
        return;
    }
    // Double-Parse Guard: if backend already produced structured tool_calls or reasoning_content, skip!
    if msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
        || msg
            .get("reasoning_content")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    {
        return;
    }
    let Some(raw_content) = msg.get("content").and_then(Value::as_str).map(str::to_string) else {
        return;
    };
    let needs_fsm = match profile {
        ModelStreamProfile::Glm => {
            raw_content.contains("<think>")
                || raw_content.contains("</think>")
                || raw_content.contains("<tool_call>")
                || raw_content.contains("<|user|>")
                || raw_content.contains("<|system|>")
                || raw_content.contains("<|observation|>")
        }
        _ => {
            raw_content.contains("<think>")
                || raw_content.contains("</think>")
                || raw_content.contains("｜DSML｜")
        }
    };
    if !needs_fsm {
        return;
    }
    let start_think = raw_content.contains("</think>") && !raw_content.contains("<think>");
    let mut fsm = match profile {
        ModelStreamProfile::Glm => ActiveFsm::Glm(GlmStreamFsm::new("ns".to_string(), start_think)),
        _ => ActiveFsm::Dsml(DsmlStreamFsm::new("ns".to_string(), start_think)),
    };
    let mut evs = fsm.push_text(&raw_content);
    evs.extend(fsm.finish());

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<(String, String, String)> = Vec::new();
    for ev in evs {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(t) => content.push_str(&t),
            StreamEvent::ToolCallStart { id, name, .. } => {
                calls.push((id, name, String::new()));
            }
            StreamEvent::ToolCallArguments {
                index,
                arguments_delta,
            } => {
                if let Some(c) = calls.get_mut(index) {
                    c.2.push_str(&arguments_delta);
                }
            }
        }
    }
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".to_string(), json!(reasoning));
    }
    msg.insert("content".to_string(), json!(content));
    if !calls.is_empty() {
        let tc_json: Vec<Value> = calls
            .into_iter()
            .map(|(id, name, arguments)| {
                json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": tool_resolver.map(|tr| tr.resolve_declared(&name)).unwrap_or(name), "arguments": arguments}
                })
            })
            .collect();
        msg.insert("tool_calls".to_string(), Value::Array(tc_json));
        if ch0.get("finish_reason").and_then(Value::as_str) == Some("stop") {
            if let Some(co) = ch0.as_object_mut() {
                co.insert("finish_reason".to_string(), json!("tool_calls"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsml_streams_param1_before_param2_arrives() {
        let mut fsm = DsmlStreamFsm::new("t1".to_string(), true);
        let full = "step1</think>Running\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"read_file\">\n\
            <｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";

        let p2_off = full.find("\"limit\"").unwrap();
        let mut seen_p1_early = false;
        let mut args = String::new();
        let mut off = 0usize;
        for ch in full.chars() {
            let s = ch.to_string();
            off += s.len();
            for ev in fsm.push_text(&s) {
                if let StreamEvent::ToolCallArguments { arguments_delta, .. } = ev {
                    args.push_str(&arguments_delta);
                    if off < p2_off && args.contains("\"path\": \"a.rs\"") {
                        seen_p1_early = true;
                    }
                }
            }
        }
        let _ = fsm.finish();
        assert!(seen_p1_early, "parameter 1 must flush immediately before parameter 2");
        let parsed: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(parsed["path"], "a.rs");
        assert_eq!(parsed["limit"], 10);
    }

    #[test]
    fn double_parse_guard_passes_through_native_tool_calls_untouched() {
        let mut proc = SseDeltaProcessor::new("req1".to_string(), ModelStreamProfile::DeepSeekV41);
        let native_chunk = json!({
            "id": "chatcmpl-1",
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_native_0",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{\"q\":\"<｜DSML｜ calls>\"}"}
                    }]
                },
                "finish_reason": null
            }]
        });
        let out = proc.process_chat_chunk(native_chunk.clone());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], native_chunk);
        assert!(proc.bypass_fsm, "native tool_calls MUST latch bypass_fsm=true");
    }

    #[test]
    fn usage_normalization_mirrors_cached_tokens() {
        let mut u = json!({"prompt_tokens": 1000, "completion_tokens": 50, "prompt_cache_hit_tokens": 950});
        normalize_usage_value(&mut u);
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 950);

        let mut u2 = json!({"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 920}});
        normalize_usage_value(&mut u2);
        assert_eq!(u2["prompt_cache_hit_tokens"], 920);
    }

    #[test]
    fn glm_streams_arg1_before_arg2_arrives() {
        let mut fsm = GlmStreamFsm::new("g1".to_string(), false);
        let full = "<think>Check weather</think>Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        let arg2_off = full.find("days").unwrap();
        let mut seen_arg1_early = false;
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_name = String::new();
        let mut args = String::new();
        let mut off = 0usize;
        for ch in full.chars() {
            let s = ch.to_string();
            off += s.len();
            for ev in fsm.push_text(&s) {
                match ev {
                    StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCallStart { name, .. } => tool_name = name,
                    StreamEvent::ToolCallArguments { arguments_delta, .. } => {
                        args.push_str(&arguments_delta);
                        if off < arg2_off && args.contains("\"city\": \"Tokyo\"") {
                            seen_arg1_early = true;
                        }
                    }
                }
            }
        }
        for ev in fsm.finish() {
            if let StreamEvent::ToolCallArguments { arguments_delta, .. } = ev {
                args.push_str(&arguments_delta);
            }
        }
        assert!(seen_arg1_early, "GLM arg 1 must flush immediately before arg 2 arrives");
        assert_eq!(reasoning, "Check weather");
        assert_eq!(content, "Sure.");
        assert_eq!(tool_name, "get_weather");
        let parsed: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(parsed["city"], "Tokyo");
        assert_eq!(parsed["days"], 3);
    }

    #[test]
    fn glm_double_parse_guard_and_non_stream() {
        let mut proc = SseDeltaProcessor::new("g2".to_string(), ModelStreamProfile::Glm);
        let native = json!({
            "id": "chatcmpl-g2",
            "choices": [{
                "index": 0,
                "delta": {"reasoning_content": "native thought"},
                "finish_reason": null
            }]
        });
        assert_eq!(proc.process_chat_chunk(native.clone()), vec![native]);
        assert!(proc.bypass_fsm);

        let mut resp = json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>plan</think><tool_call>run_sql<arg_key>query</arg_key><arg_value>SELECT 1</arg_value></tool_call><|observation|>"
                },
                "finish_reason": "stop"
            }]
        });
        normalize_non_stream_chat_response(&mut resp, ModelStreamProfile::Glm, None);
        assert_eq!(resp["choices"][0]["message"]["reasoning_content"], "plan");
        assert_eq!(resp["choices"][0]["message"]["content"], "");
        assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "run_sql");
        let args: Value = serde_json::from_str(
            resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].as_str().unwrap()
        ).unwrap();
        assert_eq!(args["query"], "SELECT 1");
    }

    #[test]
    fn tool_name_resolver_handles_mcp_and_ambiguity() {
        let req = json!({"tools": [
            {"type": "function", "function": {"name": "mcp__filesystem__read_file"}},
            {"type": "function", "function": {"name": "mcp__db__query"}},
            {"type": "function", "function": {"name": "mcp__search__query"}},
            {"type": "function", "function": {"name": "browser.open_tab"}}
        ]});
        let r = ToolNameResolver::from_openai_payload(&req);
        assert_eq!(r.resolve("read_file"), Some("mcp__filesystem__read_file"));
        assert_eq!(r.resolve("read-file"), Some("mcp__filesystem__read_file"));
        assert_eq!(r.resolve("filesystem.read_file"), Some("mcp__filesystem__read_file"));
        assert_eq!(r.resolve("open_tab"), Some("browser.open_tab"));
        assert_eq!(r.resolve("mcp__filesystem__read_file"), None);
        assert_eq!(r.resolve("query"), None);
        assert_eq!(r.resolve("db.query"), Some("mcp__db__query"));
    }

    #[test]
    fn sse_processor_rewrites_mcp_tool_aliases_in_both_native_and_fsm_streams() {
        let req = json!({
            "tools": [
                {"type": "function", "function": {"name": "mcp__fs__read_file"}}
            ]
        });
        let resolver = ToolNameResolver::from_request(&req);

        // 1. Native backend tool_calls (Double-Parse Guard bypass path)
        let mut p_native = SseDeltaProcessor::with_tool_resolver(
            "r1".to_string(),
            ModelStreamProfile::Glm,
            resolver.clone(),
        );
        let native_chunk = json!({
            "id": "c1",
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"x\"}"}
                    }]
                },
                "finish_reason": null
            }]
        });
        let out_native = p_native.process_chat_chunk(native_chunk);
        assert_eq!(
            out_native[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "mcp__fs__read_file"
        );

        // 2. GLM raw XML FSM path
        let mut p_fsm = SseDeltaProcessor::with_tool_resolver(
            "r2".to_string(),
            ModelStreamProfile::Glm,
            resolver,
        );
        let fsm_chunk = json!({
            "id": "c2",
            "choices": [{
                "index": 0,
                "delta": {"content": "<tool_call>fs.read_file<arg_key>path</arg_key><arg_value>x</arg_value></tool_call>"},
                "finish_reason": "stop"
            }]
        });
        let out_fsm = p_fsm.process_chat_chunk(fsm_chunk);
        let tc_name = out_fsm
            .iter()
            .find_map(|c| {
                c["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]
                    .as_str()
                    .map(str::to_string)
            })
            .expect("expected tool_call start chunk");
        assert_eq!(tc_name, "mcp__fs__read_file");
    }

    #[test]
    fn split_chunk_lazy_fsm_engagement_prevents_tag_leak() {
        let mut proc = SseDeltaProcessor::new("g3".to_string(), ModelStreamProfile::Glm);
        let mk = |text: &str, fin: Option<&str>| {
            json!({
                "id": "chatcmpl-g3",
                "choices": [{
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": fin
                }]
            })
        };
        let mut content = String::new();
        let mut tool_name = String::new();
        let mut tool_args = String::new();
        for chunk in [
            mk("Let me check <tool_", None),
            mk("call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>", Some("stop")),
        ] {
            for out in proc.process_chat_chunk(chunk) {
                let d = &out["choices"][0]["delta"];
                if let Some(c) = d.get("content").and_then(Value::as_str) {
                    content.push_str(c);
                }
                if let Some(tcs) = d.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(n) = tc["function"].get("name").and_then(Value::as_str) {
                            tool_name.push_str(n);
                        }
                        if let Some(a) = tc["function"].get("arguments").and_then(Value::as_str) {
                            tool_args.push_str(a);
                        }
                    }
                }
            }
        }
        assert_eq!(content, "Let me check ");
        assert!(!content.contains("<tool_"), "split <tool_call> tag must not leak into content");
        assert_eq!(tool_name, "get_weather");
        let parsed: Value = serde_json::from_str(&tool_args).unwrap();
        assert_eq!(parsed["city"], "Paris");

        // Also verify DeepSeekV41 split <think> tag across 2 chunks
        let mut ds = SseDeltaProcessor::new("ds3".to_string(), ModelStreamProfile::DeepSeekV41);
        let mut ds_content = String::new();
        let mut ds_reason = String::new();
        for chunk in [mk("Hi <thi", None), mk("nk>secret</think>done", Some("stop"))] {
            for out in ds.process_chat_chunk(chunk) {
                let d = &out["choices"][0]["delta"];
                if let Some(c) = d.get("content").and_then(Value::as_str) {
                    ds_content.push_str(c);
                }
                if let Some(r) = d.get("reasoning_content").and_then(Value::as_str) {
                    ds_reason.push_str(r);
                }
            }
        }
        assert_eq!(ds_reason, "secret");
        assert_eq!(ds_content, "Hi done");
    }
}
