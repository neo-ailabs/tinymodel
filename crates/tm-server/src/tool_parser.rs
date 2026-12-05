//! Template-selected streaming tool-call and `<think>` reasoning parser (`ARCHITECTURE.md` §6,
//! `04-strata-lessons.md` §4.4 & §5, `TESTING.md` L5).
//!
//! Supports all major model families:
//! - `ToolFormat::XmlFunction`: Qwen3.5 / Qwen3-Coder / Qwen3.6 / Qwen3.8
//!   (`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`)
//! - `ToolFormat::XmlJson`: Qwen2.5 / Qwen3 / Hermes / Nous
//!   (`<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>`)
//! - `ToolFormat::LlamaJson`: Llama-3.1/3.2 (`<|python_tag|>{"name": ..., "parameters": ...}` or bare JSON)
//!   and Mistral (`[TOOL_CALLS][{"name": ..., "arguments": {...}}]`).
//!
//! Guarantees strict **chunk-boundary invariance** across whole, 1-byte, 3-byte, 7-byte, and
//! every single byte split (`0..=N`), handles incomplete UTF-8 sequences without emitting spurious
//! `\u{FFFD}`, recovers gracefully on unclosed `<think>` without `</think>`, and sanitizes Python
//! `True` / `False` / `None` literals inside tool arguments.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tm_runtime::utf8_safe_emit_len;

use crate::types::ToolDefinition;

/// Tool-calling wire format selected automatically from the model's `chat_template`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolFormat {
    /// `<tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>` (Qwen3.5/3.6/3.8)
    XmlFunction,
    /// `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` (Qwen2.5 / Qwen3 / Hermes)
    XmlJson,
    /// `<|python_tag|>{"name":..., "parameters":...}`, `[TOOL_CALLS][...]`, or bare `{"name":...}`
    LlamaJson,
    /// No tool-call parsing (pure text + optional `<think>` extraction).
    None,
}

impl ToolFormat {
    /// Auto-selects parser mode from `tokenizer.chat_template` and model architecture (`ARCHITECTURE.md` §6).
    pub fn detect_from_template(chat_template: Option<&str>, arch: &str) -> Self {
        if let Some(tmpl) = chat_template {
            if tmpl.contains("<function=") && tmpl.contains("<parameter=") {
                return ToolFormat::XmlFunction;
            }
            if tmpl.contains("<tool_call>") {
                return ToolFormat::XmlJson;
            }
            if tmpl.contains("<|python_tag|>")
                || tmpl.contains("[TOOL_CALLS]")
                || tmpl.contains("\"parameters\": dictionary")
                || tmpl.contains("\"parameters\": ")
            {
                return ToolFormat::LlamaJson;
            }
        }
        if arch.starts_with("qwen35") || arch == "qwen4exp" {
            ToolFormat::XmlFunction
        } else if arch.starts_with("qwen") {
            ToolFormat::XmlJson
        } else if arch == "llama" || arch.starts_with("mistral") {
            ToolFormat::LlamaJson
        } else {
            ToolFormat::XmlJson
        }
    }
}

/// One parsed tool call with normalized JSON arguments string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub index: usize,
    pub name: String,
    pub arguments: Value,
}

/// Incremental event emitted by [`StreamingToolParser::feed_bytes`] / [`StreamingToolParser::finish`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ParseEvent {
    ReasoningDelta {
        text: String,
    },
    ContentDelta {
        text: String,
    },
    ToolCall {
        index: usize,
        name: String,
        arguments: Value,
    },
}

/// Canonicalized event sequence obtained by coalescing adjacent `ReasoningDelta` and `ContentDelta`
/// events (used by L5 corpus slice tests to assert exact chunk-invariance).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalEvent {
    Reasoning {
        text: String,
    },
    Content {
        text: String,
    },
    ToolCall {
        index: usize,
        name: String,
        arguments: Value,
    },
}

/// Coalesces adjacent text/reasoning deltas while preserving exact ordering with tool calls.
pub fn coalesce_events(events: &[ParseEvent]) -> Vec<CanonicalEvent> {
    let mut out: Vec<CanonicalEvent> = Vec::new();
    for ev in events {
        match ev {
            ParseEvent::ReasoningDelta { text } => {
                if text.is_empty() {
                    continue;
                }
                if let Some(CanonicalEvent::Reasoning { text: prev }) = out.last_mut() {
                    prev.push_str(text);
                } else {
                    out.push(CanonicalEvent::Reasoning { text: text.clone() });
                }
            }
            ParseEvent::ContentDelta { text } => {
                if text.is_empty() {
                    continue;
                }
                if let Some(CanonicalEvent::Content { text: prev }) = out.last_mut() {
                    prev.push_str(text);
                } else {
                    out.push(CanonicalEvent::Content { text: text.clone() });
                }
            }
            ParseEvent::ToolCall {
                index,
                name,
                arguments,
            } => {
                out.push(CanonicalEvent::ToolCall {
                    index: *index,
                    name: name.clone(),
                    arguments: arguments.clone(),
                });
            }
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolBlockKind {
    XmlTag,
    BareXmlFunction,
    LlamaPythonTag,
    MistralArray,
    BareJsonObject,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParserState {
    InThink,
    /// Consumes optional `\n` newlines immediately after `</think>` deterministically across chunks.
    AfterThinkNewlines,
    Text,
    InTool {
        kind: ToolBlockKind,
        raw: String,
    },
}

/// Parameter JSON Schema lookup (`tool_name -> param_name -> json_schema_type`).
pub type ToolParamSchemas = HashMap<String, HashMap<String, String>>;

pub fn extract_param_schemas(tools: Option<&[ToolDefinition]>) -> ToolParamSchemas {
    let mut map = ToolParamSchemas::new();
    let Some(tools) = tools else {
        return map;
    };
    for t in tools {
        let mut props_map = HashMap::new();
        if let Some(props) = t
            .function
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in props {
                if let Some(ty) = v.get("type").and_then(|x| x.as_str()) {
                    props_map.insert(k.clone(), ty.to_string());
                }
            }
        }
        map.insert(t.function.name.clone(), props_map);
    }
    map
}

/// Chunk-invariant streaming parser for `<think>` reasoning and XML/JSON/Llama tool calls.
pub struct StreamingToolParser {
    format: ToolFormat,
    state: ParserState,
    utf8_pending: Vec<u8>,
    buf: String,
    next_tool_index: usize,
    schemas: ToolParamSchemas,
    /// Tracks whether any non-whitespace visible content has been emitted yet (used for bare Llama JSON).
    saw_visible_content: bool,
}

impl StreamingToolParser {
    pub fn new(format: ToolFormat, initial_in_think: bool, schemas: ToolParamSchemas) -> Self {
        Self {
            format,
            state: if initial_in_think {
                ParserState::InThink
            } else {
                ParserState::Text
            },
            utf8_pending: Vec::with_capacity(16),
            buf: String::with_capacity(256),
            next_tool_index: 0,
            schemas,
            saw_visible_content: false,
        }
    }

    pub fn format(&self) -> ToolFormat {
        self.format
    }

    /// Feeds raw bytes from one or more decoded tokens and emits any newly finalized events.
    pub fn feed_bytes(&mut self, chunk: &[u8]) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        if chunk.is_empty() {
            return events;
        }
        self.utf8_pending.extend_from_slice(chunk);
        let safe = utf8_safe_emit_len(&self.utf8_pending);
        if safe == 0 {
            return events;
        }
        let decoded = String::from_utf8_lossy(&self.utf8_pending[..safe]).into_owned();
        self.utf8_pending.drain(..safe);
        self.buf.push_str(&decoded);
        self.pump(&mut events, false);
        events
    }

    /// Flushes all remaining buffered bytes/tags at EOS or stop condition.
    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut events = Vec::new();
        if !self.utf8_pending.is_empty() {
            let rem = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.buf.push_str(&rem);
        }
        self.pump(&mut events, true);
        events
    }

    fn text_markers(&self) -> &'static [&'static str] {
        match self.format {
            ToolFormat::XmlFunction => &["<think>", "<tool_call>", "<function="],
            ToolFormat::XmlJson => &["<think>", "<tool_call>"],
            ToolFormat::LlamaJson => &["<think>", "<|python_tag|>", "[TOOL_CALLS]", "{\"name\""],
            ToolFormat::None => &["<think>"],
        }
    }

    fn emit_content(&mut self, events: &mut Vec<ParseEvent>, text: &str) {
        if text.is_empty() {
            return;
        }
        if !self.saw_visible_content && text.chars().any(|c| !c.is_whitespace()) {
            self.saw_visible_content = true;
        }
        events.push(ParseEvent::ContentDelta {
            text: text.to_string(),
        });
    }

    fn pump(&mut self, events: &mut Vec<ParseEvent>, is_eof: bool) {
        loop {
            match &self.state {
                ParserState::InThink => {
                    if let Some(pos) = self.buf.find("</think>") {
                        let before = self.buf[..pos].to_string();
                        if !before.is_empty() {
                            events.push(ParseEvent::ReasoningDelta { text: before });
                        }
                        self.buf.drain(..pos + "</think>".len());
                        self.state = ParserState::AfterThinkNewlines;
                        continue;
                    }
                    if is_eof {
                        if !self.buf.is_empty() {
                            let rem = std::mem::take(&mut self.buf);
                            events.push(ParseEvent::ReasoningDelta { text: rem });
                        }
                        break;
                    }
                    let hold = longest_prefix_suffix(&self.buf, &["</think>"]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let piece = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(ParseEvent::ReasoningDelta { text: piece });
                    }
                    break;
                }
                ParserState::AfterThinkNewlines => {
                    let trim_n = self
                        .buf
                        .bytes()
                        .take_while(|&b| b == b'\n' || b == b'\r')
                        .count();
                    if trim_n > 0 {
                        self.buf.drain(..trim_n);
                    }
                    if !self.buf.is_empty() || is_eof {
                        self.state = ParserState::Text;
                        continue;
                    }
                    break;
                }
                ParserState::Text => {
                    let markers = self.text_markers();
                    let mut earliest: Option<(usize, &str)> = None;
                    for &m in markers {
                        if let Some(pos) = self.buf.find(m) {
                            // For bare `{"name"`, avoid false triggers mid-sentence if prose already started
                            // unless it starts at a line boundary or after whitespace.
                            if m == "{\"name\"" && pos > 0 {
                                let prev = self.buf.as_bytes()[pos - 1];
                                if self.saw_visible_content
                                    && prev != b'\n'
                                    && prev != b'\r'
                                    && prev != b' '
                                    && prev != b'\t'
                                {
                                    continue;
                                }
                            }
                            if earliest.is_none_or(|(best, _)| pos < best) {
                                earliest = Some((pos, m));
                            }
                        }
                    }

                    if let Some((pos, marker)) = earliest {
                        let before = self.buf[..pos].to_string();
                        self.emit_content(events, &before);
                        self.buf.drain(..pos);

                        match marker {
                            "<think>" => {
                                self.buf.drain(.."<think>".len());
                                // Consume single optional leading newline after `<think>`? No, preserve exact think body.
                                self.state = ParserState::InThink;
                            }
                            "<tool_call>" => {
                                self.buf.drain(.."<tool_call>".len());
                                self.state = ParserState::InTool {
                                    kind: ToolBlockKind::XmlTag,
                                    raw: String::new(),
                                };
                            }
                            "<function=" => {
                                self.state = ParserState::InTool {
                                    kind: ToolBlockKind::BareXmlFunction,
                                    raw: String::new(),
                                };
                            }
                            "<|python_tag|>" => {
                                self.buf.drain(.."<|python_tag|>".len());
                                self.state = ParserState::InTool {
                                    kind: ToolBlockKind::LlamaPythonTag,
                                    raw: String::new(),
                                };
                            }
                            "[TOOL_CALLS]" => {
                                self.buf.drain(.." [TOOL_CALLS]".len() - 1);
                                self.state = ParserState::InTool {
                                    kind: ToolBlockKind::MistralArray,
                                    raw: String::new(),
                                };
                            }
                            "{\"name\"" => {
                                self.state = ParserState::InTool {
                                    kind: ToolBlockKind::BareJsonObject,
                                    raw: String::new(),
                                };
                            }
                            _ => unreachable!(),
                        }
                        continue;
                    }

                    if is_eof {
                        if !self.buf.is_empty() {
                            let rem = std::mem::take(&mut self.buf);
                            self.emit_content(events, &rem);
                        }
                        break;
                    }

                    let hold = longest_prefix_suffix(&self.buf, markers);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let piece = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_content(events, &piece);
                    }
                    break;
                }
                ParserState::InTool { .. } => {
                    // Move pending `self.buf` into `raw` and check for block completion.
                    let (finished_body, kind_clone, leftover) = {
                        let ParserState::InTool { kind, raw } = &mut self.state else {
                            unreachable!()
                        };
                        if !self.buf.is_empty() {
                            raw.push_str(&self.buf);
                            self.buf.clear();
                        }
                        match kind {
                            ToolBlockKind::XmlTag => {
                                if let Some(end_idx) =
                                    find_closing_tag_outside_strings(raw, "</tool_call>")
                                {
                                    let body = raw[..end_idx].to_string();
                                    let rest = raw[end_idx + "</tool_call>".len()..].to_string();
                                    (Some(body), kind.clone(), rest)
                                } else if is_eof {
                                    let body = std::mem::take(raw);
                                    (Some(body), kind.clone(), String::new())
                                } else {
                                    (None, kind.clone(), String::new())
                                }
                            }
                            ToolBlockKind::BareXmlFunction => {
                                if let Some(end_idx) = raw.find("</function>") {
                                    let end_after = end_idx + "</function>".len();
                                    let body = raw[..end_after].to_string();
                                    let rest = raw[end_after..].to_string();
                                    (Some(body), kind.clone(), rest)
                                } else if is_eof {
                                    let body = std::mem::take(raw);
                                    (Some(body), kind.clone(), String::new())
                                } else {
                                    (None, kind.clone(), String::new())
                                }
                            }
                            ToolBlockKind::LlamaPythonTag | ToolBlockKind::BareJsonObject => {
                                if let Some(end_idx) = find_balanced_json_end(raw, b'{', b'}') {
                                    let body = raw[..=end_idx].to_string();
                                    let rest = raw[end_idx + 1..].to_string();
                                    (Some(body), kind.clone(), rest)
                                } else if is_eof {
                                    let body = std::mem::take(raw);
                                    (Some(body), kind.clone(), String::new())
                                } else {
                                    (None, kind.clone(), String::new())
                                }
                            }
                            ToolBlockKind::MistralArray => {
                                let trimmed = raw.trim_start();
                                let close = if trimmed.starts_with('[') {
                                    find_balanced_json_end(raw, b'[', b']')
                                } else if trimmed.starts_with('{') {
                                    find_balanced_json_end(raw, b'{', b'}')
                                } else {
                                    None
                                };
                                if let Some(end_idx) = close {
                                    let body = raw[..=end_idx].to_string();
                                    let rest = raw[end_idx + 1..].to_string();
                                    (Some(body), kind.clone(), rest)
                                } else if is_eof {
                                    let body = std::mem::take(raw);
                                    (Some(body), kind.clone(), String::new())
                                } else {
                                    (None, kind.clone(), String::new())
                                }
                            }
                        }
                    };

                    if let Some(body) = finished_body {
                        self.state = ParserState::Text;
                        // Strip single trailing newline between adjacent tool calls only if next is tool call?
                        // Keep exact `leftover` in `self.buf` so prose after a tool call is preserved verbatim!
                        self.buf = leftover;
                        self.finalize_tool_block(&kind_clone, &body, events);
                        continue;
                    }
                    break;
                }
            }
        }
    }

    fn finalize_tool_block(
        &mut self,
        kind: &ToolBlockKind,
        body: &str,
        events: &mut Vec<ParseEvent>,
    ) {
        let parsed = match kind {
            ToolBlockKind::XmlTag => {
                if self.format == ToolFormat::XmlFunction || body.contains("<function=") {
                    parse_xml_function_calls(body, &self.schemas)
                } else {
                    parse_json_tool_calls(body)
                }
            }
            ToolBlockKind::BareXmlFunction => parse_xml_function_calls(body, &self.schemas),
            ToolBlockKind::LlamaPythonTag
            | ToolBlockKind::MistralArray
            | ToolBlockKind::BareJsonObject => parse_json_tool_calls(body),
        };

        if parsed.is_empty() {
            // Malformed / non-tool block (e.g., prose that happened to contain `{"name"`):
            // recover gracefully as visible content instead of dropping user output!
            let fallback = match kind {
                ToolBlockKind::XmlTag => format!("<tool_call>{body}</tool_call>"),
                ToolBlockKind::LlamaPythonTag => format!("<|python_tag|>{body}"),
                ToolBlockKind::MistralArray => format!("[TOOL_CALLS]{body}"),
                ToolBlockKind::BareXmlFunction | ToolBlockKind::BareJsonObject => body.to_string(),
            };
            self.emit_content(events, &fallback);
            return;
        }

        for (name, args) in parsed {
            let idx = self.next_tool_index;
            self.next_tool_index += 1;
            events.push(ParseEvent::ToolCall {
                index: idx,
                name,
                arguments: args,
            });
        }
    }
}

/// Longest suffix length of `buf` that is a strict prefix of any marker in `markers`
/// (always guaranteed to lie on a UTF-8 char boundary because all markers are ASCII).
fn longest_prefix_suffix(buf: &str, markers: &[&str]) -> usize {
    let max_m = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    if max_m <= 1 || buf.is_empty() {
        return 0;
    }
    let bytes = buf.as_bytes();
    let max_check = bytes.len().min(max_m - 1);
    for len in (1..=max_check).rev() {
        let suf = &bytes[bytes.len() - len..];
        if markers
            .iter()
            .any(|m| m.len() > len && m.as_bytes().starts_with(suf))
        {
            return len;
        }
    }
    0
}

/// Finds `closing_tag` (e.g. `</tool_call>`) outside double-quoted JSON strings so a tool
/// argument string containing literal `"</tool_call>"` does not prematurely close the XML block!
fn find_closing_tag_outside_strings(s: &str, closing_tag: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let tag = closing_tag.as_bytes();
    if tag.len() > bytes.len() {
        return None;
    }
    // Only track JSON quotes if the block looks like JSON (starts with `{` or `[` after trim).
    let trimmed = s.trim_start();
    let is_json_body = trimmed.starts_with('{') || trimmed.starts_with('[');
    if !is_json_body {
        return s.find(closing_tag);
    }

    let mut in_str = false;
    let mut esc = false;
    let mut i = 0usize;
    while i + tag.len() <= bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if &bytes[i..i + tag.len()] == tag {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Finds the byte index of the closing delimiter (`}` or `]`) matching the first opening
/// delimiter (`{` or `[`), respecting double-quoted JSON strings and backslash escapes.
fn find_balanced_json_end(s: &str, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut started = false;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
            continue;
        }
        if b == open {
            depth += 1;
            started = true;
        } else if b == close && started {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// Replaces Python boolean/null literals (`True` -> `true`, `False` -> `false`, `None` -> `null`)
/// outside quoted JSON strings (`04-strata-lessons.md` §5).
pub fn sanitize_python_json_literals(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() + 8);
    let mut i = 0usize;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            // Preserve valid UTF-8 chars cleanly
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        let prev_ident = i > 0 && is_ident_byte(bytes[i - 1]);
        if !prev_ident {
            let rem = &input[i..];
            if rem.starts_with("True") && !rem.as_bytes().get(4).is_some_and(|&c| is_ident_byte(c))
            {
                out.push_str("true");
                i += 4;
                continue;
            }
            if rem.starts_with("False") && !rem.as_bytes().get(5).is_some_and(|&c| is_ident_byte(c))
            {
                out.push_str("false");
                i += 5;
                continue;
            }
            if rem.starts_with("None") && !rem.as_bytes().get(4).is_some_and(|&c| is_ident_byte(c))
            {
                out.push_str("null");
                i += 4;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn parse_json_tool_calls(body: &str) -> Vec<(String, Value)> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let sanitized = sanitize_python_json_literals(trimmed);
    let val: Value = match serde_json::from_str(&sanitized) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    match val {
        Value::Object(obj) => {
            if let Some(call) = extract_call_from_obj(&obj) {
                out.push(call);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if let Value::Object(obj) = item
                    && let Some(call) = extract_call_from_obj(&obj)
                {
                    out.push(call);
                }
            }
        }
        _ => {}
    }
    out
}

fn extract_call_from_obj(obj: &Map<String, Value>) -> Option<(String, Value)> {
    let name = obj.get("name")?.as_str()?.to_string();
    let raw_args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let args = match raw_args {
        Value::String(s) => {
            let san = sanitize_python_json_literals(s.trim());
            serde_json::from_str::<Value>(&san).unwrap_or(Value::String(s))
        }
        other => other,
    };
    Some((name, args))
}

fn parse_xml_function_calls(body: &str, schemas: &ToolParamSchemas) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(fn_start) = rest.find("<function=") {
        let after_eq = &rest[fn_start + "<function=".len()..];
        let Some(gt_idx) = after_eq.find('>') else {
            break;
        };
        let fn_name = after_eq[..gt_idx].trim().to_string();
        let after_open = &after_eq[gt_idx + 1..];
        let (fn_body, next_rest) = if let Some(end_idx) = after_open.find("</function>") {
            (
                &after_open[..end_idx],
                &after_open[end_idx + "</function>".len()..],
            )
        } else {
            (after_open, "")
        };

        let param_schema = schemas.get(&fn_name);
        let mut args = Map::new();
        let mut p_rest = fn_body;
        while let Some(p_start) = p_rest.find("<parameter=") {
            let p_after = &p_rest[p_start + "<parameter=".len()..];
            let Some(p_gt) = p_after.find('>') else {
                break;
            };
            let p_name = p_after[..p_gt].trim().to_string();
            let val_start = &p_after[p_gt + 1..];
            let (raw_val, rem_p) = if let Some(p_end) = val_start.find("</parameter>") {
                (
                    &val_start[..p_end],
                    &val_start[p_end + "</parameter>".len()..],
                )
            } else {
                (val_start, "")
            };
            // Strip the single leading & trailing newline injected by Qwen3.5's XML template
            let val_trimmed = strip_single_edge_newlines(raw_val);
            let schema_type = param_schema
                .and_then(|m| m.get(&p_name))
                .map(String::as_str);
            args.insert(p_name, coerce_xml_param_value(val_trimmed, schema_type));
            p_rest = rem_p;
        }
        out.push((fn_name, Value::Object(args)));
        rest = next_rest;
    }
    out
}

fn strip_single_edge_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn coerce_xml_param_value(raw: &str, schema_type: Option<&str>) -> Value {
    if schema_type == Some("string") {
        return Value::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Value::String(String::new());
    }
    let sanitized = sanitize_python_json_literals(trimmed);
    match schema_type {
        Some("boolean") | Some("integer") | Some("number") | Some("object") | Some("array") => {
            serde_json::from_str::<Value>(&sanitized)
                .unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            // Auto-coerce typed JSON scalars/containers (True/False/None/numbers/objects/arrays),
            // leaving plain strings untouched.
            if matches!(sanitized.as_str(), "true" | "false" | "null")
                || sanitized.starts_with('{')
                || sanitized.starts_with('[')
                || sanitized.parse::<i64>().is_ok()
                || sanitized.parse::<f64>().is_ok()
            {
                serde_json::from_str::<Value>(&sanitized)
                    .unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

/// Convenience helper: parses a complete response buffer at once and returns canonical events.
pub fn parse_tool_calls_complete(
    text: &str,
    format: ToolFormat,
    initial_in_think: bool,
    schemas: ToolParamSchemas,
) -> Vec<CanonicalEvent> {
    let mut parser = StreamingToolParser::new(format, initial_in_think, schemas);
    let mut evs = parser.feed_bytes(text.as_bytes());
    evs.extend(parser.finish());
    coalesce_events(&evs)
}
