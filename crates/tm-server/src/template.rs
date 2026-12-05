//! HuggingFace-compatible Jinja2 chat template renderer powered by `minijinja` + `pycompat`
//! (`F-21`, `ARCHITECTURE.md` §6, `04-strata-lessons.md` §5).
//!
//! Key guarantees:
//! - Normalizes `\r\n` -> `\n` in template source (`04-strata-lessons.md` §5: CRLF breaks Jinja!).
//! - Custom `tojson` filter matching Python `json.dumps(..., ensure_ascii=False)` spacing (`", "` / `": "`)
//!   and optional `indent=N` pretty printing while preserving JSON key insertion order.
//! - Normalizes OpenAI JSON-string `tool_calls[].function.arguments` into JSON objects so templates
//!   expecting mappings (`Llama-3.2`, `Qwen2.5`, `Qwen3`, `Qwen3.5`) match HuggingFace character-for-character.
//! - Normalizes out-of-order `role: "tool"` messages against preceding `assistant.tool_calls` IDs.

use std::collections::HashMap;

use minijinja::value::Kwargs;
use minijinja::{Environment, Error, ErrorKind, Value as JValue};
use serde_json::{Map, Value as JsonValue};
use thiserror::Error;
use tm_gguf::GgufFile;

use crate::tool_parser::ToolFormat;
use crate::types::{ChatMessage, MessageContent, ToolDefinition};

#[derive(Debug, Error)]
pub enum TemplateError {
    #[error("failed to compile chat template: {0}")]
    Compile(String),
    #[error("failed to render chat template: {0}")]
    Render(String),
}

const FALLBACK_CHATML: &str = "{%- for message in messages %}\
{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}\
{%- endfor %}\
{%- if add_generation_prompt %}\
{{- '<|im_start|>assistant\\n' }}\
{%- endif %}";

const FALLBACK_LLAMA3: &str = "{{- bos_token }}\
{%- for message in messages %}\
{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] + '<|eot_id|>' }}\
{%- endfor %}\
{%- if add_generation_prompt %}\
{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\
{%- endif %}";

const FALLBACK_GEMMA: &str = "{{- bos_token }}\
{%- for message in messages %}\
{%- set role = 'model' if message['role'] == 'assistant' else message['role'] %}\
{{- '<start_of_turn>' + role + '\\n' + message['content'] + '<end_of_turn>\\n' }}\
{%- endfor %}\
{%- if add_generation_prompt %}\
{{- '<start_of_turn>model\\n' }}\
{%- endif %}";

/// Formatting helper that matches Python's `json.dumps(v, ensure_ascii=False, indent=indent)`.
fn format_python_json(val: &JsonValue, indent: Option<usize>, depth: usize, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => out.push_str(&n.to_string()),
        JsonValue::String(s) => {
            if let Ok(enc) = serde_json::to_string(s) {
                out.push_str(&enc);
            } else {
                out.push_str("\"\"");
            }
        }
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(ind * (depth + 1)) {
                        out.push(' ');
                    }
                }
                format_python_json(item, indent, depth + 1, out);
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..(ind * depth) {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(ind * (depth + 1)) {
                        out.push(' ');
                    }
                }
                if let Ok(enc_k) = serde_json::to_string(k) {
                    out.push_str(&enc_k);
                } else {
                    out.push_str("\"\"");
                }
                out.push_str(": ");
                format_python_json(v, indent, depth + 1, out);
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..(ind * depth) {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
}

fn hf_tojson_filter(value: JValue, kwargs: Kwargs) -> Result<JValue, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;

    let mut json_val: JsonValue = serde_json::to_value(&value).map_err(|e| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson serialization failed: {e}"),
        )
    })?;
    if sort_keys == Some(true) {
        sort_json_keys_recursive(&mut json_val);
    }
    let mut out = String::new();
    format_python_json(&json_val, indent, 0, &mut out);
    Ok(JValue::from_safe_string(out))
}

fn json_to_jvalue(v: &JsonValue) -> JValue {
    match v {
        JsonValue::Null => JValue::from(()),
        JsonValue::Bool(b) => JValue::from(*b),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                JValue::from(i)
            } else if let Some(u) = n.as_u64() {
                JValue::from(u)
            } else {
                JValue::from(n.as_f64().unwrap_or(0.0))
            }
        }
        JsonValue::String(s) => JValue::from(s.as_str()),
        JsonValue::Array(arr) => JValue::from(arr.iter().map(json_to_jvalue).collect::<Vec<_>>()),
        JsonValue::Object(map) => {
            JValue::from_pairs(map.iter().map(|(k, val)| (k.clone(), json_to_jvalue(val))))
        }
    }
}

fn sort_json_keys_recursive(val: &mut JsonValue) {
    match val {
        JsonValue::Array(arr) => {
            for item in arr {
                sort_json_keys_recursive(item);
            }
        }
        JsonValue::Object(map) => {
            let mut entries: Vec<(String, JsonValue)> = std::mem::take(map).into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            for (k, mut v) in entries {
                sort_json_keys_recursive(&mut v);
                map.insert(k, v);
            }
        }
        _ => {}
    }
}

/// Rewrites HuggingFace `transformers` custom `{% generation %}` / `{% endgeneration %}`
/// assistant-mask extension blocks into inference-equivalent `{% if true %}` / `{% endif %}`
/// statements while preserving exact `{%-` / `-%}` whitespace-trimming modifiers and leaving
/// all other statements (e.g. `{%- if add_generation_prompt -%}`) untouched.
fn rewrite_hf_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(open) = rest.find("{%") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("%}") else {
            out.push_str(&rest[open..]);
            return out;
        };
        let raw_inner = &after_open[..close];
        let (left_dash, s1) = if let Some(stripped) = raw_inner.strip_prefix('-') {
            ("-", stripped)
        } else {
            ("", raw_inner)
        };
        let (right_dash, s2) = if let Some(stripped) = s1.strip_suffix('-') {
            ("-", stripped)
        } else {
            ("", s1)
        };
        match s2.trim() {
            "generation" => {
                out.push_str("{%");
                out.push_str(left_dash);
                out.push_str(" if true ");
                out.push_str(right_dash);
                out.push_str("%}");
            }
            "endgeneration" => {
                out.push_str("{%");
                out.push_str(left_dash);
                out.push_str(" endif ");
                out.push_str(right_dash);
                out.push_str("%}");
            }
            _ => {
                out.push_str(&rest[open..open + 2 + close + 2]);
            }
        }
        rest = &after_open[close + 2..];
    }
    out.push_str(rest);
    out
}

/// Renders HuggingFace `tokenizer.chat_template` strings with deterministic Python-compatible semantics.
pub struct ChatTemplateEngine {
    source: String,
    bos_token: String,
    eos_token: String,
    tool_format: ToolFormat,
    default_date_string: Option<String>,
}

impl ChatTemplateEngine {
    /// Builds a template engine from a GGUF file's `tokenizer.chat_template` (or a clean fallback).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, TemplateError> {
        let arch = gguf
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let raw_tmpl = gguf
            .get_meta("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        let lookup_tok = |key: &str| -> String {
            let Some(id) = gguf.get_meta(key).and_then(|v| v.as_u32()) else {
                return String::new();
            };
            if let Some((_, mut it)) = gguf.string_array_iter("tokenizer.ggml.tokens") {
                it.nth(id as usize).unwrap_or("").to_string()
            } else {
                String::new()
            }
        };
        let bos_token = lookup_tok("tokenizer.ggml.bos_token_id");
        let eos_token = lookup_tok("tokenizer.ggml.eos_token_id");

        let source = raw_tmpl.unwrap_or_else(|| fallback_template_for_arch(arch).to_string());
        Self::new(source, bos_token, eos_token, arch)
    }

    /// Creates an engine from explicit template source and special tokens.
    pub fn new(
        template_source: impl Into<String>,
        bos_token: impl Into<String>,
        eos_token: impl Into<String>,
        arch: &str,
    ) -> Result<Self, TemplateError> {
        // Normalize CRLF -> LF (`04-strata-lessons.md` §5: CRLF breaks Jinja templates)
        // and rewrite HF `{% generation %}` / `{% endgeneration %}` assistant-mask blocks.
        let normalized = rewrite_hf_generation_tags(&template_source.into().replace("\r\n", "\n"));
        let tool_format = ToolFormat::detect_from_template(Some(&normalized), arch);
        let engine = Self {
            source: normalized,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
            tool_format,
            default_date_string: None,
        };
        // Validate syntax up front so broken templates fail fast at startup (Rule #6).
        let _ = engine.build_env()?;
        Ok(engine)
    }

    /// Overrides the `date_string` / `strftime_now` value (used for deterministic golden testing).
    pub fn with_date_string(mut self, date_string: impl Into<String>) -> Self {
        self.default_date_string = Some(date_string.into());
        self
    }

    pub fn tool_format(&self) -> ToolFormat {
        self.tool_format
    }

    pub fn template_source(&self) -> &str {
        &self.source
    }

    fn build_env(&self) -> Result<Environment<'_>, TemplateError> {
        let mut env = Environment::new();
        let syntax = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| TemplateError::Compile(e.to_string()))?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", hf_tojson_filter);
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        let fixed_date = self
            .default_date_string
            .clone()
            .unwrap_or_else(|| "05 Dec 2026".to_string());
        env.add_function("strftime_now", move |_fmt: String| fixed_date.clone());
        env.add_template("chat", &self.source)
            .map_err(|e| TemplateError::Compile(e.to_string()))?;
        Ok(env)
    }

    /// Renders `messages` and optional `tools` into a model prompt string.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Result<String, TemplateError> {
        let env = self.build_env()?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| TemplateError::Compile(e.to_string()))?;

        let norm_msgs = normalize_messages_for_jinja(messages);
        let tools_val = match tools {
            Some(t) if !t.is_empty() => serde_json::to_value(t)
                .map_err(|e| TemplateError::Render(format!("tools serialize error: {e}")))?,
            _ => JsonValue::Null,
        };

        let mut ctx = Map::new();
        ctx.insert("messages".into(), JsonValue::Array(norm_msgs));
        ctx.insert(
            "add_generation_prompt".into(),
            JsonValue::Bool(add_generation_prompt),
        );
        ctx.insert(
            "bos_token".into(),
            JsonValue::String(self.bos_token.clone()),
        );
        ctx.insert(
            "eos_token".into(),
            JsonValue::String(self.eos_token.clone()),
        );
        if !tools_val.is_null() {
            ctx.insert("tools".into(), tools_val);
        }
        if let Some(think) = enable_thinking {
            ctx.insert("enable_thinking".into(), JsonValue::Bool(think));
        }
        if let Some(ref ds) = self.default_date_string {
            ctx.insert("date_string".into(), JsonValue::String(ds.clone()));
        }

        tmpl.render(json_to_jvalue(&JsonValue::Object(ctx)))
            .map_err(|e| TemplateError::Render(e.to_string()))
    }
}

/// Returns `true` if a rendered prompt already opened `<think>` at the end of the assistant header
/// (e.g. `Qwen3.5` with `enable_thinking=true` ends with `<|im_start|>assistant\n<think>\n`).
pub fn prompt_opens_think(rendered_prompt: &str) -> bool {
    let trimmed = rendered_prompt.trim_end_matches(['\n', ' ', '\t']);
    trimmed.ends_with("<think>")
}

fn fallback_template_for_arch(arch: &str) -> &'static str {
    if arch.starts_with("gemma") {
        FALLBACK_GEMMA
    } else if arch == "llama" {
        FALLBACK_LLAMA3
    } else {
        FALLBACK_CHATML
    }
}

/// Normalizes OpenAI `ChatMessage` turns before Jinja2 rendering:
/// 1. Reorders contiguous `role == "tool"` batches to match the preceding `assistant.tool_calls` ID
///    order (mitigating Anthropic/OpenAI client `tool_result` ordering mismatches, `04-strata-lessons.md` §5).
/// 2. Parses JSON-string `tool_calls[].function.arguments` into JSON objects so HF templates expecting
///    `arguments is mapping` (`Qwen3.5`, `Llama-3.2`, `Qwen2.5`) render cleanly without double-escaping.
/// 3. Converts `content: None` to `""`.
pub fn normalize_messages_for_jinja(messages: &[ChatMessage]) -> Vec<JsonValue> {
    // Reorder contiguous `role == "tool"` runs against the immediately preceding assistant `tool_calls` IDs.
    let mut reordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut i = 0usize;
    while i < messages.len() {
        if messages[i].role == "tool" {
            let start = i;
            while i < messages.len() && messages[i].role == "tool" {
                i += 1;
            }
            let tool_run = &messages[start..i];
            if let Some(prev_asst) = reordered.last().copied().filter(|m| m.role == "assistant")
                && let Some(ref calls) = prev_asst.tool_calls
                && tool_run.len() > 1
            {
                let order: HashMap<&str, usize> = calls
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !c.id.is_empty())
                    .map(|(idx, c)| (c.id.as_str(), idx))
                    .collect();
                if !order.is_empty() {
                    let mut indexed: Vec<(usize, usize, &ChatMessage)> = tool_run
                        .iter()
                        .enumerate()
                        .map(|(orig_i, m)| {
                            let rank = m
                                .tool_call_id
                                .as_deref()
                                .and_then(|id| order.get(id).copied())
                                .unwrap_or(usize::MAX);
                            (rank, orig_i, m)
                        })
                        .collect();
                    indexed.sort_by_key(|&(rank, orig_i, _)| (rank, orig_i));
                    for (_, _, m) in indexed {
                        reordered.push(m);
                    }
                    continue;
                }
            }
            for m in tool_run {
                reordered.push(m);
            }
        } else {
            reordered.push(&messages[i]);
            i += 1;
        }
    }

    reordered
        .into_iter()
        .map(|msg| {
            let mut obj = Map::new();
            obj.insert("role".into(), JsonValue::String(msg.role.clone()));
            let content_val = match &msg.content {
                Some(MessageContent::Text(s)) => JsonValue::String(s.clone()),
                Some(MessageContent::Parts(parts)) => JsonValue::Array(parts.clone()),
                None => JsonValue::String(String::new()),
            };
            obj.insert("content".into(), content_val);
            if let Some(ref name) = msg.name {
                obj.insert("name".into(), JsonValue::String(name.clone()));
            }
            if let Some(ref tid) = msg.tool_call_id {
                obj.insert("tool_call_id".into(), JsonValue::String(tid.clone()));
            }
            if let Some(ref rc) = msg.reasoning_content {
                obj.insert("reasoning_content".into(), JsonValue::String(rc.clone()));
            }
            if let Some(ref tcs) = msg.tool_calls {
                let norm_tcs: Vec<JsonValue> = tcs
                    .iter()
                    .map(|tc| {
                        let parsed_args = match &tc.function.arguments {
                            JsonValue::String(s) => serde_json::from_str::<JsonValue>(s)
                                .ok()
                                .filter(|v| v.is_object())
                                .unwrap_or_else(|| JsonValue::String(s.clone())),
                            other => other.clone(),
                        };
                        let mut fn_obj = Map::new();
                        fn_obj.insert("name".into(), JsonValue::String(tc.function.name.clone()));
                        fn_obj.insert("arguments".into(), parsed_args);

                        let mut tc_obj = Map::new();
                        if !tc.id.is_empty() {
                            tc_obj.insert("id".into(), JsonValue::String(tc.id.clone()));
                        }
                        tc_obj.insert("type".into(), JsonValue::String(tc.kind.clone()));
                        tc_obj.insert("function".into(), JsonValue::Object(fn_obj));
                        JsonValue::Object(tc_obj)
                    })
                    .collect();
                obj.insert("tool_calls".into(), JsonValue::Array(norm_tcs));
            }
            JsonValue::Object(obj)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_hf_generation_blocks_without_touching_add_generation_prompt() {
        let tmpl = "{%- for m in messages %}\n\
            {%- if m.role == 'assistant' %}\n\
                {%- generation -%}\n\
                {{- '<|im_start|>assistant\\n' + m.content + '<|im_end|>\\n' }}\n\
                {%- endgeneration -%}\n\
            {%- else %}\n\
                {{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}\n\
            {%- endif %}\n\
            {%- endfor %}\n\
            {%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' }}{%- endif -%}";
        let engine = ChatTemplateEngine::new(tmpl, "", "<|im_end|>", "qwen4exp")
            .expect("Qwen4-style generation block must compile cleanly");
        assert!(engine.template_source().contains("add_generation_prompt"));
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("hi".into())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text("hello".into())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            },
        ];
        let rendered = engine.render(&msgs, None, true, None).unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
