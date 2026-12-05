//! Safe owned `SafeModel` and `SafeSession` wrappers backed by `Arc<OwnedModelInner>`.
//!
//! `unsafe` is strictly restricted to tying `CpuModel<'static>` to the heap-pinned `Box<GgufFile>`
//! & `Box<LoraSet>` inside `OwnedModelInner`, with a verified `ManuallyDrop` drop order ensuring
//! `CpuModel` is always dropped before `LoraSet` and `GgufFile` (`AGENTS.md` Rule #2).

use std::ffi::CString;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::Arc;

use thiserror::Error;
use tm_core::KvType;
use tm_cpu::{ThreadPool, active_kernels};
use tm_gguf::GgufFile;
use tm_lora::{LoraAdapter, LoraSet};
use tm_models::{Sampler, SamplerConfig};
use tm_runtime::{
    CpuModel, CpuState, HoldbackStep, PrefillCacheReport, PrefixCache, SessionPersistError,
    StopHoldback, has_non_finite_logits,
};
use tm_server::{
    ChatCompletionRequest, ChatMessage, ChatTemplateEngine, FinishReason, ParseEvent,
    StreamingToolParser, ToolDefinition, ToolFormat, extract_param_schemas, prompt_opens_think,
};
use tm_tokenizer::Tokenizer;

#[derive(Debug, Error)]
pub enum SafeError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] tm_gguf::GgufError),
    #[error("model error: {0}")]
    Model(#[from] tm_models::ModelError),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] tm_tokenizer::TokenizerError),
    #[error("LoRA error: {0}")]
    Lora(#[from] tm_lora::LoraError),
    #[error("template error: {0}")]
    Template(#[from] tm_server::TemplateError),
    #[error("session persistence error: {0}")]
    Persist(#[from] SessionPersistError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("non-finite logits detected; session cache cleared")]
    NonFiniteLogits,
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

struct OwnedModelInner {
    // Drop order enforced explicitly in `Drop::drop`: `model` -> `loras` -> `gguf`.
    model: ManuallyDrop<CpuModel<'static>>,
    loras: ManuallyDrop<Box<LoraSet>>,
    gguf: ManuallyDrop<Box<GgufFile>>,
    tok: Tokenizer,
    tmpl: ChatTemplateEngine,
    pool: ThreadPool,
    arch_cstr: CString,
    model_id: String,
}

// SAFETY: `OwnedModelInner` contains only immutable read-only weight views (`GgufFile` mmap +
// `CpuModel`), `Tokenizer`, `ChatTemplateEngine`, and `ThreadPool` (which is internally synchronized).
unsafe impl Send for OwnedModelInner {}
// SAFETY: Shared read-only access across threads is sound; mutable per-request state lives in `SafeSession`.
unsafe impl Sync for OwnedModelInner {}

impl Drop for OwnedModelInner {
    fn drop(&mut self) {
        // SAFETY: Strictly drop borrowers (`model`) BEFORE `loras` and `gguf`, and never touch
        // any field again after `ManuallyDrop::drop`.
        unsafe {
            ManuallyDrop::drop(&mut self.model);
            ManuallyDrop::drop(&mut self.loras);
            ManuallyDrop::drop(&mut self.gguf);
        }
    }
}

/// Thread-safe, reference-counted owned model handle (`Send + Sync`).
#[derive(Clone)]
pub struct SafeModel {
    inner: Arc<OwnedModelInner>,
}

impl SafeModel {
    /// Loads a GGUF model (plus optional `(adapter_path, scale)` LoRAs) into an owned handle.
    pub fn load(
        path: &Path,
        n_threads: usize,
        lora_specs: &[(&Path, f32)],
    ) -> Result<Self, SafeError> {
        let gguf = Box::new(GgufFile::open(path)?);
        let tok = Tokenizer::from_gguf(&gguf)?;
        let tmpl = ChatTemplateEngine::from_gguf(&gguf)?;

        let mut lora_set = Box::new(LoraSet::new());
        for &(lp, scale) in lora_specs {
            let ad = LoraAdapter::open(lp)?;
            lora_set.push(ad, scale);
        }

        let gguf_ptr: *const GgufFile = &*gguf;
        // SAFETY: `gguf` is heap-allocated inside `Box<GgufFile>` and moved into `OwnedModelInner`
        // without ever mutating or dropping it while `model` is alive (`Drop::drop` drops `model`
        // before `loras` and `gguf`).
        let gguf_static: &'static GgufFile = unsafe { &*gguf_ptr };
        let mut model = CpuModel::from_gguf(gguf_static)?;
        if !lora_set.is_empty() {
            model.bind_lora(gguf_static, &lora_set)?;
        }

        let arch_cstr = CString::new(model.arch())
            .unwrap_or_else(|_| CString::new("unknown").expect("literal has no NUL"));
        let model_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tinymodel")
            .to_string();
        let pool = ThreadPool::new(n_threads);

        Ok(Self {
            inner: Arc::new(OwnedModelInner {
                model: ManuallyDrop::new(model),
                loras: ManuallyDrop::new(lora_set),
                gguf: ManuallyDrop::new(gguf),
                tok,
                tmpl,
                pool,
                arch_cstr,
                model_id,
            }),
        })
    }

    pub fn arch(&self) -> &str {
        self.inner.model.arch()
    }

    pub fn arch_cstr(&self) -> &CString {
        &self.inner.arch_cstr
    }

    pub fn model_id(&self) -> &str {
        &self.inner.model_id
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.model.vocab_size()
    }

    pub fn n_embd(&self) -> usize {
        self.inner.model.n_embd()
    }

    pub fn n_layers(&self) -> usize {
        self.inner.model.n_layers()
    }

    pub fn tool_format(&self) -> ToolFormat {
        self.inner.tmpl.tool_format()
    }

    pub fn template_source(&self) -> &str {
        self.inner.tmpl.template_source()
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.inner.tok.encode(text, add_bos)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.tok.decode(ids)
    }

    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Result<String, SafeError> {
        Ok(self
            .inner
            .tmpl
            .render(messages, tools, add_generation_prompt, enable_thinking)?)
    }

    pub fn new_session(
        &self,
        max_ctx: usize,
        kv_type: KvType,
        prefix_cache_mib: usize,
    ) -> SafeSession {
        let state = self.inner.model.new_state_with_kv(max_ctx, kv_type);
        let cache = PrefixCache::new(prefix_cache_mib * 1024 * 1024);
        SafeSession {
            model: Arc::clone(&self.inner),
            state,
            cache,
            pos: 0,
        }
    }
}

/// Owned inference session that holds an `Arc` to its parent model so it can safely outlive
/// the caller's `SafeModel` / `TmModel*` handle.
pub struct SafeSession {
    model: Arc<OwnedModelInner>,
    state: CpuState,
    cache: PrefixCache,
    pos: usize,
}

/// Generation result returned by [`SafeSession::generate`].
#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
}

impl SafeSession {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn max_ctx(&self) -> usize {
        self.state.max_ctx()
    }

    pub fn logits(&self) -> &[f32] {
        self.state.logits()
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Evaluates `prompt_tokens` from position 0 reusing LRU `PrefixCache`.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<PrefillCacheReport, SafeError> {
        let kt = active_kernels();
        let total = prompt_tokens.len();
        if total == 0 {
            return Ok(PrefillCacheReport {
                total_tokens: 0,
                cached_tokens: 0,
                evaluated_tokens: 0,
            });
        }
        if total > self.state.max_ctx() {
            return Err(SafeError::Model(tm_models::ModelError::ContextOverflow {
                pos: total - 1,
                max_ctx: self.state.max_ctx(),
            }));
        }
        for &tid in prompt_tokens {
            if (tid as usize) >= self.model.model.vocab_size() {
                return Err(SafeError::Model(tm_models::ModelError::TokenOutOfRange {
                    token_id: tid,
                    vocab_size: self.model.model.vocab_size(),
                }));
            }
        }

        let max_restore = total.saturating_sub(1);
        self.state.reset();
        let matched = match &mut self.state {
            CpuState::Llama(s) => self.cache.restore_llama(prompt_tokens, max_restore, s),
            other => {
                let mctx = other.max_ctx();
                if let Some(layers) = other.layers_mut() {
                    self.cache
                        .restore_layers(prompt_tokens, max_restore, mctx, layers)
                } else {
                    0
                }
            }
        };

        if total == 1 {
            self.model.model.forward_token(
                &mut self.state,
                &self.model.pool,
                kt,
                prompt_tokens[0],
                0,
                true,
            )?;
            self.pos = 1;
            return Ok(PrefillCacheReport {
                total_tokens: 1,
                cached_tokens: 0,
                evaluated_tokens: 1,
            });
        }

        let pre_end = total - 1;
        if matched < pre_end {
            self.model.model.forward_batch(
                &mut self.state,
                &self.model.pool,
                kt,
                &prompt_tokens[matched..pre_end],
                matched,
                false,
            )?;
            match &self.state {
                CpuState::Llama(s) => self.cache.save_llama(&prompt_tokens[..pre_end], s),
                other => {
                    if let Some(layers) = other.layers_slice() {
                        self.cache
                            .save_layers(&prompt_tokens[..pre_end], other.max_ctx(), layers);
                    }
                }
            }
        }
        self.model.model.forward_token(
            &mut self.state,
            &self.model.pool,
            kt,
            prompt_tokens[pre_end],
            pre_end,
            true,
        )?;
        self.pos = total;
        if has_non_finite_logits(self.state.logits()) {
            self.cache.clear();
            self.state.reset();
            self.pos = 0;
            return Err(SafeError::NonFiniteLogits);
        }
        Ok(PrefillCacheReport {
            total_tokens: total,
            cached_tokens: matched,
            evaluated_tokens: total - matched,
        })
    }

    /// Advances session by one token at `self.pos`.
    pub fn step(&mut self, token_id: u32) -> Result<&[f32], SafeError> {
        let kt = active_kernels();
        let cur_pos = self.pos;
        self.model.model.forward_token(
            &mut self.state,
            &self.model.pool,
            kt,
            token_id,
            cur_pos,
            true,
        )?;
        self.pos = cur_pos + 1;
        if has_non_finite_logits(self.state.logits()) {
            self.cache.clear();
            self.state.reset();
            self.pos = 0;
            return Err(SafeError::NonFiniteLogits);
        }
        Ok(self.state.logits())
    }

    /// Generates text from `prompt` using `sampler_cfg`, optional `stop_strings`, and `max_tokens`.
    pub fn generate(
        &mut self,
        prompt: &str,
        sampler_cfg: SamplerConfig,
        max_tokens: usize,
        stop_strings: &[String],
    ) -> Result<GenerateResult, SafeError> {
        let prompt_ids = self.model.tok.encode(prompt, self.model.tok.add_bos);
        self.generate_from_ids(&prompt_ids, sampler_cfg, max_tokens, stop_strings)
    }

    /// Generates text from pre-tokenized `prompt_ids`.
    pub fn generate_from_ids(
        &mut self,
        prompt_ids: &[u32],
        sampler_cfg: SamplerConfig,
        max_tokens: usize,
        stop_strings: &[String],
    ) -> Result<GenerateResult, SafeError> {
        let rep = self.prefill(prompt_ids)?;
        if max_tokens == 0 {
            return Ok(GenerateResult {
                text: String::new(),
                prompt_tokens: rep.total_tokens,
                cached_tokens: rep.cached_tokens,
                completion_tokens: 0,
                finish_reason: FinishReason::Length,
            });
        }
        let mut sampler = Sampler::new(sampler_cfg, self.model.model.vocab_size());
        let mut holdback = StopHoldback::new(stop_strings);
        let mut history = prompt_ids.to_vec();
        let mut out = String::new();
        let mut generated = 0usize;
        let mut reason = FinishReason::Length;

        let mut next_tok = sampler.sample(self.state.logits(), &history);
        while generated < max_tokens {
            if self.model.tok.is_stop_token(next_tok) {
                reason = FinishReason::Stop;
                break;
            }
            history.push(next_tok);
            generated += 1;
            let bytes = self.model.tok.decode_token_bytes(next_tok);
            match holdback.push_bytes(&bytes) {
                HoldbackStep::Emit(s) => out.push_str(&s),
                HoldbackStep::Hold => {}
                HoldbackStep::Stopped {
                    text_before_stop, ..
                } => {
                    out.push_str(&text_before_stop);
                    reason = FinishReason::Stop;
                    break;
                }
            }
            if generated >= max_tokens || self.pos >= self.state.max_ctx() {
                reason = FinishReason::Length;
                break;
            }
            self.step(next_tok)?;
            next_tok = sampler.sample(self.state.logits(), &history);
        }
        out.push_str(&holdback.finish());
        Ok(GenerateResult {
            text: out,
            prompt_tokens: rep.total_tokens,
            cached_tokens: rep.cached_tokens,
            completion_tokens: generated,
            finish_reason: reason,
        })
    }

    /// Executes an OpenAI `ChatCompletionRequest` JSON string and returns a JSON response string
    /// (with template rendering, `<think>` extraction, and XML/JSON/Llama tool-call parsing).
    pub fn chat_json(&mut self, request_json: &str) -> Result<String, SafeError> {
        let req: ChatCompletionRequest = serde_json::from_str(request_json)?;
        if req.messages.is_empty() {
            return Err(SafeError::InvalidArg("messages must not be empty".into()));
        }
        let rendered = self.model.tmpl.render(
            &req.messages,
            req.tools.as_deref(),
            true,
            req.enable_thinking,
        )?;
        let has_bos = rendered.starts_with("<|begin_of_text|>")
            || rendered.starts_with("<bos>")
            || rendered.starts_with("<s>");
        let prompt_ids = self
            .model
            .tok
            .encode(&rendered, self.model.tok.add_bos && !has_bos);
        let mut scfg = SamplerConfig::default();
        if let Some(t) = req.temperature {
            scfg.temperature = t.max(0.0);
        }
        if let Some(k) = req.top_k {
            scfg.top_k = k;
        }
        if let Some(p) = req.top_p {
            scfg.top_p = p.clamp(0.0, 1.0);
        }
        if let Some(m) = req.min_p {
            scfg.min_p = m.clamp(0.0, 1.0);
        }
        if let Some(rp) = req.repeat_penalty {
            scfg.repeat_penalty = rp.max(0.1);
        }
        if let Some(fp) = req.frequency_penalty {
            scfg.frequency_penalty = fp;
        }
        if let Some(pp) = req.presence_penalty {
            scfg.presence_penalty = pp;
        }
        if let Some(s) = req.seed {
            scfg.seed = s;
        }
        let max_tok = req.max_completion_tokens.or(req.max_tokens).unwrap_or(256);
        let stops = req.stop.map(|s| s.into_vec()).unwrap_or_default();

        let gen_res = self.generate_from_ids(&prompt_ids, scfg, max_tok, &stops)?;
        let fmt = if req.tools.as_ref().is_some_and(|t| !t.is_empty()) {
            self.model.tmpl.tool_format()
        } else {
            ToolFormat::None
        };
        let mut parser = StreamingToolParser::new(
            fmt,
            prompt_opens_think(&rendered),
            extract_param_schemas(req.tools.as_deref()),
        );
        let mut evs = parser.feed_bytes(gen_res.text.as_bytes());
        evs.extend(parser.finish());

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        for ev in evs {
            match ev {
                ParseEvent::ReasoningDelta { text } => reasoning.push_str(&text),
                ParseEvent::ContentDelta { text } => content.push_str(&text),
                ParseEvent::ToolCall {
                    index,
                    name,
                    arguments,
                } => {
                    let args_str = match arguments {
                        serde_json::Value::String(s) => s,
                        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
                    };
                    tool_calls.push(serde_json::json!({
                        "id": format!("call_ffi_{index}"),
                        "type": "function",
                        "function": { "name": name, "arguments": args_str }
                    }));
                }
            }
        }
        let finish_reason = if !tool_calls.is_empty() && gen_res.finish_reason == FinishReason::Stop
        {
            "tool_calls"
        } else {
            gen_res.finish_reason.as_openai_str()
        };
        let mut msg = serde_json::Map::new();
        msg.insert("role".into(), serde_json::Value::String("assistant".into()));
        if content.is_empty() && !tool_calls.is_empty() {
            msg.insert("content".into(), serde_json::Value::Null);
        } else {
            msg.insert("content".into(), serde_json::Value::String(content));
        }
        if !reasoning.is_empty() {
            msg.insert(
                "reasoning_content".into(),
                serde_json::Value::String(reasoning),
            );
        }
        if !tool_calls.is_empty() {
            msg.insert("tool_calls".into(), serde_json::Value::Array(tool_calls));
        }

        let resp = serde_json::json!({
            "object": "chat.completion",
            "model": if req.model.is_empty() { self.model.model_id.as_str() } else { req.model.as_str() },
            "choices": [{
                "index": 0,
                "message": serde_json::Value::Object(msg),
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": gen_res.prompt_tokens,
                "completion_tokens": gen_res.completion_tokens,
                "total_tokens": gen_res.prompt_tokens + gen_res.completion_tokens,
                "prompt_tokens_details": { "cached_tokens": gen_res.cached_tokens }
            }
        });
        Ok(serde_json::to_string(&resp)?)
    }

    /// Persists session state to `path` (`F-15`).
    pub fn save_state_file(&self, path: &Path, history_tokens: &[u32]) -> Result<(), SafeError> {
        tm_runtime::persist::save_raw_state(
            &self.model.model,
            &self.state,
            self.pos,
            path,
            history_tokens,
        )?;
        Ok(())
    }

    /// Validates and restores session state from `path` (`F-15`), returning `history_tokens`.
    pub fn load_state_file(&mut self, path: &Path) -> Result<Vec<u32>, SafeError> {
        let (hist, new_pos) =
            tm_runtime::persist::load_raw_state(&self.model.model, &mut self.state, path)?;
        self.pos = new_pos;
        Ok(hist)
    }
}
