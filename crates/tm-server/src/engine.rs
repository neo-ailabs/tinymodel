//! Multi-slot (`2–8` concurrent requests) Continuous Batching & Paged KV inference engine
//! (`F-14`, `F-16`, `ARCHITECTURE.md` §6).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`): a dedicated engine thread owns `GgufFile`,
//! `LoraSet`, `CpuModel<'_>`, `Tokenizer`, `ChatTemplateEngine`, `ThreadPool`, and `PagedKvPool`
//! on its stack frame, communicating with async HTTP handlers via bounded `tokio::sync::mpsc`
//! channels and atomic cancellation flags.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use thiserror::Error;
use tm_core::KvType;
use tm_cpu::{ThreadPool, active_kernels};
use tm_gguf::GgufFile;
use tm_lora::{LoraAdapter, LoraSet};
use tm_models::{
    DEFAULT_KV_PAGE_SIZE, LlamaModel, LlamaPagedScratch, PagedDecodeItem, PagedKvPool, Sampler,
    SamplerConfig, SeqPageTable,
};
use tm_runtime::{
    CpuModel, HoldbackStep, MultimodalChunk, Session, StopHoldback, VisionModel,
    has_non_finite_logits,
};
use tm_tokenizer::Tokenizer;
use tokio::sync::mpsc;

use crate::lifecycle::{FinishReason, RequestLifecycle};
use crate::template::{ChatTemplateEngine, TemplateError, prompt_opens_think};
use crate::tool_parser::{
    ParseEvent, StreamingToolParser, ToolFormat, ToolParamSchemas, extract_param_schemas,
};
use crate::types::{ChatMessage, HealthResponse, LlamaTimings, ToolDefinition};
use crate::vision::{
    PreparedPrompt, PromptSegment, build_multimodal_prompt, messages_have_images,
    prepare_messages_and_extract_images,
};

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("failed to load model: {0}")]
    ModelLoad(String),
    #[error("chat template error: {0}")]
    Template(#[from] TemplateError),
    #[error("request queue is full (max_queue={0})")]
    QueueFull(usize),
    #[error("invalid request: {0}")]
    BadRequest(String),
    #[error("engine is shutting down")]
    ShuttingDown,
}

/// Configuration for [`ServerEngine`].
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub model_id: Option<String>,
    pub lora_specs: Vec<(PathBuf, f32)>,
    pub threads: usize,
    pub max_ctx: usize,
    pub max_slots: usize,
    pub max_queue: usize,
    pub page_size: usize,
    pub max_kv_pages: Option<usize>,
    pub kv_type: KvType,
    pub prefix_cache_mib: usize,
    pub prefill_chunk_size: usize,
    pub chat_template_override: Option<String>,
    /// Run inference on NVIDIA CUDA GPU (`tm-cuda`) instead of CPU.
    pub use_cuda: bool,
    /// Optional multimodal vision projector GGUF (`mmproj*.gguf`, `ADR-019` / `ADR-051`).
    pub mmproj_path: Option<PathBuf>,
    /// Optional external MTP draft GGUF (e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`) for CUDA greedy speculation.
    pub mtp_path: Option<PathBuf>,
    /// Speculative draft window (`0` = off; `1..=3` enables CUDA built-in/external MTP greedy fast-path).
    pub spec_draft_k: usize,
}

impl EngineConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            model_id: None,
            lora_specs: Vec::new(),
            threads: 0,
            max_ctx: 4096,
            max_slots: 4,
            max_queue: 64,
            page_size: DEFAULT_KV_PAGE_SIZE,
            max_kv_pages: None,
            kv_type: KvType::F16,
            prefix_cache_mib: 64,
            prefill_chunk_size: 128,
            chat_template_override: None,
            use_cuda: false,
            mmproj_path: None,
            mtp_path: None,
            spec_draft_k: 0,
        }
    }
}

/// Immutable model metadata returned once startup succeeds.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_id: String,
    pub arch: String,
    pub backend: &'static str,
    pub device: Option<String>,
    pub vision: bool,
    pub vocab_size: usize,
    pub n_layers: usize,
    pub max_ctx: usize,
    pub max_slots: usize,
    pub uses_paged_kv: bool,
    pub tool_format: ToolFormat,
    pub created_unix: u64,
}

/// Input specification for one chat or raw text completion request.
#[derive(Debug, Clone)]
pub enum GenerationInput {
    Chat {
        messages: Vec<ChatMessage>,
        tools: Option<Vec<ToolDefinition>>,
        enable_thinking: Option<bool>,
        parse_tools: bool,
    },
    RawPrompt {
        prompt: String,
    },
}

/// Generation parameters extracted from an OpenAI API request.
#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub logit_bias: Vec<(u32, f32)>,
    pub stop_strings: Vec<String>,
}

/// Events streamed back from the engine thread to the async HTTP layer.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments_json: String,
    },
    Finished {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        timings: LlamaTimings,
    },
    Error(String),
}

struct EngineRequest {
    request_id: String,
    input: GenerationInput,
    params: GenerationParams,
    tx: mpsc::UnboundedSender<StreamEvent>,
    cancelled: Arc<AtomicBool>,
}

enum EngineCommand {
    Submit(Box<EngineRequest>),
    Shutdown,
}

#[derive(Default)]
struct EngineTelemetry {
    active_requests: AtomicUsize,
    queued_requests: AtomicUsize,
    paged_kv_free_pages: AtomicUsize,
    paged_kv_total_pages: AtomicUsize,
    paged_kv_cached_pages: AtomicUsize,
}

/// Cloneable async-safe handle to a running [`ServerEngine`] worker thread.
#[derive(Clone)]
pub struct ServerEngineHandle {
    info: Arc<ModelInfo>,
    cmd_tx: std::sync::mpsc::SyncSender<EngineCommand>,
    telemetry: Arc<EngineTelemetry>,
    next_req_seq: Arc<AtomicU64>,
    max_queue: usize,
}

/// Owning guard that shuts down and joins the worker thread when dropped.
pub struct ServerEngine {
    handle: ServerEngineHandle,
    worker: Option<JoinHandle<()>>,
}

impl ServerEngine {
    /// Loads & validates the GGUF model on the dedicated worker thread BEFORE returning `Ok`.
    pub fn spawn(config: EngineConfig) -> Result<Self, EngineError> {
        let max_slots = config.max_slots.clamp(1, 8);
        let max_queue = config.max_queue.max(max_slots);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<ModelInfo, EngineError>>(1);
        let (cmd_tx, cmd_rx) = std::sync::mpsc::sync_channel::<EngineCommand>(max_queue + 4);
        let telemetry = Arc::new(EngineTelemetry::default());
        let tel_worker = Arc::clone(&telemetry);

        let worker = thread::Builder::new()
            .name("tm-server-engine".to_string())
            .spawn(move || {
                run_engine_worker(config, max_slots, init_tx, cmd_rx, tel_worker);
            })
            .map_err(|e| EngineError::ModelLoad(format!("failed to spawn engine thread: {e}")))?;

        let info = init_rx
            .recv()
            .map_err(|_| EngineError::ModelLoad("engine thread exited during startup".into()))??;

        let handle = ServerEngineHandle {
            info: Arc::new(info),
            cmd_tx,
            telemetry,
            next_req_seq: Arc::new(AtomicU64::new(1)),
            max_queue,
        };
        Ok(Self {
            handle,
            worker: Some(worker),
        })
    }

    pub fn handle(&self) -> ServerEngineHandle {
        self.handle.clone()
    }

    pub fn shutdown(mut self) {
        let _ = self.handle.cmd_tx.send(EngineCommand::Shutdown);
        if let Some(j) = self.worker.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ServerEngine {
    fn drop(&mut self) {
        let _ = self.handle.cmd_tx.send(EngineCommand::Shutdown);
        if let Some(j) = self.worker.take() {
            let _ = j.join();
        }
    }
}

impl ServerEngineHandle {
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn health(&self) -> HealthResponse {
        HealthResponse {
            status: "ok",
            model: self.info.model_id.clone(),
            arch: self.info.arch.clone(),
            backend: self.info.backend,
            device: self.info.device.clone(),
            vision: self.info.vision,
            paged_kv: self.info.uses_paged_kv,
            max_slots: self.info.max_slots,
            active_requests: self.telemetry.active_requests.load(Ordering::Relaxed),
            queued_requests: self.telemetry.queued_requests.load(Ordering::Relaxed),
            paged_kv_free_pages: self.telemetry.paged_kv_free_pages.load(Ordering::Relaxed),
            paged_kv_total_pages: self.telemetry.paged_kv_total_pages.load(Ordering::Relaxed),
            paged_kv_cached_pages: self.telemetry.paged_kv_cached_pages.load(Ordering::Relaxed),
        }
    }

    /// Submits a generation request, returning `(request_id, event_rx, cancel_guard)`.
    /// Dropping the returned `RequestCancelGuard` cancels the request immediately!
    pub fn submit(
        &self,
        input: GenerationInput,
        params: GenerationParams,
    ) -> Result<
        (
            String,
            mpsc::UnboundedReceiver<StreamEvent>,
            RequestCancelGuard,
        ),
        EngineError,
    > {
        let seq = self.next_req_seq.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("cmpl-tm-{seq:08x}");
        let (tx, rx) = mpsc::unbounded_channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let req = EngineRequest {
            request_id: request_id.clone(),
            input,
            params,
            tx,
            cancelled: Arc::clone(&cancelled),
        };
        match self.cmd_tx.try_send(EngineCommand::Submit(Box::new(req))) {
            Ok(()) => {
                self.telemetry
                    .queued_requests
                    .fetch_add(1, Ordering::Relaxed);
                Ok((
                    request_id,
                    rx,
                    RequestCancelGuard {
                        cancelled,
                        completed: false,
                    },
                ))
            }
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                Err(EngineError::QueueFull(self.max_queue))
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => Err(EngineError::ShuttingDown),
        }
    }
}

/// Automatically flags a request as cancelled when the HTTP stream drops early (client disconnect).
pub struct RequestCancelGuard {
    cancelled: Arc<AtomicBool>,
    completed: bool,
}

impl RequestCancelGuard {
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }

    pub fn cancel_now(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

impl Drop for RequestCancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn prepare_prompt_and_parser(
    req: &EngineRequest,
    tok: &Tokenizer,
    tmpl: &ChatTemplateEngine,
    vision: Option<(&VisionModel<'_>, &ThreadPool)>,
) -> Result<(PreparedPrompt, Option<StreamingToolParser>), String> {
    match &req.input {
        GenerationInput::RawPrompt { prompt } => {
            let ids = tok.encode(prompt, tok.add_bos);
            Ok((PreparedPrompt::TextOnly(ids), None))
        }
        GenerationInput::Chat {
            messages,
            tools,
            enable_thinking,
            parse_tools,
        } => {
            if messages.is_empty() {
                return Err("messages must not be empty".to_string());
            }
            let has_images = messages_have_images(messages);
            if has_images && vision.is_none() {
                return Err(
                    "this server was started without --mmproj; pass --mmproj <mmproj.gguf> to enable multimodal image inputs"
                        .to_string(),
                );
            }
            let (rendered, prepared) = if has_images {
                let (vmodel, vpool) = vision.ok_or_else(|| {
                    "this server was started without --mmproj; pass --mmproj <mmproj.gguf> to enable multimodal image inputs"
                        .to_string()
                })?;
                let (sanitized_msgs, rgb_images) =
                    prepare_messages_and_extract_images(messages, tmpl.template_source())?;
                let rendered = tmpl
                    .render(&sanitized_msgs, tools.as_deref(), true, *enable_thinking)
                    .map_err(|e| e.to_string())?;
                let kt = active_kernels();
                let mut encoded_images = Vec::with_capacity(rgb_images.len());
                for img in &rgb_images {
                    let pre = img.preprocess(&vmodel.cfg);
                    let emb = vmodel
                        .encode(&pre, vpool, kt)
                        .map_err(|e| format!("vision encode failed: {e}"))?;
                    encoded_images.push(emb);
                }
                let prep = build_multimodal_prompt(&rendered, tok, encoded_images);
                (rendered, prep)
            } else {
                let rendered = tmpl
                    .render(messages, tools.as_deref(), true, *enable_thinking)
                    .map_err(|e| e.to_string())?;
                // Chat templates already inject `<|begin_of_text|>` / BOS when needed; avoid double BOS.
                let has_bos_already = !rendered.is_empty()
                    && (rendered.starts_with("<|begin_of_text|>")
                        || rendered.starts_with("<bos>")
                        || rendered.starts_with("<s>"));
                let ids = tok.encode(&rendered, tok.add_bos && !has_bos_already);
                (rendered, PreparedPrompt::TextOnly(ids))
            };
            let parser = if *parse_tools {
                let fmt = if tools.as_ref().is_some_and(|t| !t.is_empty()) {
                    tmpl.tool_format()
                } else {
                    ToolFormat::None
                };
                let schemas: ToolParamSchemas = extract_param_schemas(tools.as_deref());
                let in_think = prompt_opens_think(&rendered);
                Some(StreamingToolParser::new(fmt, in_think, schemas))
            } else {
                None
            };
            Ok((prepared, parser))
        }
    }
}

fn emit_parsed_events(
    tx: &mpsc::UnboundedSender<StreamEvent>,
    req_id: &str,
    evs: Vec<ParseEvent>,
    saw_tool_calls: &mut bool,
) {
    for ev in evs {
        match ev {
            ParseEvent::ReasoningDelta { text } => {
                let _ = tx.send(StreamEvent::ReasoningDelta(text));
            }
            ParseEvent::ContentDelta { text } => {
                let _ = tx.send(StreamEvent::ContentDelta(text));
            }
            ParseEvent::ToolCall {
                index,
                name,
                arguments,
            } => {
                *saw_tool_calls = true;
                let args_json = match arguments {
                    Value::String(s) => s,
                    other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
                };
                let call_id = format!("call_{}_{}", req_id.trim_start_matches("cmpl-"), index);
                let _ = tx.send(StreamEvent::ToolCall {
                    index,
                    id: call_id,
                    name,
                    arguments_json: args_json,
                });
            }
        }
    }
}

fn build_timings(
    prompt_eval: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    lc: &RequestLifecycle,
) -> LlamaTimings {
    let prompt_ms = lc.prefill_ms();
    let predicted_ms = lc.decode_ms();
    let prompt_per_second = if prompt_ms > 1e-6 {
        (prompt_eval as f64) / (prompt_ms * 1e-3)
    } else {
        0.0
    };
    let predicted_per_second = if predicted_ms > 1e-6 {
        (completion_tokens as f64) / (predicted_ms * 1e-3)
    } else {
        0.0
    };
    LlamaTimings {
        prompt_n: prompt_eval,
        prompt_ms,
        prompt_per_second,
        predicted_n: completion_tokens,
        predicted_ms,
        predicted_per_second,
        cache_n: cached_tokens,
    }
}

/// Active request slot inside the Paged KV Continuous Batching engine.
struct PagedSlot {
    req: EngineRequest,
    lifecycle: RequestLifecycle,
    prompt_tokens: Vec<u32>,
    prefill_cursor: usize,
    cached_tokens: usize,
    seq: SeqPageTable,
    history: Vec<u32>,
    sampler: Sampler,
    holdback: StopHoldback,
    tool_parser: Option<StreamingToolParser>,
    saw_tool_calls: bool,
    generated_count: usize,
    next_token_id: u32,
    next_pos: usize,
    is_decoding: bool,
}

impl PagedSlot {
    fn is_cancelled(&self) -> bool {
        self.req.cancelled.load(Ordering::Acquire) || self.req.tx.is_closed()
    }

    fn emit_text_chunk(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(ref mut parser) = self.tool_parser {
            let evs = parser.feed_bytes(text.as_bytes());
            emit_parsed_events(
                &self.req.tx,
                &self.req.request_id,
                evs,
                &mut self.saw_tool_calls,
            );
        } else {
            let _ = self
                .req
                .tx
                .send(StreamEvent::ContentDelta(text.to_string()));
        }
    }

    fn flush_and_finish(&mut self, mut reason: FinishReason) {
        let tail = self.holdback.finish();
        if !tail.is_empty() {
            self.emit_text_chunk(&tail);
        }
        if let Some(ref mut parser) = self.tool_parser {
            let evs = parser.finish();
            emit_parsed_events(
                &self.req.tx,
                &self.req.request_id,
                evs,
                &mut self.saw_tool_calls,
            );
        }
        if self.saw_tool_calls && reason == FinishReason::Stop {
            reason = FinishReason::ToolCalls;
        }
        let _ = self.lifecycle.complete(reason);
        let timings = build_timings(
            self.prompt_tokens.len().saturating_sub(self.cached_tokens),
            self.cached_tokens,
            self.generated_count,
            &self.lifecycle,
        );
        let _ = self.req.tx.send(StreamEvent::Finished {
            finish_reason: reason,
            prompt_tokens: self.prompt_tokens.len(),
            cached_tokens: self.cached_tokens,
            completion_tokens: self.generated_count,
            timings,
        });
    }

    fn handle_sampled_token(&mut self, tok_id: u32, tok: &Tokenizer) -> bool {
        if tok.is_stop_token(tok_id) {
            self.flush_and_finish(FinishReason::Stop);
            return true;
        }
        self.history.push(tok_id);
        self.generated_count += 1;
        let bytes = tok.decode_token_bytes(tok_id);
        match self.holdback.push_bytes(&bytes) {
            HoldbackStep::Emit(s) => self.emit_text_chunk(&s),
            HoldbackStep::Hold => {}
            HoldbackStep::Stopped {
                text_before_stop, ..
            } => {
                self.emit_text_chunk(&text_before_stop);
                self.flush_and_finish(FinishReason::Stop);
                return true;
            }
        }
        if self.generated_count >= self.req.params.max_tokens {
            self.flush_and_finish(FinishReason::Length);
            return true;
        }
        self.next_token_id = tok_id;
        false
    }
}

fn run_engine_worker(
    config: EngineConfig,
    max_slots: usize,
    init_tx: std::sync::mpsc::SyncSender<Result<ModelInfo, EngineError>>,
    cmd_rx: std::sync::mpsc::Receiver<EngineCommand>,
    telemetry: Arc<EngineTelemetry>,
) {
    let gguf = match GgufFile::open(&config.model_path) {
        Ok(g) => g,
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    };
    let tok = match Tokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    };

    if config.use_cuda {
        #[cfg(feature = "cuda")]
        {
            run_cuda_engine_worker(config, gguf, tok, init_tx, cmd_rx, telemetry);
            return;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = init_tx.send(Err(EngineError::ModelLoad(
                "tm-server was built without the 'cuda' feature".to_string(),
            )));
            return;
        }
    }

    let mut model = match CpuModel::from_gguf(&gguf) {
        Ok(m) => m,
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    };
    let mut lora_set = LoraSet::new();
    for (p, scale) in &config.lora_specs {
        match LoraAdapter::open(p) {
            Ok(ad) => lora_set.push(ad, *scale),
            Err(e) => {
                let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                    "failed to load LoRA '{}': {e}",
                    p.display()
                ))));
                return;
            }
        }
    }
    if !lora_set.is_empty()
        && let Err(e) = model.bind_lora(&gguf, &lora_set)
    {
        let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
        return;
    }

    let arch = model.arch().to_string();
    let tmpl = match config.chat_template_override {
        Some(ref src) => {
            let bos = tok
                .bos_id
                .map(|id| String::from_utf8_lossy(&tok.decode_token_bytes(id)).into_owned())
                .unwrap_or_default();
            let eos = tok
                .eos_id
                .map(|id| String::from_utf8_lossy(&tok.decode_token_bytes(id)).into_owned())
                .unwrap_or_default();
            ChatTemplateEngine::new(src.clone(), bos, eos, &arch)
        }
        None => ChatTemplateEngine::from_gguf(&gguf),
    };
    let tmpl = match tmpl {
        Ok(t) => t,
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::Template(e)));
            return;
        }
    };

    let mmproj_gguf = match config.mmproj_path {
        Some(ref mp) => match GgufFile::open(mp) {
            Ok(g) => Some(g),
            Err(e) => {
                let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                    "failed to open --mmproj '{}': {e}",
                    mp.display()
                ))));
                return;
            }
        },
        None => None,
    };
    let vision_model = match mmproj_gguf {
        Some(ref mg) => match VisionModel::from_gguf(mg) {
            Ok(vm) => {
                if vm.cfg.d_proj != model.n_embd() {
                    let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                        "mmproj projection_dim {} does not match model n_embd {}",
                        vm.cfg.d_proj,
                        model.n_embd()
                    ))));
                    return;
                }
                eprintln!(
                    "[tm-server] Vision mmproj ready: projector={:?} image_size={} patch_size={} d_proj={}",
                    vm.cfg.projector_type, vm.cfg.image_size, vm.cfg.patch_size, vm.cfg.d_proj
                );
                Some(vm)
            }
            Err(e) => {
                let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                    "failed to load --mmproj vision encoder: {e}"
                ))));
                return;
            }
        },
        None => None,
    };
    let has_vision = vision_model.is_some();

    let model_id = config.model_id.clone().unwrap_or_else(|| {
        config
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tinymodel")
            .to_string()
    });
    let uses_paged_kv = matches!(model, CpuModel::Llama(_)) && !has_vision;
    let info = ModelInfo {
        model_id,
        arch,
        backend: "cpu",
        device: None,
        vision: has_vision,
        vocab_size: model.vocab_size(),
        n_layers: model.n_layers(),
        max_ctx: config.max_ctx,
        max_slots,
        uses_paged_kv,
        tool_format: tmpl.tool_format(),
        created_unix: now_unix_secs(),
    };
    let pool = ThreadPool::new(config.threads);
    eprintln!(
        "[tm-server] CPU backend ready: arch={} threads={} paged_kv={} kv={} max_ctx={} vision={has_vision}",
        info.arch,
        pool.num_threads(),
        uses_paged_kv,
        config.kv_type.as_str(),
        config.max_ctx,
    );

    match &model {
        CpuModel::Llama(llama) if !has_vision => {
            let page_size = config.page_size.max(1);
            let default_pages = ((config.max_ctx * max_slots).div_ceil(page_size)).max(16);
            let total_pages = config.max_kv_pages.unwrap_or(default_pages).max(4);
            let kv_dim = llama.cfg.n_head_kv * llama.cfg.head_dim;
            let mut kv_pool = PagedKvPool::new(
                llama.cfg.n_layers,
                kv_dim,
                page_size,
                total_pages,
                config.kv_type,
            );
            let mut scratch = LlamaPagedScratch::new(&llama.cfg, config.max_ctx, max_slots);
            scratch.ensure_lora_rank(model.max_lora_rank());
            let _ = init_tx.send(Ok(info));
            run_paged_llama_loop(
                llama,
                &tok,
                &tmpl,
                &pool,
                &mut kv_pool,
                &mut scratch,
                &config,
                max_slots,
                cmd_rx,
                &telemetry,
            );
        }
        _ => {
            let cache_bytes = config.prefix_cache_mib * 1024 * 1024;
            let mut session =
                Session::new_with_options(&model, config.max_ctx, cache_bytes, config.kv_type);
            let _ = init_tx.send(Ok(info));
            run_hybrid_session_loop(
                &mut session,
                &tok,
                &tmpl,
                &pool,
                vision_model.as_ref(),
                &config,
                cmd_rx,
                &telemetry,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_paged_llama_loop(
    llama: &LlamaModel<'_>,
    tok: &Tokenizer,
    tmpl: &ChatTemplateEngine,
    pool: &ThreadPool,
    kv_pool: &mut PagedKvPool,
    scratch: &mut LlamaPagedScratch,
    config: &EngineConfig,
    max_slots: usize,
    cmd_rx: std::sync::mpsc::Receiver<EngineCommand>,
    telemetry: &EngineTelemetry,
) {
    let kt = active_kernels();
    let page_size = kv_pool.page_size();
    let prefill_chunk = config.prefill_chunk_size.max(16);
    let mut queue: VecDeque<EngineRequest> = VecDeque::new();
    let mut slots: Vec<Option<PagedSlot>> = (0..max_slots).map(|_| None).collect();

    loop {
        // 1. Drain incoming commands (blocking when completely idle).
        let active_cnt = slots.iter().filter(|s| s.is_some()).count();
        if active_cnt == 0 && queue.is_empty() {
            update_paged_telemetry(telemetry, 0, 0, kv_pool);
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(EngineCommand::Submit(req)) => queue.push_back(*req),
                Ok(EngineCommand::Shutdown) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                EngineCommand::Submit(req) => queue.push_back(*req),
                EngineCommand::Shutdown => {
                    for slot in &mut slots {
                        if let Some(mut s) = slot.take() {
                            kv_pool.release_seq(&mut s.seq);
                            let _ = s.lifecycle.cancel();
                        }
                    }
                    return;
                }
            }
        }

        // 2. Drop any queued requests that were already cancelled before admission (0 KV alloc!).
        queue.retain(|r| !r.cancelled.load(Ordering::Acquire) && !r.tx.is_closed());

        // 3. Reclaim any active slots whose clients disconnected mid-stream.
        for slot in &mut slots {
            if let Some(s) = slot.as_ref()
                && s.is_cancelled()
            {
                let mut dead = slot.take().expect("checked Some");
                kv_pool.release_seq(&mut dead.seq);
                let _ = dead.lifecycle.cancel();
            }
        }

        // 4. Admit queued requests into free slots if KV headroom is available.
        for slot in &mut slots {
            if slot.is_some() {
                continue;
            }
            let Some(req) = queue.pop_front() else {
                break;
            };
            let mut lc = RequestLifecycle::new(req.request_id.clone());
            if req.cancelled.load(Ordering::Acquire) || req.tx.is_closed() {
                let _ = lc.cancel();
                continue;
            }
            let (prepared, tool_parser) = match prepare_prompt_and_parser(&req, tok, tmpl, None) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = lc.fail(&msg);
                    let _ = req.tx.send(StreamEvent::Error(msg));
                    continue;
                }
            };
            let PreparedPrompt::TextOnly(prompt_tokens) = prepared else {
                let msg =
                    "this server was started without --mmproj; pass --mmproj <mmproj.gguf> to enable multimodal image inputs"
                        .to_string();
                let _ = lc.fail(&msg);
                let _ = req.tx.send(StreamEvent::Error(msg));
                continue;
            };
            if prompt_tokens.is_empty() {
                let msg = "rendered prompt tokenized to 0 tokens".to_string();
                let _ = lc.fail(&msg);
                let _ = req.tx.send(StreamEvent::Error(msg));
                continue;
            }
            if prompt_tokens.len() >= config.max_ctx {
                let msg = format!(
                    "prompt length {} exceeds max_ctx {}",
                    prompt_tokens.len(),
                    config.max_ctx
                );
                let _ = lc.fail(&msg);
                let _ = req.tx.send(StreamEvent::Error(msg));
                continue;
            }
            if req.params.max_tokens == 0 {
                let _ = lc.start_prefill();
                let _ = lc.complete(FinishReason::Length);
                let _ = req.tx.send(StreamEvent::Finished {
                    finish_reason: FinishReason::Length,
                    prompt_tokens: prompt_tokens.len(),
                    cached_tokens: 0,
                    completion_tokens: 0,
                    timings: build_timings(0, 0, 0, &lc),
                });
                continue;
            }

            let mut seq = SeqPageTable::with_max_pages(config.max_ctx.div_ceil(page_size));
            let matched = kv_pool.match_prefix_pages(&prompt_tokens, &mut seq);
            let remaining_pages = (prompt_tokens.len() - matched).div_ceil(page_size) + 1;
            if kv_pool.available_pages() < remaining_pages {
                // Not enough free/evictable pages right now — release matched prefix and keep queued!
                kv_pool.release_seq(&mut seq);
                queue.push_front(req);
                break;
            }

            let _ = lc.start_prefill();
            let sampler = Sampler::new(req.params.sampler, llama.cfg.vocab_size);
            let holdback = StopHoldback::new(&req.params.stop_strings);
            let history = prompt_tokens.clone();
            *slot = Some(PagedSlot {
                req,
                lifecycle: lc,
                prompt_tokens,
                prefill_cursor: matched,
                cached_tokens: matched,
                seq,
                history,
                sampler,
                holdback,
                tool_parser,
                saw_tool_calls: false,
                generated_count: 0,
                next_token_id: 0,
                next_pos: 0,
                is_decoding: false,
            });
        }

        let active_now = slots.iter().filter(|s| s.is_some()).count();
        update_paged_telemetry(telemetry, active_now, queue.len(), kv_pool);

        // 5. Advance chunked prefill for slots still in Prefill phase (one chunk per slot so
        //    concurrent decoding slots stay low-latency!).
        let mut non_finite_triggered = false;
        for slot_opt in &mut slots {
            let Some(s) = slot_opt.as_mut() else {
                continue;
            };
            if s.is_decoding {
                continue;
            }
            if s.is_cancelled() {
                let mut dead = slot_opt.take().expect("checked Some");
                kv_pool.release_seq(&mut dead.seq);
                let _ = dead.lifecycle.cancel();
                continue;
            }
            let total = s.prompt_tokens.len();
            let chunk_end = (s.prefill_cursor + prefill_chunk).min(total);
            let is_final_chunk = chunk_end == total;
            let res = llama.forward_paged_chunk(
                pool,
                kt,
                kv_pool,
                &mut s.seq,
                scratch,
                &s.prompt_tokens[s.prefill_cursor..chunk_end],
                s.prefill_cursor,
                is_final_chunk,
            );
            if let Err(e) = res {
                let mut failed = slot_opt.take().expect("checked Some");
                kv_pool.release_seq(&mut failed.seq);
                let msg = e.to_string();
                let _ = failed.lifecycle.fail(&msg);
                let _ = failed.req.tx.send(StreamEvent::Error(msg));
                continue;
            }
            s.prefill_cursor = chunk_end;
            if is_final_chunk {
                kv_pool.register_completed_pages(&s.prompt_tokens, &s.seq);
                let logits = scratch.logits_for(0);
                if has_non_finite_logits(logits) {
                    non_finite_triggered = true;
                    let mut failed = slot_opt.take().expect("checked Some");
                    kv_pool.release_seq(&mut failed.seq);
                    let msg =
                        "non-finite logits detected during prefill; caches purged".to_string();
                    let _ = failed.lifecycle.fail(&msg);
                    let _ = failed.req.tx.send(StreamEvent::Error(msg));
                    continue;
                }
                let _ = s.lifecycle.start_decode();
                let first_tok =
                    s.sampler
                        .sample_with_bias(logits, &s.history, &s.req.params.logit_bias);
                s.next_pos = total;
                if s.handle_sampled_token(first_tok, tok) || s.next_pos >= config.max_ctx {
                    if s.next_pos >= config.max_ctx && !s.lifecycle.is_terminal() {
                        s.flush_and_finish(FinishReason::Length);
                    }
                    let mut done = slot_opt.take().expect("checked Some");
                    kv_pool.release_seq(&mut done.seq);
                } else {
                    s.is_decoding = true;
                }
            }
        }

        if non_finite_triggered {
            kv_pool.clear_unpinned_cache();
        }

        // 6. Gather ALL active decoding slots and execute ONE Continuous Batching forward pass!
        let mut active_indices: Vec<usize> = Vec::with_capacity(max_slots);
        for (idx, slot_opt) in slots.iter().enumerate() {
            if let Some(s) = slot_opt.as_ref()
                && s.is_decoding
                && !s.is_cancelled()
            {
                active_indices.push(idx);
            }
        }
        if active_indices.is_empty() {
            continue;
        }

        // Temporarily extract active decoding slots into a contiguous Vec so we can borrow
        // `&mut SeqPageTable` for all `B` slots simultaneously in 100% safe Rust!
        let mut batch_slots: Vec<(usize, PagedSlot)> = Vec::with_capacity(active_indices.len());
        for idx in active_indices {
            if let Some(s) = slots[idx].take() {
                batch_slots.push((idx, s));
            }
        }

        let batch_res = {
            let mut items: Vec<PagedDecodeItem<'_>> = batch_slots
                .iter_mut()
                .map(|(_, s)| PagedDecodeItem {
                    token_id: s.next_token_id,
                    pos: s.next_pos,
                    seq: &mut s.seq,
                })
                .collect();
            llama.forward_paged_continuous_batch(pool, kt, kv_pool, &mut items, scratch)
        };

        if let Err(e) = batch_res {
            let msg = e.to_string();
            for (_, mut s) in batch_slots {
                kv_pool.release_seq(&mut s.seq);
                let _ = s.lifecycle.fail(&msg);
                let _ = s.req.tx.send(StreamEvent::Error(msg.clone()));
            }
            continue;
        }

        let mut batch_non_finite = false;
        for (b_idx, (slot_idx, mut s)) in batch_slots.into_iter().enumerate() {
            let logits = scratch.logits_for(b_idx);
            if has_non_finite_logits(logits) {
                batch_non_finite = true;
                kv_pool.release_seq(&mut s.seq);
                let msg = "non-finite logits detected during decode; caches purged".to_string();
                let _ = s.lifecycle.fail(&msg);
                let _ = s.req.tx.send(StreamEvent::Error(msg));
                continue;
            }
            s.next_pos += 1;
            let next_tok = s
                .sampler
                .sample_with_bias(logits, &s.history, &s.req.params.logit_bias);
            let finished = s.handle_sampled_token(next_tok, tok);
            if finished || s.next_pos >= config.max_ctx {
                if !finished && !s.lifecycle.is_terminal() {
                    s.flush_and_finish(FinishReason::Length);
                }
                kv_pool.release_seq(&mut s.seq);
            } else {
                slots[slot_idx] = Some(s);
            }
        }
        if batch_non_finite {
            kv_pool.clear_unpinned_cache();
        }
    }
}

fn update_paged_telemetry(
    tel: &EngineTelemetry,
    active: usize,
    queued: usize,
    kv_pool: &PagedKvPool,
) {
    let st = kv_pool.stats();
    tel.active_requests.store(active, Ordering::Relaxed);
    tel.queued_requests.store(queued, Ordering::Relaxed);
    tel.paged_kv_free_pages
        .store(st.free_pages, Ordering::Relaxed);
    tel.paged_kv_total_pages
        .store(st.total_pages, Ordering::Relaxed);
    tel.paged_kv_cached_pages
        .store(st.cached_idle_pages, Ordering::Relaxed);
}

/// Fallback sequential + LRU `PrefixCache` worker loop for hybrid/recurrent models
/// (`Qwen3.5`, `Gemma 4`, `LFM2`, `Mamba2`, `Qwen4Exp`, `Inkling2`) and CPU multimodal models.
#[allow(clippy::too_many_arguments)]
fn run_hybrid_session_loop(
    session: &mut Session<'_>,
    tok: &Tokenizer,
    tmpl: &ChatTemplateEngine,
    pool: &ThreadPool,
    vision: Option<&VisionModel<'_>>,
    config: &EngineConfig,
    cmd_rx: std::sync::mpsc::Receiver<EngineCommand>,
    telemetry: &EngineTelemetry,
) {
    let mut queue: VecDeque<EngineRequest> = VecDeque::new();
    let ckpt_every = (config.prefix_cache_mib > 0).then_some(64usize);

    loop {
        if queue.is_empty() {
            telemetry.active_requests.store(0, Ordering::Relaxed);
            telemetry.queued_requests.store(0, Ordering::Relaxed);
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(EngineCommand::Submit(req)) => queue.push_back(*req),
                Ok(EngineCommand::Shutdown) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                EngineCommand::Submit(req) => queue.push_back(*req),
                EngineCommand::Shutdown => return,
            }
        }
        queue.retain(|r| !r.cancelled.load(Ordering::Acquire) && !r.tx.is_closed());
        let Some(req) = queue.pop_front() else {
            continue;
        };
        telemetry.active_requests.store(1, Ordering::Relaxed);
        telemetry
            .queued_requests
            .store(queue.len(), Ordering::Relaxed);

        let mut lc = RequestLifecycle::new(req.request_id.clone());
        let (prepared, mut tool_parser) =
            match prepare_prompt_and_parser(&req, tok, tmpl, vision.map(|v| (v, pool))) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = lc.fail(&msg);
                    let _ = req.tx.send(StreamEvent::Error(msg));
                    continue;
                }
            };
        let total_prompt_positions = prepared.total_positions();
        if total_prompt_positions == 0 || total_prompt_positions >= config.max_ctx {
            let msg = format!(
                "invalid prompt length {} (max_ctx={})",
                total_prompt_positions, config.max_ctx
            );
            let _ = lc.fail(&msg);
            let _ = req.tx.send(StreamEvent::Error(msg));
            continue;
        }
        let _ = lc.start_prefill();
        let (evaluated_tokens, cached_tokens, total_prompt_tokens, mut history) = match prepared {
            PreparedPrompt::TextOnly(prompt_tokens) => {
                match session.prefill_with_cache(pool, &prompt_tokens, ckpt_every) {
                    Ok(r) => (
                        r.evaluated_tokens,
                        r.cached_tokens,
                        r.total_tokens,
                        prompt_tokens,
                    ),
                    Err(e) => {
                        let msg = e.to_string();
                        let _ = lc.fail(&msg);
                        let _ = req.tx.send(StreamEvent::Error(msg));
                        continue;
                    }
                }
            }
            PreparedPrompt::Multimodal {
                segments,
                total_positions,
                history_tokens,
            } => {
                let chunks: Vec<MultimodalChunk<'_>> = segments
                    .iter()
                    .map(|seg| match seg {
                        PromptSegment::Tokens(toks) => MultimodalChunk::Tokens(toks.as_slice()),
                        PromptSegment::Image(vis) => MultimodalChunk::Image(vis),
                    })
                    .collect();
                match session.prefill_multimodal(pool, &chunks) {
                    Ok(pos) => (pos, 0usize, total_positions, history_tokens),
                    Err(e) => {
                        let msg = e.to_string();
                        let _ = lc.fail(&msg);
                        let _ = req.tx.send(StreamEvent::Error(msg));
                        continue;
                    }
                }
            }
        };
        if has_non_finite_logits(session.logits()) {
            session.purge_on_non_finite();
            let msg = "non-finite logits detected during prefill; cache purged".to_string();
            let _ = lc.fail(&msg);
            let _ = req.tx.send(StreamEvent::Error(msg));
            continue;
        }

        let _ = lc.start_decode();
        let mut sampler = Sampler::new(req.params.sampler, session.model.vocab_size());
        let mut holdback = StopHoldback::new(&req.params.stop_strings);
        let mut saw_tool_calls = false;
        let mut generated_count = 0usize;
        let mut finish_reason = FinishReason::Length;
        let mut failed = false;

        let mut next_tok =
            sampler.sample_with_bias(session.logits(), &history, &req.params.logit_bias);
        while generated_count < req.params.max_tokens {
            if req.cancelled.load(Ordering::Acquire) || req.tx.is_closed() {
                let _ = lc.cancel();
                failed = true;
                break;
            }
            if tok.is_stop_token(next_tok) {
                finish_reason = FinishReason::Stop;
                break;
            }
            history.push(next_tok);
            generated_count += 1;
            let bytes = tok.decode_token_bytes(next_tok);
            match holdback.push_bytes(&bytes) {
                HoldbackStep::Emit(s) => {
                    if let Some(ref mut p) = tool_parser {
                        let evs = p.feed_bytes(s.as_bytes());
                        emit_parsed_events(&req.tx, &req.request_id, evs, &mut saw_tool_calls);
                    } else {
                        let _ = req.tx.send(StreamEvent::ContentDelta(s));
                    }
                }
                HoldbackStep::Hold => {}
                HoldbackStep::Stopped {
                    text_before_stop, ..
                } => {
                    if !text_before_stop.is_empty() {
                        if let Some(ref mut p) = tool_parser {
                            let evs = p.feed_bytes(text_before_stop.as_bytes());
                            emit_parsed_events(&req.tx, &req.request_id, evs, &mut saw_tool_calls);
                        } else {
                            let _ = req.tx.send(StreamEvent::ContentDelta(text_before_stop));
                        }
                    }
                    finish_reason = FinishReason::Stop;
                    break;
                }
            }
            if generated_count >= req.params.max_tokens || session.pos() >= config.max_ctx {
                finish_reason = FinishReason::Length;
                break;
            }
            if let Err(e) = session.decode_step(pool, next_tok, true) {
                let msg = e.to_string();
                let _ = lc.fail(&msg);
                let _ = req.tx.send(StreamEvent::Error(msg));
                failed = true;
                break;
            }
            if has_non_finite_logits(session.logits()) {
                session.purge_on_non_finite();
                let msg = "non-finite logits detected during decode; cache purged".to_string();
                let _ = lc.fail(&msg);
                let _ = req.tx.send(StreamEvent::Error(msg));
                failed = true;
                break;
            }
            next_tok = sampler.sample_with_bias(session.logits(), &history, &req.params.logit_bias);
        }

        if !failed {
            let tail = holdback.finish();
            if !tail.is_empty() {
                if let Some(ref mut p) = tool_parser {
                    let evs = p.feed_bytes(tail.as_bytes());
                    emit_parsed_events(&req.tx, &req.request_id, evs, &mut saw_tool_calls);
                } else {
                    let _ = req.tx.send(StreamEvent::ContentDelta(tail));
                }
            }
            if let Some(ref mut p) = tool_parser {
                let evs = p.finish();
                emit_parsed_events(&req.tx, &req.request_id, evs, &mut saw_tool_calls);
            }
            if saw_tool_calls && finish_reason == FinishReason::Stop {
                finish_reason = FinishReason::ToolCalls;
            }
            let _ = lc.complete(finish_reason);
            let timings = build_timings(evaluated_tokens, cached_tokens, generated_count, &lc);
            let _ = req.tx.send(StreamEvent::Finished {
                finish_reason,
                prompt_tokens: total_prompt_tokens,
                cached_tokens,
                completion_tokens: generated_count,
                timings,
            });
        }
    }
}

#[cfg(feature = "cuda")]
fn build_chat_template(
    gguf: &GgufFile,
    tok: &Tokenizer,
    arch: &str,
    override_src: Option<&String>,
) -> Result<ChatTemplateEngine, TemplateError> {
    match override_src {
        Some(src) => {
            let bos = tok
                .bos_id
                .map(|id| String::from_utf8_lossy(&tok.decode_token_bytes(id)).into_owned())
                .unwrap_or_default();
            let eos = tok
                .eos_id
                .map(|id| String::from_utf8_lossy(&tok.decode_token_bytes(id)).into_owned())
                .unwrap_or_default();
            ChatTemplateEngine::new(src.clone(), bos, eos, arch)
        }
        None => ChatTemplateEngine::from_gguf(gguf),
    }
}

#[cfg(feature = "cuda")]
fn is_pure_greedy_params(params: &GenerationParams) -> bool {
    params.sampler.temperature == 0.0
        && params.logit_bias.is_empty()
        && (params.sampler.repeat_penalty - 1.0).abs() < 1e-6
        && params.sampler.frequency_penalty == 0.0
        && params.sampler.presence_penalty == 0.0
}

#[cfg(feature = "cuda")]
fn run_cuda_engine_worker(
    config: EngineConfig,
    gguf: GgufFile,
    tok: Tokenizer,
    init_tx: std::sync::mpsc::SyncSender<Result<ModelInfo, EngineError>>,
    cmd_rx: std::sync::mpsc::Receiver<EngineCommand>,
    telemetry: Arc<EngineTelemetry>,
) {
    let arch = match gguf.req_str("general.architecture") {
        Ok(a) => a.to_string(),
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    };
    let tmpl = match build_chat_template(&gguf, &tok, &arch, config.chat_template_override.as_ref())
    {
        Ok(t) => t,
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::Template(e)));
            return;
        }
    };
    let draft_reserve = config
        .mtp_path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| (m.len() as usize).saturating_add(16 * 1024 * 1024))
        .unwrap_or(0);
    let want_spec = config.spec_draft_k > 0 || config.mtp_path.is_some();

    let mut runner = match tm_cuda::CudaRunner::from_gguf_with_options(
        &gguf,
        config.max_ctx,
        config.kv_type,
        draft_reserve,
        want_spec,
    ) {
        Ok(r) => r,
        Err(e) => {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    };

    if !config.lora_specs.is_empty() {
        let mut lora_set = LoraSet::new();
        for (p, scale) in &config.lora_specs {
            match LoraAdapter::open(p) {
                Ok(ad) => lora_set.push(ad, *scale),
                Err(e) => {
                    let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                        "failed to load LoRA '{}': {e}",
                        p.display()
                    ))));
                    return;
                }
            }
        }
        if let Err(e) = runner.bind_lora(&gguf, &lora_set) {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    }

    if let Some(ref mp) = config.mtp_path {
        let mg = match GgufFile::open(mp) {
            Ok(g) => g,
            Err(e) => {
                let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                    "failed to open --mtp '{}': {e}",
                    mp.display()
                ))));
                return;
            }
        };
        if let Err(e) = runner.attach_mtp_gguf(&mg) {
            let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
            return;
        }
    } else if config.spec_draft_k > 0
        && matches!(runner, tm_cuda::CudaRunner::Qwen4Exp(_))
        && let Err(e) = runner.try_attach_builtin_nextn(&gguf)
    {
        let _ = init_tx.send(Err(EngineError::ModelLoad(e.to_string())));
        return;
    }

    if let tm_cuda::CudaRunner::Inkling2(ref ik) = runner
        && ik.has_host_offload_layers()
    {
        let _ = init_tx.send(Err(EngineError::ModelLoad(
            "CUDA serve does not yet support Inkling-2 host-offload layers; use full-VRAM GPU or CPU serve"
                .to_string(),
        )));
        return;
    }

    let mmproj_gguf = match config.mmproj_path {
        Some(ref mp) => match GgufFile::open(mp) {
            Ok(g) => Some(g),
            Err(e) => {
                let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                    "failed to open --mmproj '{}': {e}",
                    mp.display()
                ))));
                return;
            }
        },
        None => None,
    };
    let vision_model = match mmproj_gguf {
        Some(ref mg) => match VisionModel::from_gguf(mg) {
            Ok(vm) => {
                if vm.cfg.d_proj != runner.n_embd() {
                    let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                        "mmproj projection_dim {} does not match model n_embd {}",
                        vm.cfg.d_proj,
                        runner.n_embd()
                    ))));
                    return;
                }
                Some(vm)
            }
            Err(e) => {
                let _ = init_tx.send(Err(EngineError::ModelLoad(format!(
                    "failed to load --mmproj vision encoder: {e}"
                ))));
                return;
            }
        },
        None => None,
    };
    let has_vision = vision_model.is_some();
    let vision_pool = vision_model
        .as_ref()
        .map(|_| ThreadPool::new(config.threads));
    if let (Some(vm), Some(vp)) = (&vision_model, &vision_pool) {
        eprintln!(
            "[tm-server] Vision mmproj ready (zero-VRAM CPU mmap, threads={}): projector={:?} image_size={} patch_size={} d_proj={}",
            vp.num_threads(),
            vm.cfg.projector_type,
            vm.cfg.image_size,
            vm.cfg.patch_size,
            vm.cfg.d_proj
        );
    }

    let dev = runner.device_info();
    let dev_name = dev.name.clone();
    let sm_major = dev.cc_major;
    let sm_minor = dev.cc_minor;
    let vram_mib = runner.vram_allocated_bytes() as f64 / (1024.0 * 1024.0);
    let host_offload = runner.host_offloaded_moe_layers();
    let wmode = runner.weights_mode_override().unwrap_or_else(|| {
        if host_offload > 0 {
            format!("vram+dram_devicemap(offload_layers={host_offload})")
        } else {
            "all_vram".to_string()
        }
    });
    eprintln!(
        "[tm-server] CUDA backend ready: device='{dev_name}' (sm_{sm_major}{sm_minor}) vram_alloc={vram_mib:.1} MiB weights={wmode} kv={} max_ctx={} mtp={:?} draft_k={} vision={has_vision}",
        config.kv_type.as_str(),
        config.max_ctx,
        runner.builtin_spec_name(),
        config.spec_draft_k,
    );

    let model_id = config.model_id.clone().unwrap_or_else(|| {
        config
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tinymodel")
            .to_string()
    });
    let info = ModelInfo {
        model_id,
        arch: runner.arch().to_string(),
        backend: "cuda",
        device: Some(dev_name),
        vision: has_vision,
        vocab_size: runner.vocab_size(),
        n_layers: runner.n_layers(),
        max_ctx: config.max_ctx,
        max_slots: 1,
        uses_paged_kv: false,
        tool_format: tmpl.tool_format(),
        created_unix: now_unix_secs(),
    };
    let _ = init_tx.send(Ok(info));

    run_cuda_session_loop(
        &mut runner,
        &tok,
        &tmpl,
        vision_model.as_ref(),
        vision_pool.as_ref(),
        &config,
        cmd_rx,
        &telemetry,
    );
}

#[cfg(feature = "cuda")]
fn emit_text_through_holdback(
    bytes: &[u8],
    holdback: &mut StopHoldback,
    tool_parser: &mut Option<StreamingToolParser>,
    req: &EngineRequest,
    saw_tool_calls: &mut bool,
) -> bool {
    match holdback.push_bytes(bytes) {
        HoldbackStep::Emit(s) => {
            if let Some(p) = tool_parser.as_mut() {
                let evs = p.feed_bytes(s.as_bytes());
                emit_parsed_events(&req.tx, &req.request_id, evs, saw_tool_calls);
            } else {
                let _ = req.tx.send(StreamEvent::ContentDelta(s));
            }
            false
        }
        HoldbackStep::Hold => false,
        HoldbackStep::Stopped {
            text_before_stop, ..
        } => {
            if !text_before_stop.is_empty() {
                if let Some(p) = tool_parser.as_mut() {
                    let evs = p.feed_bytes(text_before_stop.as_bytes());
                    emit_parsed_events(&req.tx, &req.request_id, evs, saw_tool_calls);
                } else {
                    let _ = req.tx.send(StreamEvent::ContentDelta(text_before_stop));
                }
            }
            true
        }
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_cuda_session_loop(
    runner: &mut tm_cuda::CudaRunner,
    tok: &Tokenizer,
    tmpl: &ChatTemplateEngine,
    vision: Option<&VisionModel<'_>>,
    vision_pool: Option<&ThreadPool>,
    config: &EngineConfig,
    cmd_rx: std::sync::mpsc::Receiver<EngineCommand>,
    telemetry: &EngineTelemetry,
) {
    let mut queue: VecDeque<EngineRequest> = VecDeque::new();
    let mut gpu_tokens: Vec<u32> = Vec::with_capacity(config.max_ctx);
    let mut gpu_cache_valid = true;
    let mut committed_buf: Vec<u32> = Vec::with_capacity(tm_models::MAX_SPEC_WINDOW + 1);
    let vocab_size = runner.vocab_size();

    loop {
        if queue.is_empty() {
            telemetry.active_requests.store(0, Ordering::Relaxed);
            telemetry.queued_requests.store(0, Ordering::Relaxed);
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(EngineCommand::Submit(req)) => queue.push_back(*req),
                Ok(EngineCommand::Shutdown) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                EngineCommand::Submit(req) => queue.push_back(*req),
                EngineCommand::Shutdown => return,
            }
        }
        queue.retain(|r| !r.cancelled.load(Ordering::Acquire) && !r.tx.is_closed());
        let Some(req) = queue.pop_front() else {
            continue;
        };
        telemetry.active_requests.store(1, Ordering::Relaxed);
        telemetry
            .queued_requests
            .store(queue.len(), Ordering::Relaxed);

        let mut lc = RequestLifecycle::new(req.request_id.clone());
        let (prepared, mut tool_parser) =
            match prepare_prompt_and_parser(&req, tok, tmpl, vision.zip(vision_pool)) {
                Ok(v) => v,
                Err(msg) => {
                    let _ = lc.fail(&msg);
                    let _ = req.tx.send(StreamEvent::Error(msg));
                    continue;
                }
            };
        let total_prompt_positions = prepared.total_positions();
        if total_prompt_positions == 0 || total_prompt_positions >= config.max_ctx {
            let msg = format!(
                "invalid prompt length {} (max_ctx={})",
                total_prompt_positions, config.max_ctx
            );
            let _ = lc.fail(&msg);
            let _ = req.tx.send(StreamEvent::Error(msg));
            continue;
        }
        let is_multimodal = prepared.is_multimodal();

        let _ = lc.start_prefill();
        let mut sampler = Sampler::new(req.params.sampler, vocab_size);
        let mut prefill_next_tok: Option<u32> = None;
        let mut prefill_failed = false;
        let mut cur_pos = 0usize;
        let cached_tokens: usize;
        let evaluated_tokens: usize;
        let mut history: Vec<u32>;

        match prepared {
            PreparedPrompt::TextOnly(prompt_tokens) => {
                cached_tokens = if gpu_cache_valid
                    && !gpu_tokens.is_empty()
                    && prompt_tokens.len() > gpu_tokens.len()
                    && prompt_tokens.starts_with(&gpu_tokens)
                {
                    gpu_tokens.len()
                } else {
                    if let Err(e) = runner.reset_state() {
                        gpu_tokens.clear();
                        gpu_cache_valid = false;
                        let msg = e.to_string();
                        let _ = lc.fail(&msg);
                        let _ = req.tx.send(StreamEvent::Error(msg));
                        continue;
                    }
                    gpu_tokens.clear();
                    gpu_cache_valid = true;
                    0
                };
                cur_pos = cached_tokens;
                let to_eval = &prompt_tokens[cached_tokens..];
                evaluated_tokens = to_eval.len();
                history = prompt_tokens.clone();

                let mut offset = 0usize;
                while offset < to_eval.len() {
                    if offset > 0 && (req.cancelled.load(Ordering::Acquire) || req.tx.is_closed()) {
                        let _ = runner.reset_state();
                        gpu_tokens.clear();
                        gpu_cache_valid = false;
                        let _ = lc.cancel();
                        prefill_failed = true;
                        break;
                    }
                    let chunk_len =
                        (to_eval.len() - offset).min(tm_cuda::llama_runner::MAX_CUDA_BATCH);
                    let chunk = &to_eval[offset..offset + chunk_len];
                    let start_pos = cached_tokens + offset;
                    let is_last = offset + chunk_len == to_eval.len();
                    match runner.forward_batch(chunk, start_pos, is_last) {
                        Ok(logits) => {
                            gpu_tokens.extend_from_slice(chunk);
                            cur_pos += chunk_len;
                            if is_last {
                                if has_non_finite_logits(logits) {
                                    let _ = runner.reset_state();
                                    gpu_tokens.clear();
                                    gpu_cache_valid = false;
                                    let msg =
                                        "non-finite logits detected during CUDA prefill; state reset"
                                            .to_string();
                                    let _ = lc.fail(&msg);
                                    let _ = req.tx.send(StreamEvent::Error(msg));
                                    prefill_failed = true;
                                    break;
                                }
                                prefill_next_tok = Some(sampler.sample_with_bias(
                                    logits,
                                    &history,
                                    &req.params.logit_bias,
                                ));
                            }
                        }
                        Err(e) => {
                            let _ = runner.reset_state();
                            gpu_tokens.clear();
                            gpu_cache_valid = false;
                            let msg = e.to_string();
                            let _ = lc.fail(&msg);
                            let _ = req.tx.send(StreamEvent::Error(msg));
                            prefill_failed = true;
                            break;
                        }
                    }
                    offset += chunk_len;
                }
            }
            PreparedPrompt::Multimodal {
                segments,
                total_positions,
                history_tokens,
            } => {
                if let Err(e) = runner.reset_state() {
                    gpu_tokens.clear();
                    gpu_cache_valid = false;
                    let msg = e.to_string();
                    let _ = lc.fail(&msg);
                    let _ = req.tx.send(StreamEvent::Error(msg));
                    continue;
                }
                gpu_tokens.clear();
                gpu_cache_valid = false;
                cached_tokens = 0;
                evaluated_tokens = total_positions;
                history = history_tokens;

                for seg in &segments {
                    if cur_pos > 0 && (req.cancelled.load(Ordering::Acquire) || req.tx.is_closed())
                    {
                        let _ = runner.reset_state();
                        let _ = lc.cancel();
                        prefill_failed = true;
                        break;
                    }
                    match seg {
                        PromptSegment::Tokens(toks) => {
                            let mut offset = 0usize;
                            while offset < toks.len() {
                                if cur_pos > 0
                                    && (req.cancelled.load(Ordering::Acquire) || req.tx.is_closed())
                                {
                                    let _ = runner.reset_state();
                                    let _ = lc.cancel();
                                    prefill_failed = true;
                                    break;
                                }
                                let chunk_len = (toks.len() - offset)
                                    .min(tm_cuda::llama_runner::MAX_CUDA_BATCH);
                                let chunk = &toks[offset..offset + chunk_len];
                                let is_last = cur_pos + chunk_len == total_positions;
                                match runner.forward_batch(chunk, cur_pos, is_last) {
                                    Ok(logits) => {
                                        cur_pos += chunk_len;
                                        if is_last {
                                            if has_non_finite_logits(logits) {
                                                let _ = runner.reset_state();
                                                let msg =
                                                    "non-finite logits detected during CUDA multimodal prefill; state reset"
                                                        .to_string();
                                                let _ = lc.fail(&msg);
                                                let _ = req.tx.send(StreamEvent::Error(msg));
                                                prefill_failed = true;
                                                break;
                                            }
                                            prefill_next_tok = Some(sampler.sample_with_bias(
                                                logits,
                                                &history,
                                                &req.params.logit_bias,
                                            ));
                                        }
                                    }
                                    Err(e) => {
                                        let _ = runner.reset_state();
                                        let msg = e.to_string();
                                        let _ = lc.fail(&msg);
                                        let _ = req.tx.send(StreamEvent::Error(msg));
                                        prefill_failed = true;
                                        break;
                                    }
                                }
                                offset += chunk_len;
                            }
                            if prefill_failed {
                                break;
                            }
                        }
                        PromptSegment::Image(vis) => {
                            if vis.n_tokens == 0 {
                                continue;
                            }
                            let is_last = cur_pos + vis.n_tokens == total_positions;
                            match runner.forward_embed_batch(
                                &vis.embeddings,
                                vis.n_tokens,
                                cur_pos,
                                is_last,
                            ) {
                                Ok(logits) => {
                                    cur_pos += vis.n_tokens;
                                    if is_last {
                                        if has_non_finite_logits(logits) {
                                            let _ = runner.reset_state();
                                            let msg =
                                                "non-finite logits detected during CUDA vision prefill; state reset"
                                                    .to_string();
                                            let _ = lc.fail(&msg);
                                            let _ = req.tx.send(StreamEvent::Error(msg));
                                            prefill_failed = true;
                                            break;
                                        }
                                        prefill_next_tok = Some(sampler.sample_with_bias(
                                            logits,
                                            &history,
                                            &req.params.logit_bias,
                                        ));
                                    }
                                }
                                Err(e) => {
                                    let _ = runner.reset_state();
                                    let msg = e.to_string();
                                    let _ = lc.fail(&msg);
                                    let _ = req.tx.send(StreamEvent::Error(msg));
                                    prefill_failed = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if prefill_failed {
            continue;
        }
        let Some(mut next_tok) = prefill_next_tok else {
            continue;
        };

        let _ = lc.start_decode();
        let mut holdback = StopHoldback::new(&req.params.stop_strings);
        let mut saw_tool_calls = false;
        let mut generated_count = 0usize;
        let mut finish_reason = FinishReason::Length;
        let mut failed = false;
        let pure_greedy = is_pure_greedy_params(&req.params);
        let use_mtp = pure_greedy
            && config.spec_draft_k > 0
            && runner.builtin_spec_name().is_some()
            && (!is_multimodal || matches!(runner, tm_cuda::CudaRunner::Qwen4Exp(_)));

        while generated_count < req.params.max_tokens {
            if req.cancelled.load(Ordering::Acquire) || req.tx.is_closed() {
                let _ = lc.cancel();
                failed = true;
                break;
            }
            if tok.is_stop_token(next_tok) {
                finish_reason = FinishReason::Stop;
                break;
            }
            history.push(next_tok);
            generated_count += 1;
            let bytes = tok.decode_token_bytes(next_tok);
            if emit_text_through_holdback(
                &bytes,
                &mut holdback,
                &mut tool_parser,
                &req,
                &mut saw_tool_calls,
            ) {
                finish_reason = FinishReason::Stop;
                break;
            }
            if generated_count >= req.params.max_tokens || cur_pos >= config.max_ctx {
                finish_reason = FinishReason::Length;
                break;
            }

            let pos = cur_pos;
            if use_mtp {
                let rem_gen = req.params.max_tokens - generated_count;
                let rem_ctx = config.max_ctx.saturating_sub(pos + 1);
                let ask_k = config
                    .spec_draft_k
                    .min(tm_models::MAX_SPEC_WINDOW)
                    .min(rem_gen.saturating_sub(1))
                    .min(rem_ctx);
                if ask_k > 0 {
                    match runner.spec_step_builtin_greedy(next_tok, pos, ask_k, &mut committed_buf)
                    {
                        Ok(_) if !committed_buf.is_empty() => {
                            cur_pos += 1;
                            if gpu_cache_valid {
                                gpu_tokens.push(next_tok);
                            }
                            let last_idx = committed_buf.len() - 1;
                            let mut stopped_mid = false;
                            for &ct in &committed_buf[..last_idx] {
                                cur_pos += 1;
                                if gpu_cache_valid {
                                    gpu_tokens.push(ct);
                                }
                                if tok.is_stop_token(ct) {
                                    finish_reason = FinishReason::Stop;
                                    gpu_tokens.clear();
                                    gpu_cache_valid = false;
                                    stopped_mid = true;
                                    break;
                                }
                                history.push(ct);
                                generated_count += 1;
                                let cbytes = tok.decode_token_bytes(ct);
                                if emit_text_through_holdback(
                                    &cbytes,
                                    &mut holdback,
                                    &mut tool_parser,
                                    &req,
                                    &mut saw_tool_calls,
                                ) {
                                    finish_reason = FinishReason::Stop;
                                    gpu_tokens.clear();
                                    gpu_cache_valid = false;
                                    stopped_mid = true;
                                    break;
                                }
                                if generated_count >= req.params.max_tokens {
                                    finish_reason = FinishReason::Length;
                                    gpu_tokens.clear();
                                    gpu_cache_valid = false;
                                    stopped_mid = true;
                                    break;
                                }
                            }
                            if stopped_mid {
                                break;
                            }
                            next_tok = committed_buf[last_idx];
                            continue;
                        }
                        Ok(_) => {
                            let _ = runner.reset_state();
                            gpu_tokens.clear();
                            gpu_cache_valid = false;
                            let msg = "CUDA MTP step returned empty commit window".to_string();
                            let _ = lc.fail(&msg);
                            let _ = req.tx.send(StreamEvent::Error(msg));
                            failed = true;
                            break;
                        }
                        Err(e) => {
                            let _ = runner.reset_state();
                            gpu_tokens.clear();
                            gpu_cache_valid = false;
                            let msg = e.to_string();
                            let _ = lc.fail(&msg);
                            let _ = req.tx.send(StreamEvent::Error(msg));
                            failed = true;
                            break;
                        }
                    }
                }
            }

            if pure_greedy {
                match runner.forward_token_greedy(next_tok, pos) {
                    Ok(sampled) => {
                        cur_pos += 1;
                        if gpu_cache_valid {
                            gpu_tokens.push(next_tok);
                        }
                        next_tok = sampled;
                    }
                    Err(e) => {
                        let _ = runner.reset_state();
                        gpu_tokens.clear();
                        gpu_cache_valid = false;
                        let msg = e.to_string();
                        let _ = lc.fail(&msg);
                        let _ = req.tx.send(StreamEvent::Error(msg));
                        failed = true;
                        break;
                    }
                }
            } else {
                match runner.forward_token(next_tok, pos, true) {
                    Ok(logits) => {
                        if has_non_finite_logits(logits) {
                            let _ = runner.reset_state();
                            gpu_tokens.clear();
                            gpu_cache_valid = false;
                            let msg = "non-finite logits detected during CUDA decode; state reset"
                                .to_string();
                            let _ = lc.fail(&msg);
                            let _ = req.tx.send(StreamEvent::Error(msg));
                            failed = true;
                            break;
                        }
                        cur_pos += 1;
                        if gpu_cache_valid {
                            gpu_tokens.push(next_tok);
                        }
                        next_tok =
                            sampler.sample_with_bias(logits, &history, &req.params.logit_bias);
                    }
                    Err(e) => {
                        let _ = runner.reset_state();
                        gpu_tokens.clear();
                        gpu_cache_valid = false;
                        let msg = e.to_string();
                        let _ = lc.fail(&msg);
                        let _ = req.tx.send(StreamEvent::Error(msg));
                        failed = true;
                        break;
                    }
                }
            }
        }

        if !failed {
            let tail = holdback.finish();
            if !tail.is_empty() {
                if let Some(ref mut p) = tool_parser {
                    let evs = p.feed_bytes(tail.as_bytes());
                    emit_parsed_events(&req.tx, &req.request_id, evs, &mut saw_tool_calls);
                } else {
                    let _ = req.tx.send(StreamEvent::ContentDelta(tail));
                }
            }
            if let Some(ref mut p) = tool_parser {
                let evs = p.finish();
                emit_parsed_events(&req.tx, &req.request_id, evs, &mut saw_tool_calls);
            }
            if saw_tool_calls && finish_reason == FinishReason::Stop {
                finish_reason = FinishReason::ToolCalls;
            }
            let _ = lc.complete(finish_reason);
            let timings = build_timings(evaluated_tokens, cached_tokens, generated_count, &lc);
            let _ = req.tx.send(StreamEvent::Finished {
                finish_reason,
                prompt_tokens: total_prompt_positions,
                cached_tokens,
                completion_tokens: generated_count,
                timings,
            });
        }
    }
}
