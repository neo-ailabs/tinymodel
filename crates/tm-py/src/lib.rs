#![deny(unsafe_code)]

//! PyO3 `abi3-py39` Python bindings for `tinymodel` (`F-22`).
//!
//! Contains zero hand-written `unsafe` blocks: delegates owned model/session lifetime management
//! to `tm_ffi::safe::{SafeModel, SafeSession}` and releases the Python GIL (`py.detach`) during
//! all model loading, prefill, decode, and generation calls.

use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tm_core::KvType;
use tm_ffi::safe::{SafeError, SafeModel, SafeSession};
use tm_models::SamplerConfig;
use tm_server::{
    ChatMessage, ChatTemplateEngine, ParseEvent, StreamingToolParser as RustToolParser,
    ToolDefinition, ToolFormat, ToolParamSchemas, parse_tool_calls_complete,
};

enum SmallErr {
    InvalidArg(String),
    Runtime(String),
}

impl From<SafeError> for SmallErr {
    fn from(e: SafeError) -> Self {
        match e {
            SafeError::InvalidArg(m) => Self::InvalidArg(m),
            other => Self::Runtime(other.to_string()),
        }
    }
}

fn map_small_err(e: SmallErr) -> PyErr {
    match e {
        SmallErr::InvalidArg(m) => PyValueError::new_err(m),
        SmallErr::Runtime(m) => PyRuntimeError::new_err(m),
    }
}

fn map_err(e: SafeError) -> PyErr {
    map_small_err(SmallErr::from(e))
}

fn parse_kv_type(raw: &str) -> PyResult<KvType> {
    match raw.to_ascii_lowercase().as_str() {
        "f16" => Ok(KvType::F16),
        "q8_0" | "q8" => Ok(KvType::Q8_0),
        _ => Err(PyValueError::new_err(format!(
            "unsupported kv_type '{raw}' (expected 'f16' or 'q8_0')"
        ))),
    }
}

fn parse_tool_format(raw: &str) -> PyResult<ToolFormat> {
    match raw.to_ascii_lowercase().as_str() {
        "xml_function" | "qwen35" => Ok(ToolFormat::XmlFunction),
        "xml_json" | "qwen3" | "hermes" => Ok(ToolFormat::XmlJson),
        "llama_json" | "llama" | "mistral" => Ok(ToolFormat::LlamaJson),
        "none" => Ok(ToolFormat::None),
        _ => Err(PyValueError::new_err(format!(
            "unsupported tool format '{raw}' (expected 'xml_function', 'xml_json', 'llama_json', 'none')"
        ))),
    }
}

/// Sampling hyperparameters for Python `Session.generate`.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct SamplerParams {
    #[pyo3(get, set)]
    pub temperature: f32,
    #[pyo3(get, set)]
    pub top_k: usize,
    #[pyo3(get, set)]
    pub top_p: f32,
    #[pyo3(get, set)]
    pub min_p: f32,
    #[pyo3(get, set)]
    pub repeat_penalty: f32,
    #[pyo3(get, set)]
    pub frequency_penalty: f32,
    #[pyo3(get, set)]
    pub presence_penalty: f32,
    #[pyo3(get, set)]
    pub seed: u64,
}

#[pymethods]
impl SamplerParams {
    #[new]
    #[pyo3(signature = (
        temperature = 0.0,
        top_k = 40,
        top_p = 0.95,
        min_p = 0.0,
        repeat_penalty = 1.0,
        frequency_penalty = 0.0,
        presence_penalty = 0.0,
        seed = 42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        temperature: f32,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        repeat_penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
        seed: u64,
    ) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            frequency_penalty,
            presence_penalty,
            seed,
        }
    }
}

impl From<&SamplerParams> for SamplerConfig {
    fn from(p: &SamplerParams) -> Self {
        Self {
            temperature: p.temperature.max(0.0),
            top_k: p.top_k,
            top_p: p.top_p.clamp(0.0, 1.0),
            min_p: p.min_p.clamp(0.0, 1.0),
            repeat_penalty: if p.repeat_penalty > 0.0 {
                p.repeat_penalty
            } else {
                1.0
            },
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            seed: p.seed,
        }
    }
}

/// Loaded GGUF model handle (`Send + Sync`, thread-safe across sessions).
#[pyclass]
pub struct Model {
    inner: SafeModel,
}

#[pymethods]
impl Model {
    /// Opens and validates a GGUF model (optionally with `(lora_path, scale)` pairs).
    #[new]
    #[pyo3(signature = (path, threads = 0, loras = None))]
    fn new(
        py: Python<'_>,
        path: String,
        threads: usize,
        loras: Option<Vec<(String, f32)>>,
    ) -> PyResult<Self> {
        let lora_owned: Vec<(PathBuf, f32)> = loras
            .unwrap_or_default()
            .into_iter()
            .map(|(p, s)| (PathBuf::from(p), s))
            .collect();
        let inner = py
            .detach(move || {
                let refs: Vec<(&Path, f32)> =
                    lora_owned.iter().map(|(p, s)| (p.as_path(), *s)).collect();
                SafeModel::load(Path::new(&path), threads, &refs).map_err(SmallErr::from)
            })
            .map_err(map_small_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn arch(&self) -> &str {
        self.inner.arch()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn n_embd(&self) -> usize {
        self.inner.n_embd()
    }

    #[getter]
    fn n_layers(&self) -> usize {
        self.inner.n_layers()
    }

    #[getter]
    fn tool_format(&self) -> &'static str {
        match self.inner.tool_format() {
            ToolFormat::XmlFunction => "xml_function",
            ToolFormat::XmlJson => "xml_json",
            ToolFormat::LlamaJson => "llama_json",
            ToolFormat::None => "none",
        }
    }

    #[pyo3(signature = (text, add_bos = false))]
    fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.inner.encode(text, add_bos)
    }

    fn decode(&self, ids: Vec<u32>) -> String {
        self.inner.decode(&ids)
    }

    /// Renders OpenAI-format `messages_json` (+ optional `tools_json`) via the model's Jinja2 template.
    #[pyo3(signature = (messages_json, tools_json = None, add_generation_prompt = true, enable_thinking = None))]
    fn render_chat(
        &self,
        messages_json: &str,
        tools_json: Option<&str>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> PyResult<String> {
        let msgs: Vec<ChatMessage> = serde_json::from_str(messages_json)
            .map_err(|e| PyValueError::new_err(format!("invalid messages_json: {e}")))?;
        let tools: Option<Vec<ToolDefinition>> = match tools_json {
            Some(s) => Some(
                serde_json::from_str(s)
                    .map_err(|e| PyValueError::new_err(format!("invalid tools_json: {e}")))?,
            ),
            None => None,
        };
        self.inner
            .render_chat(
                &msgs,
                tools.as_deref(),
                add_generation_prompt,
                enable_thinking,
            )
            .map_err(map_err)
    }

    /// Creates a new inference `Session` backed by this model.
    #[pyo3(signature = (max_ctx = 4096, kv_type = "f16", prefix_cache_mib = 32))]
    fn session(&self, max_ctx: usize, kv_type: &str, prefix_cache_mib: usize) -> PyResult<Session> {
        let kv = parse_kv_type(kv_type)?;
        Ok(Session {
            inner: self.inner.new_session(max_ctx, kv, prefix_cache_mib),
        })
    }
}

/// Stateful inference session (can safely outlive the Python `Model` handle).
#[pyclass]
pub struct Session {
    inner: SafeSession,
}

#[pymethods]
impl Session {
    #[getter]
    fn pos(&self) -> usize {
        self.inner.pos()
    }

    #[getter]
    fn max_ctx(&self) -> usize {
        self.inner.max_ctx()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn clear_cache(&mut self) {
        self.inner.clear_cache();
    }

    fn prefill(&mut self, py: Python<'_>, token_ids: Vec<u32>) -> PyResult<(usize, usize)> {
        let rep = py
            .detach(|| self.inner.prefill(&token_ids).map_err(SmallErr::from))
            .map_err(map_small_err)?;
        Ok((rep.cached_tokens, rep.evaluated_tokens))
    }

    fn step(&mut self, py: Python<'_>, token_id: u32) -> PyResult<Vec<f32>> {
        let logits = py
            .detach(|| {
                self.inner
                    .step(token_id)
                    .map(|s| s.to_vec())
                    .map_err(SmallErr::from)
            })
            .map_err(map_small_err)?;
        Ok(logits)
    }

    #[pyo3(signature = (prompt, max_tokens = 128, sampler = None, stop = None))]
    fn generate(
        &mut self,
        py: Python<'_>,
        prompt: String,
        max_tokens: usize,
        sampler: Option<PyRef<'_, SamplerParams>>,
        stop: Option<Vec<String>>,
    ) -> PyResult<String> {
        let cfg: SamplerConfig = sampler
            .as_deref()
            .map(SamplerConfig::from)
            .unwrap_or_default();
        let stops = stop.unwrap_or_default();
        let res = py
            .detach(|| {
                self.inner
                    .generate(&prompt, cfg, max_tokens, &stops)
                    .map_err(SmallErr::from)
            })
            .map_err(map_small_err)?;
        Ok(res.text)
    }

    /// Executes an OpenAI `ChatCompletionRequest` JSON payload and returns the JSON response string.
    fn chat_json(&mut self, py: Python<'_>, request_json: String) -> PyResult<String> {
        py.detach(|| self.inner.chat_json(&request_json).map_err(SmallErr::from))
            .map_err(map_small_err)
    }

    /// Saves KV/recurrent session state to disk (`F-15`).
    fn save_state(&self, path: &str, history_ids: Vec<u32>) -> PyResult<()> {
        self.inner
            .save_state_file(Path::new(path), &history_ids)
            .map_err(map_err)
    }

    /// Validates and restores session state from disk (`F-15`), returning `history_ids`.
    fn load_state(&mut self, path: &str) -> PyResult<Vec<u32>> {
        self.inner.load_state_file(Path::new(path)).map_err(map_err)
    }
}

/// Standalone HuggingFace Jinja2 chat template renderer.
#[pyclass]
pub struct ChatTemplate {
    inner: ChatTemplateEngine,
}

#[pymethods]
impl ChatTemplate {
    #[new]
    #[pyo3(signature = (template_source, bos_token = "", eos_token = "", arch = "llama"))]
    fn new(
        template_source: String,
        bos_token: &str,
        eos_token: &str,
        arch: &str,
    ) -> PyResult<Self> {
        let inner = ChatTemplateEngine::new(template_source, bos_token, eos_token, arch)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (messages_json, tools_json = None, add_generation_prompt = true, enable_thinking = None))]
    fn render(
        &self,
        messages_json: &str,
        tools_json: Option<&str>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> PyResult<String> {
        let msgs: Vec<ChatMessage> = serde_json::from_str(messages_json)
            .map_err(|e| PyValueError::new_err(format!("invalid messages_json: {e}")))?;
        let tools: Option<Vec<ToolDefinition>> = match tools_json {
            Some(s) => Some(
                serde_json::from_str(s)
                    .map_err(|e| PyValueError::new_err(format!("invalid tools_json: {e}")))?,
            ),
            None => None,
        };
        self.inner
            .render(
                &msgs,
                tools.as_deref(),
                add_generation_prompt,
                enable_thinking,
            )
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

/// Streaming chunk-invariant tool-calling & `<think>` parser exposed to Python.
#[pyclass]
pub struct StreamingToolParser {
    inner: RustToolParser,
}

#[pymethods]
impl StreamingToolParser {
    #[new]
    #[pyo3(signature = (format = "xml_json", initial_in_think = false, schemas_json = None))]
    fn new(format: &str, initial_in_think: bool, schemas_json: Option<&str>) -> PyResult<Self> {
        let fmt = parse_tool_format(format)?;
        let schemas: ToolParamSchemas = match schemas_json {
            Some(s) => serde_json::from_str(s)
                .map_err(|e| PyValueError::new_err(format!("invalid schemas_json: {e}")))?,
            None => ToolParamSchemas::new(),
        };
        Ok(Self {
            inner: RustToolParser::new(fmt, initial_in_think, schemas),
        })
    }

    /// Feeds raw UTF-8/arbitrary bytes and returns a JSON array of incremental events.
    fn feed_bytes(&mut self, chunk: &[u8]) -> PyResult<String> {
        let evs: Vec<ParseEvent> = self.inner.feed_bytes(chunk);
        serde_json::to_string(&evs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Flushes remaining buffered events at EOF and returns a JSON array.
    fn finish(&mut self) -> PyResult<String> {
        let evs: Vec<ParseEvent> = self.inner.finish();
        serde_json::to_string(&evs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

/// Parses a complete assistant response into canonical events JSON (`Reasoning` / `Content` / `ToolCall`).
#[pyfunction]
#[pyo3(signature = (text, format = "xml_json", initial_in_think = false, schemas_json = None))]
fn parse_tool_calls(
    text: &str,
    format: &str,
    initial_in_think: bool,
    schemas_json: Option<&str>,
) -> PyResult<String> {
    let fmt = parse_tool_format(format)?;
    let schemas: ToolParamSchemas = match schemas_json {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("invalid schemas_json: {e}")))?,
        None => ToolParamSchemas::new(),
    };
    let events = parse_tool_calls_complete(text, fmt, initial_in_think, schemas);
    serde_json::to_string(&events).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pymodule]
fn _tinymodel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Model>()?;
    m.add_class::<Session>()?;
    m.add_class::<SamplerParams>()?;
    m.add_class::<ChatTemplate>()?;
    m.add_class::<StreamingToolParser>()?;
    m.add_function(wrap_pyfunction!(parse_tool_calls, m)?)?;
    Ok(())
}
