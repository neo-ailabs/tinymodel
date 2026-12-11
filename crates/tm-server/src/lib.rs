#![forbid(unsafe_code)]

//! OpenAI-compatible HTTP server, HuggingFace Jinja2 chat templates (`minijinja`),
//! template-selected streaming tool calling parser, request lifecycle state machine,
//! and multi-slot continuous-batching Paged KV inference engine (`M5`).

pub mod engine;
pub mod http;
pub mod lifecycle;
pub mod template;
pub mod tool_parser;
pub mod types;
pub mod vision;

pub use engine::{
    EngineConfig, EngineError, GenerationInput, GenerationParams, ModelInfo, RequestCancelGuard,
    ServerEngine, ServerEngineHandle, StreamEvent,
};
pub use http::{
    HttpState, api_key_from_env, build_router, serve_addr, serve_addr_blocking, serve_listener,
};
pub use lifecycle::{FinishReason, LifecycleError, RequestLifecycle, RequestState, RunPhase};
pub use template::{
    ChatTemplateEngine, TemplateError, normalize_messages_for_jinja, prompt_opens_think,
};
pub use tool_parser::{
    CanonicalEvent, ParseEvent, ParsedToolCall, StreamingToolParser, ToolFormat, ToolParamSchemas,
    coalesce_events, extract_param_schemas, parse_tool_calls_complete,
    sanitize_python_json_literals,
};
pub use types::{
    AssistantToolCall, ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessage, ChatResponseMessage, CompletionChoice,
    CompletionChunk, CompletionRequest, CompletionResponse, HealthResponse, LlamaTimings,
    MessageContent, ModelListResponse, ModelObject, OpenAiErrorBody, OpenAiErrorEnvelope,
    PromptTokensDetails, ResponseToolCall, ResponseToolCallFunction, StopParam, StreamOptions,
    ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta, ToolChoice, ToolDefinition,
    ToolFunctionDef, Usage,
};
pub use vision::{PreparedPrompt, PromptSegment, decode_image_source, messages_have_images};
