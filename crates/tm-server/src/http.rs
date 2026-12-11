//! OpenAI-compatible HTTP router (`axum 0.8`) with SSE streaming, tool-calling deltas,
//! client-disconnect cancellation, and optional `TM_API_KEY` Bearer authentication.

use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use tm_models::SamplerConfig;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

use crate::engine::{
    EngineError, GenerationInput, GenerationParams, RequestCancelGuard, ServerEngineHandle,
    StreamEvent,
};
use crate::types::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatResponseMessage, CompletionChoice, CompletionChunk,
    CompletionChunkChoice, CompletionRequest, CompletionResponse, LlamaTimings, ModelListResponse,
    ModelObject, OpenAiErrorBody, OpenAiErrorEnvelope, PromptTokensDetails, ResponseToolCall,
    ResponseToolCallFunction, StopParam, ToolCallDelta, ToolCallFunctionDelta, ToolChoice, Usage,
};

#[derive(Clone)]
pub struct HttpState {
    pub engine: ServerEngineHandle,
    pub api_key: Option<Arc<String>>,
}

/// Builds the OpenAI-compatible [`Router`].
pub fn build_router(engine: ServerEngineHandle, api_key: Option<String>) -> Router {
    let state = HttpState {
        engine,
        api_key: api_key.filter(|k| !k.is_empty()).map(Arc::new),
    };
    let v1 = Router::new()
        .route("/models", get(handle_models))
        .route("/chat/completions", post(handle_chat_completions))
        .route("/completions", post(handle_completions))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            bearer_auth_middleware,
        ));

    Router::new()
        .route("/health", get(handle_health))
        .nest("/v1", v1)
        // Allow up to 64 MiB JSON payloads for high-resolution Base64 multimodal image requests.
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

/// Reads optional `TM_API_KEY` from the environment (`docs/SETTINGS.md`).
pub fn api_key_from_env() -> Option<String> {
    std::env::var("TM_API_KEY").ok().filter(|v| !v.is_empty())
}

/// Serves HTTP on an already-bound `TcpListener` (ideal for tests with `127.0.0.1:0`).
pub async fn serve_listener(
    listener: TcpListener,
    engine: ServerEngineHandle,
    api_key: Option<String>,
) -> Result<(), std::io::Error> {
    let app = build_router(engine, api_key);
    axum::serve(listener, app).await
}

/// Binds `addr` and serves OpenAI-compatible HTTP until Ctrl-C / shutdown signal.
pub async fn serve_addr(
    addr: SocketAddr,
    engine: ServerEngineHandle,
    api_key: Option<String>,
) -> Result<(), std::io::Error> {
    let listener = TcpListener::bind(addr).await?;
    let app = build_router(engine, api_key);
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
}

/// Blocking entry point creating a multi-threaded Tokio runtime for CLI `tinymodel serve`.
pub fn serve_addr_blocking(
    addr: SocketAddr,
    engine: ServerEngineHandle,
    api_key: Option<String>,
) -> Result<(), std::io::Error> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(serve_addr(addr, engine, api_key))
}

fn error_response(
    status: StatusCode,
    err_type: &'static str,
    code: &'static str,
    msg: String,
) -> Response {
    (
        status,
        Json(OpenAiErrorEnvelope {
            error: OpenAiErrorBody {
                message: msg,
                err_type,
                code,
            },
        }),
    )
        .into_response()
}

fn map_engine_error(e: EngineError) -> Response {
    match e {
        EngineError::QueueFull(q) => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "queue_full",
            format!("server request queue is full (max_queue={q})"),
        ),
        EngineError::BadRequest(m)
        | EngineError::Template(crate::template::TemplateError::Render(m)) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "bad_request",
            m,
        ),
        other => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
            other.to_string(),
        ),
    }
}

async fn bearer_auth_middleware(
    State(state): State<HttpState>,
    headers: HeaderMap,
    req: Request,
    next: Next,
) -> Response {
    if let Some(ref expected) = state.api_key {
        let ok = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .is_some_and(|tok| tok == expected.as_str());
        if !ok {
            return error_response(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid_api_key",
                "Missing or invalid Bearer token".to_string(),
            );
        }
    }
    next.run(req).await
}

async fn handle_health(State(state): State<HttpState>) -> Response {
    Json(state.engine.health()).into_response()
}

async fn handle_models(State(state): State<HttpState>) -> Response {
    let info = state.engine.info();
    Json(ModelListResponse {
        object: "list",
        data: vec![ModelObject {
            id: info.model_id.clone(),
            object: "model",
            created: info.created_unix,
            owned_by: "tinymodel",
            architecture: info.arch.clone(),
            vocab_size: info.vocab_size,
            max_ctx: info.max_ctx,
            vision: info.vision,
        }],
    })
    .into_response()
}

fn parse_logit_bias(raw: Option<HashMap<String, f32>>) -> Vec<(u32, f32)> {
    let mut out = Vec::new();
    if let Some(map) = raw {
        for (k, v) in map {
            if let Ok(id) = k.parse::<u32>()
                && v.is_finite()
            {
                out.push((id, v.clamp(-100.0, 100.0)));
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_gen_params(
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    logit_bias: Option<HashMap<String, f32>>,
    stop: Option<StopParam>,
    default_max: usize,
) -> GenerationParams {
    let mut cfg = SamplerConfig::default();
    if let Some(t) = temperature {
        cfg.temperature = t.max(0.0);
    }
    if let Some(k) = top_k {
        cfg.top_k = k;
    }
    if let Some(p) = top_p {
        cfg.top_p = p.clamp(0.0, 1.0);
    }
    if let Some(m) = min_p {
        cfg.min_p = m.clamp(0.0, 1.0);
    }
    if let Some(rp) = repeat_penalty {
        cfg.repeat_penalty = rp.max(0.1);
    }
    if let Some(fp) = frequency_penalty {
        cfg.frequency_penalty = fp;
    }
    if let Some(pp) = presence_penalty {
        cfg.presence_penalty = pp;
    }
    if let Some(s) = seed {
        cfg.seed = s;
    }
    GenerationParams {
        max_tokens: max_tokens.unwrap_or(default_max),
        sampler: cfg,
        logit_bias: parse_logit_bias(logit_bias),
        stop_strings: stop.map(StopParam::into_vec).unwrap_or_default(),
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn handle_chat_completions(
    State(state): State<HttpState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_messages",
            "messages must not be empty".to_string(),
        );
    }
    if crate::vision::messages_have_images(&req.messages) && !state.engine.info().vision {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "vision_not_enabled",
            "this server was started without --mmproj; pass --mmproj <mmproj.gguf> to enable multimodal image inputs"
                .to_string(),
        );
    }
    let disable_tools = matches!(&req.tool_choice, Some(ToolChoice::Mode(m)) if m == "none");
    let tools = if disable_tools { None } else { req.tools };
    let parse_tools = true;
    let params = build_gen_params(
        req.max_completion_tokens.or(req.max_tokens),
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.repeat_penalty,
        req.frequency_penalty,
        req.presence_penalty,
        req.seed,
        req.logit_bias,
        req.stop,
        512,
    );
    let model_name = if req.model.is_empty() {
        state.engine.info().model_id.clone()
    } else {
        req.model
    };
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);

    let (req_id, mut rx, mut cancel_guard) = match state.engine.submit(
        GenerationInput::Chat {
            messages: req.messages,
            tools,
            enable_thinking: req.enable_thinking,
            parse_tools,
        },
        params,
    ) {
        Ok(v) => v,
        Err(e) => return map_engine_error(e),
    };

    let created = unix_now();
    if req.stream {
        return build_chat_sse_response(
            req_id,
            created,
            model_name,
            include_usage,
            rx,
            cancel_guard,
        );
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ResponseToolCall> = Vec::new();
    let mut finish_reason = "stop";
    let mut usage = Usage {
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        prompt_tokens_details: None,
    };
    let mut timings = LlamaTimings {
        prompt_n: 0,
        prompt_ms: 0.0,
        prompt_per_second: 0.0,
        predicted_n: 0,
        predicted_ms: 0.0,
        predicted_per_second: 0.0,
        cache_n: 0,
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::ReasoningDelta(t) => reasoning.push_str(&t),
            StreamEvent::ContentDelta(t) => content.push_str(&t),
            StreamEvent::ToolCall {
                id,
                name,
                arguments_json,
                ..
            } => {
                tool_calls.push(ResponseToolCall {
                    id,
                    kind: "function",
                    function: ResponseToolCallFunction {
                        name,
                        arguments: arguments_json,
                    },
                });
            }
            StreamEvent::Finished {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                timings: t,
            } => {
                finish_reason = fr.as_openai_str();
                usage = Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                };
                timings = t;
                cancel_guard.mark_completed();
                break;
            }
            StreamEvent::Error(msg) => {
                cancel_guard.mark_completed();
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "generation_error",
                    msg,
                );
            }
        }
    }

    let msg_content = if content.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(content)
    };
    Json(ChatCompletionResponse {
        id: req_id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant",
                content: msg_content,
                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            },
            finish_reason,
        }],
        usage,
        timings,
    })
    .into_response()
}

async fn send_chat_chunk(
    chunk: &ChatCompletionChunk,
    tx: &mpsc::Sender<Result<String, Infallible>>,
) -> bool {
    let payload = serde_json::to_string(chunk).unwrap_or_default();
    tx.send(Ok(format!("data: {payload}\n\n"))).await.is_ok()
}

fn build_chat_sse_response(
    req_id: String,
    created: u64,
    model_name: String,
    include_usage: bool,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
    mut cancel_guard: RequestCancelGuard,
) -> Response {
    let (body_tx, body_rx) = mpsc::channel::<Result<String, Infallible>>(32);
    tokio::spawn(async move {
        let mut sent_role = false;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::ReasoningDelta(t) => {
                    let chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: (!sent_role).then_some("assistant"),
                                reasoning_content: Some(t),
                                ..Default::default()
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        timings: None,
                    };
                    sent_role = true;
                    if !send_chat_chunk(&chunk, &body_tx).await {
                        return; // `cancel_guard` drops -> engine cancels request immediately!
                    }
                }
                StreamEvent::ContentDelta(t) => {
                    let chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: (!sent_role).then_some("assistant"),
                                content: Some(t),
                                ..Default::default()
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        timings: None,
                    };
                    sent_role = true;
                    if !send_chat_chunk(&chunk, &body_tx).await {
                        return;
                    }
                }
                StreamEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments_json,
                } => {
                    let chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: (!sent_role).then_some("assistant"),
                                tool_calls: Some(vec![ToolCallDelta {
                                    index,
                                    id: Some(id),
                                    kind: Some("function"),
                                    function: ToolCallFunctionDelta {
                                        name: Some(name),
                                        arguments: Some(arguments_json),
                                    },
                                }]),
                                ..Default::default()
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        timings: None,
                    };
                    sent_role = true;
                    if !send_chat_chunk(&chunk, &body_tx).await {
                        return;
                    }
                }
                StreamEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    timings,
                } => {
                    let usage = Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                        prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                    };
                    let final_chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta::default(),
                            finish_reason: Some(finish_reason.as_openai_str()),
                        }],
                        usage: include_usage.then_some(usage),
                        timings: Some(timings),
                    };
                    let _ = send_chat_chunk(&final_chunk, &body_tx).await;
                    let _ = body_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                    cancel_guard.mark_completed();
                    return;
                }
                StreamEvent::Error(msg) => {
                    let err_json = serde_json::to_string(&OpenAiErrorEnvelope {
                        error: OpenAiErrorBody {
                            message: msg,
                            err_type: "server_error",
                            code: "generation_error",
                        },
                    })
                    .unwrap_or_default();
                    let _ = body_tx.send(Ok(format!("data: {err_json}\n\n"))).await;
                    let _ = body_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                    cancel_guard.mark_completed();
                    return;
                }
            }
        }
    });

    let stream = ReceiverStream(body_rx);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn handle_completions(
    State(state): State<HttpState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let params = build_gen_params(
        req.max_tokens,
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.repeat_penalty,
        req.frequency_penalty,
        req.presence_penalty,
        req.seed,
        req.logit_bias,
        req.stop,
        256,
    );
    let model_name = if req.model.is_empty() {
        state.engine.info().model_id.clone()
    } else {
        req.model
    };
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);

    let (req_id, mut rx, mut cancel_guard) = match state
        .engine
        .submit(GenerationInput::RawPrompt { prompt: req.prompt }, params)
    {
        Ok(v) => v,
        Err(e) => return map_engine_error(e),
    };
    let created = unix_now();

    if req.stream {
        let (body_tx, body_rx) = mpsc::channel::<Result<String, Infallible>>(32);
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::ContentDelta(text) => {
                        let chunk = CompletionChunk {
                            id: req_id.clone(),
                            object: "text_completion",
                            created,
                            model: model_name.clone(),
                            choices: vec![CompletionChunkChoice {
                                text,
                                index: 0,
                                finish_reason: None,
                            }],
                            usage: None,
                            timings: None,
                        };
                        let payload = serde_json::to_string(&chunk).unwrap_or_default();
                        if body_tx
                            .send(Ok(format!("data: {payload}\n\n")))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    StreamEvent::Finished {
                        finish_reason,
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        timings,
                    } => {
                        let usage = Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                        };
                        let chunk = CompletionChunk {
                            id: req_id.clone(),
                            object: "text_completion",
                            created,
                            model: model_name.clone(),
                            choices: vec![CompletionChunkChoice {
                                text: String::new(),
                                index: 0,
                                finish_reason: Some(finish_reason.as_openai_str()),
                            }],
                            usage: include_usage.then_some(usage),
                            timings: Some(timings),
                        };
                        let payload = serde_json::to_string(&chunk).unwrap_or_default();
                        let _ = body_tx.send(Ok(format!("data: {payload}\n\n"))).await;
                        let _ = body_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        cancel_guard.mark_completed();
                        return;
                    }
                    StreamEvent::Error(msg) => {
                        let _ = body_tx
                            .send(Ok(format!(
                                "data: {{\"error\":{{\"message\":{:?}}}}}\n\n",
                                msg
                            )))
                            .await;
                        let _ = body_tx.send(Ok("data: [DONE]\n\n".to_string())).await;
                        cancel_guard.mark_completed();
                        return;
                    }
                    _ => {}
                }
            }
        });
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from_stream(ReceiverStream(body_rx)))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let mut text = String::new();
    let mut finish_reason = "stop";
    let mut usage = Usage {
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        prompt_tokens_details: None,
    };
    let mut timings = LlamaTimings {
        prompt_n: 0,
        prompt_ms: 0.0,
        prompt_per_second: 0.0,
        predicted_n: 0,
        predicted_ms: 0.0,
        predicted_per_second: 0.0,
        cache_n: 0,
    };
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::ContentDelta(t) => text.push_str(&t),
            StreamEvent::Finished {
                finish_reason: fr,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                timings: t,
            } => {
                finish_reason = fr.as_openai_str();
                usage = Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                };
                timings = t;
                cancel_guard.mark_completed();
                break;
            }
            StreamEvent::Error(msg) => {
                cancel_guard.mark_completed();
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "generation_error",
                    msg,
                );
            }
            _ => {}
        }
    }

    Json(CompletionResponse {
        id: req_id,
        object: "text_completion",
        created,
        model: model_name,
        choices: vec![CompletionChoice {
            text,
            index: 0,
            finish_reason,
        }],
        usage,
        timings,
    })
    .into_response()
}

/// Minimal `futures_core::Stream` adapter over `tokio::sync::mpsc::Receiver` (avoids pulling `tokio-stream`).
struct ReceiverStream(mpsc::Receiver<Result<String, Infallible>>);

impl futures_core::Stream for ReceiverStream {
    type Item = Result<String, Infallible>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}
