//! L5 Chat Template Golden Parity Tests (`TESTING.md` L5 & `04-strata-lessons.md` §4.4/§5):
//! Verifies character-for-character equality between `tm-server::ChatTemplateEngine` (`minijinja`)
//! and HuggingFace Python `jinja2` outputs across `SmolLM2`, `Llama-3.2`, `Qwen2.5`, `Qwen3`,
//! and `Qwen3.5` (including CRLF normalization, OpenAI stringified tool arguments, and out-of-order
//! `role: "tool"` result normalization).

use serde::Deserialize;
use tm_server::{
    AssistantToolCall, ChatMessage, ChatTemplateEngine, MessageContent, ToolCallFunction,
    ToolDefinition, prompt_opens_think,
};

#[derive(Debug, Deserialize)]
struct TemplateGoldenCase {
    name: String,
    arch: String,
    template: String,
    bos_token: String,
    eos_token: String,
    #[serde(default)]
    date_string: Option<String>,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<ToolDefinition>>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    expected: String,
}

#[test]
fn l5_chat_template_matches_hf_jinja2_golden_exact() {
    let raw = include_str!("data/chat_template_golden.json");
    let cases: Vec<TemplateGoldenCase> =
        serde_json::from_str(raw).expect("parse chat_template_golden.json");
    assert!(cases.len() >= 9);

    for case in &cases {
        let mut engine = ChatTemplateEngine::new(
            case.template.clone(),
            case.bos_token.clone(),
            case.eos_token.clone(),
            &case.arch,
        )
        .unwrap_or_else(|e| panic!("compile failed for '{}': {e}", case.name));
        if let Some(ref ds) = case.date_string {
            engine = engine.with_date_string(ds.clone());
        }

        // 1. Direct golden comparison
        let rendered = engine
            .render(
                &case.messages,
                case.tools.as_deref(),
                case.add_generation_prompt,
                case.enable_thinking,
            )
            .unwrap_or_else(|e| panic!("render failed for '{}': {e}", case.name));
        assert_eq!(
            rendered, case.expected,
            "HF Jinja2 golden mismatch for '{}'",
            case.name
        );

        // 2. Also verify OpenAI wire-format stringified `tool_calls[].function.arguments`
        //    produces the EXACT same rendered prompt as structured object arguments!
        let mut stringified_msgs = case.messages.clone();
        let mut had_tcs = false;
        for m in &mut stringified_msgs {
            if let Some(ref mut tcs) = m.tool_calls {
                had_tcs = true;
                for tc in tcs {
                    if !tc.function.arguments.is_string() {
                        tc.function.arguments = serde_json::Value::String(
                            serde_json::to_string(&tc.function.arguments).unwrap(),
                        );
                    }
                }
            }
        }
        if had_tcs {
            let rendered_str_args = engine
                .render(
                    &stringified_msgs,
                    case.tools.as_deref(),
                    case.add_generation_prompt,
                    case.enable_thinking,
                )
                .unwrap();
            assert_eq!(
                rendered_str_args, case.expected,
                "stringified OpenAI arguments mismatch for '{}'",
                case.name
            );
        }

        if case.name == "qwen35_tools_think_on" {
            assert!(prompt_opens_think(&rendered));
        } else if case.name == "qwen35_tools_xml_multiturn" {
            assert!(!prompt_opens_think(&rendered));
        }
    }
}

#[test]
fn l5_out_of_order_tool_results_normalized_to_assistant_call_order() {
    let tmpl = "{%- for m in messages %}[{{ m.role }}:{{ m.tool_call_id | default('') }}={{ m.content }}]{%- endfor %}";
    let engine = ChatTemplateEngine::new(tmpl, "", "", "qwen3").unwrap();
    let messages = vec![
        ChatMessage {
            role: "assistant".into(),
            content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![
                AssistantToolCall {
                    id: "call_first".into(),
                    kind: "function".into(),
                    function: ToolCallFunction {
                        name: "f1".into(),
                        arguments: serde_json::json!({}),
                    },
                },
                AssistantToolCall {
                    id: "call_second".into(),
                    kind: "function".into(),
                    function: ToolCallFunction {
                        name: "f2".into(),
                        arguments: serde_json::json!({}),
                    },
                },
            ]),
            reasoning_content: None,
        },
        // Intentionally reversed tool_result order (`04-strata-lessons.md` §5)
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("res2".into())),
            name: None,
            tool_call_id: Some("call_second".into()),
            tool_calls: None,
            reasoning_content: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("res1".into())),
            name: None,
            tool_call_id: Some("call_first".into()),
            tool_calls: None,
            reasoning_content: None,
        },
    ];
    let rendered = engine.render(&messages, None, false, None).unwrap();
    assert_eq!(
        rendered,
        "[assistant:=][tool:call_first=res1][tool:call_second=res2]"
    );
}
