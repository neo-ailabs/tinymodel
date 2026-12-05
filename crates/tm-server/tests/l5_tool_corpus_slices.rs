//! L5 Acceptance Gate (`ROADMAP.md` M5 & `TESTING.md` L5 & `04-strata-lessons.md` §4.4):
//!
//! Feeds every case in `tests/data/tool_corpus_golden.json` through [`StreamingToolParser`] under:
//! 1. Whole-buffer feed
//! 2. 1-byte-at-a-time feed
//! 3. 3-byte chunk feed
//! 4. 7-byte chunk feed
//! 5. Split into two halves at EVERY byte offset `0..=raw.len()`
//!
//! Asserts 100% identical canonical event sequences across ALL slicing modes AND zero broken
//! UTF-8 replacement chars (`\u{FFFD}`) on valid UTF-8 inputs.

use serde::Deserialize;
use tm_server::{
    CanonicalEvent, ParseEvent, StreamingToolParser, ToolFormat, ToolParamSchemas, coalesce_events,
};

#[derive(Debug, Deserialize)]
struct CorpusCase {
    name: String,
    format: ToolFormat,
    initial_in_think: bool,
    schemas: ToolParamSchemas,
    raw: String,
    expected: Vec<CanonicalEvent>,
}

fn run_chunked(case: &CorpusCase, chunks: &[&[u8]], forbid_fffd: bool) -> Vec<CanonicalEvent> {
    let mut parser =
        StreamingToolParser::new(case.format, case.initial_in_think, case.schemas.clone());
    let mut events = Vec::new();
    for ch in chunks {
        let evs = parser.feed_bytes(ch);
        if forbid_fffd {
            for ev in &evs {
                match ev {
                    ParseEvent::ContentDelta { text } | ParseEvent::ReasoningDelta { text } => {
                        assert!(
                            !text.contains('\u{FFFD}'),
                            "case '{}' emitted broken UTF-8 replacement char: {:?}",
                            case.name,
                            text
                        );
                    }
                    _ => {}
                }
            }
        }
        events.extend(evs);
    }
    events.extend(parser.finish());
    coalesce_events(&events)
}

#[test]
fn l5_tool_calling_corpus_all_slicing_modes_identical() {
    let raw_json = include_str!("data/tool_corpus_golden.json");
    let cases: Vec<CorpusCase> =
        serde_json::from_str(raw_json).expect("parse tool_corpus_golden.json");
    assert!(
        cases.len() >= 25,
        "expected >= 25 golden tool-calling corpus cases, got {}",
        cases.len()
    );

    let mut total_slice_runs = 0usize;
    for case in &cases {
        let bytes = case.raw.as_bytes();

        // 1. Whole buffer
        let whole = run_chunked(case, &[bytes], true);
        assert_eq!(
            whole, case.expected,
            "case '{}' WHOLE feed mismatch",
            case.name
        );
        total_slice_runs += 1;

        // 2. Byte-by-byte (1-byte chunks)
        let chunks_1: Vec<&[u8]> = bytes.chunks(1).collect();
        let by1 = run_chunked(case, &chunks_1, true);
        assert_eq!(
            by1, case.expected,
            "case '{}' 1-byte chunk feed mismatch",
            case.name
        );
        total_slice_runs += 1;

        // 3. 3-byte chunks
        let chunks_3: Vec<&[u8]> = bytes.chunks(3).collect();
        let by3 = run_chunked(case, &chunks_3, true);
        assert_eq!(
            by3, case.expected,
            "case '{}' 3-byte chunk feed mismatch",
            case.name
        );
        total_slice_runs += 1;

        // 4. 7-byte chunks
        let chunks_7: Vec<&[u8]> = bytes.chunks(7).collect();
        let by7 = run_chunked(case, &chunks_7, true);
        assert_eq!(
            by7, case.expected,
            "case '{}' 7-byte chunk feed mismatch",
            case.name
        );
        total_slice_runs += 1;

        // 5. Split into 2 halves at EVERY single byte boundary `0..=bytes.len()`
        for split in 0..=bytes.len() {
            let halves = [&bytes[..split], &bytes[split..]];
            let got = run_chunked(case, &halves, true);
            assert_eq!(
                got,
                case.expected,
                "case '{}' 2-half split at byte {split}/{} mismatch",
                case.name,
                bytes.len()
            );
            total_slice_runs += 1;
        }
    }

    assert!(total_slice_runs > 2000);
}

#[test]
fn l5_invalid_utf8_bytes_do_not_panic_or_stall() {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"Hello ");
    raw.push(0xFF);
    raw.push(0xFE);
    raw.extend_from_slice(b" <tool_call>{\"name\":\"ok\",\"arguments\":{\"a\":True}}</tool_call>");

    for chunk_sz in [1usize, 3, 7, raw.len()] {
        let mut p = StreamingToolParser::new(ToolFormat::XmlJson, false, ToolParamSchemas::new());
        let mut evs = Vec::new();
        for ch in raw.chunks(chunk_sz) {
            evs.extend(p.feed_bytes(ch));
        }
        evs.extend(p.finish());
        let canon = coalesce_events(&evs);
        assert_eq!(canon.len(), 2);
        assert!(
            matches!(&canon[0], CanonicalEvent::Content { text } if text.starts_with("Hello ") && text.contains('\u{FFFD}'))
        );
        assert_eq!(
            canon[1],
            CanonicalEvent::ToolCall {
                index: 0,
                name: "ok".to_string(),
                arguments: serde_json::json!({"a": true}),
            }
        );
    }
}

#[test]
fn l5_tool_format_auto_detection_from_real_templates() {
    let raw_tmpls = include_str!("data/chat_template_golden.json");
    let cases: Vec<serde_json::Value> = serde_json::from_str(raw_tmpls).unwrap();
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let arch = c["arch"].as_str().unwrap();
        let tmpl = c["template"].as_str().unwrap();
        let detected = ToolFormat::detect_from_template(Some(tmpl), arch);
        if name.starts_with("qwen35") {
            assert_eq!(detected, ToolFormat::XmlFunction, "{name}");
        } else if name.starts_with("qwen25") || name.starts_with("qwen3_") {
            assert_eq!(detected, ToolFormat::XmlJson, "{name}");
        } else if name.starts_with("llama32") {
            assert_eq!(detected, ToolFormat::LlamaJson, "{name}");
        }
    }
}
