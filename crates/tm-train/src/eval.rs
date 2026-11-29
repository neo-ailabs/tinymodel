//! Perplexity (`--ppl`) & closed-book QA (`--qa`) evaluation suite (`ADR-029` `D1`: `tinymodel eval`).
//!
//! Measures both **domain knowledge absorption** (domain validation PPL + closed-book QA containment
//! accuracy) and **catastrophic forgetting** (general-corpus validation PPL).

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::TrainError;

#[derive(Debug, Clone)]
pub struct PplEvalReport {
    pub label: String,
    pub nll: f64,
    pub perplexity: f64,
    pub supervised_tokens: usize,
    pub total_samples: usize,
    pub elapsed_sec: f64,
}

#[derive(Debug, Clone)]
pub struct QaSample {
    pub question: String,
    pub answers: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct QaItemResult {
    pub index: usize,
    pub question: String,
    pub gold_answers: Vec<String>,
    pub prediction: String,
    pub contain_match: bool,
    pub exact_match: bool,
}

#[derive(Debug, Clone)]
pub struct QaEvalReport {
    pub label: String,
    pub total: usize,
    pub contain_correct: usize,
    pub contain_acc: f64,
    pub exact_correct: usize,
    pub exact_acc: f64,
    pub elapsed_sec: f64,
    pub items: Vec<QaItemResult>,
}

/// Normalizes text for closed-book QA matching: lowercases ASCII/Unicode, replaces non-alphanumeric
/// punctuation (while keeping CJK & letters/digits/underscore/hyphen-free words) with spaces, and
/// collapses whitespace so both English and Chinese domain answers match reliably.
pub fn normalize_qa_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        for lc in ch.to_lowercase() {
            if lc.is_alphanumeric() {
                out.push(lc);
                prev_space = false;
            } else if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn parse_qa_json_string(s: &str, i: &mut usize) -> Result<String, String> {
    let b = s.as_bytes();
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
    if *i >= b.len() || b[*i] != b'"' {
        return Err("expected '\"'".to_string());
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let ch = s[*i..].chars().next().ok_or("invalid UTF-8")?;
        *i += ch.len_utf8();
        if ch == '"' {
            return Ok(out);
        }
        if ch == '\\' {
            if *i >= b.len() {
                return Err("unterminated escape".to_string());
            }
            let esc = b[*i];
            *i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if *i + 4 > b.len() {
                        return Err("truncated \\uXXXX".to_string());
                    }
                    let hex = &s[*i..*i + 4];
                    *i += 4;
                    let code =
                        u32::from_str_radix(hex, 16).map_err(|_| format!("invalid \\u{hex}"))?;
                    if let Some(c) = char::from_u32(code) {
                        out.push(c);
                    }
                }
                _ => {}
            }
        } else {
            out.push(ch);
        }
    }
    Err("unterminated string".to_string())
}

fn skip_qa_json_value(s: &str, i: &mut usize) -> Result<(), String> {
    let b = s.as_bytes();
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
    if *i >= b.len() {
        return Err("unexpected EOF".to_string());
    }
    match b[*i] {
        b'"' => {
            let _ = parse_qa_json_string(s, i)?;
            Ok(())
        }
        b'{' | b'[' => {
            let open = b[*i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 0usize;
            while *i < b.len() {
                if b[*i] == b'"' {
                    let _ = parse_qa_json_string(s, i)?;
                    continue;
                }
                if b[*i] == open {
                    depth += 1;
                } else if b[*i] == close {
                    depth -= 1;
                    if depth == 0 {
                        *i += 1;
                        return Ok(());
                    }
                }
                *i += 1;
            }
            Err("unterminated container".to_string())
        }
        _ => {
            while *i < b.len()
                && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                *i += 1;
            }
            Ok(())
        }
    }
}

fn parse_qa_json_str_array(s: &str, i: &mut usize) -> Result<Vec<String>, String> {
    let b = s.as_bytes();
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
    if *i >= b.len() || b[*i] != b'[' {
        return Err("expected '['".to_string());
    }
    *i += 1;
    let mut vals = Vec::new();
    loop {
        while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
        if *i >= b.len() {
            return Err("unterminated '['".to_string());
        }
        if b[*i] == b']' {
            *i += 1;
            return Ok(vals);
        }
        vals.push(parse_qa_json_string(s, i)?);
        while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
        if *i < b.len() && b[*i] == b',' {
            *i += 1;
        }
    }
}

/// Loads closed-book QA items from `.jsonl` (`{"question": "...", "answer": "..."}`,
/// `{"question": "...", "answers": ["...", "..."]}`, or `{"prompt": "...", "completion": "..."}`).
pub fn load_qa_jsonl<P: AsRef<Path>>(path: P) -> Result<Vec<QaSample>, TrainError> {
    let p = path.as_ref();
    let path_str = p.display().to_string();
    let text = fs::read_to_string(p).map_err(|e| TrainError::Io {
        path: path_str.clone(),
        message: e.to_string(),
    })?;

    let mut out = Vec::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let b = line.as_bytes();
        let mut i = 0usize;
        while i < b.len() && matches!(b[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= b.len() || b[i] != b'{' {
            return Err(TrainError::Dataset {
                path: path_str,
                detail: format!("line {}: expected '{{'", line_no + 1),
            });
        }
        i += 1;

        let mut question: Option<String> = None;
        let mut answers: Vec<String> = Vec::new();

        loop {
            while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            if i >= b.len() {
                return Err(TrainError::Dataset {
                    path: path_str,
                    detail: format!("line {}: unterminated JSON object", line_no + 1),
                });
            }
            if b[i] == b'}' {
                break;
            }
            let key = parse_qa_json_string(line, &mut i).map_err(|d| TrainError::Dataset {
                path: path_str.clone(),
                detail: format!("line {}: {d}", line_no + 1),
            })?;
            while i < b.len() && matches!(b[i], b' ' | b'\t') {
                i += 1;
            }
            if i >= b.len() || b[i] != b':' {
                return Err(TrainError::Dataset {
                    path: path_str,
                    detail: format!("line {}: expected ':'", line_no + 1),
                });
            }
            i += 1;
            while i < b.len() && matches!(b[i], b' ' | b'\t') {
                i += 1;
            }
            if i >= b.len() {
                return Err(TrainError::Dataset {
                    path: path_str,
                    detail: format!("line {}: unexpected EOF", line_no + 1),
                });
            }
            match (key.as_str(), b[i]) {
                ("question" | "prompt", b'"') => {
                    question = Some(parse_qa_json_string(line, &mut i).map_err(|d| {
                        TrainError::Dataset {
                            path: path_str.clone(),
                            detail: format!("line {}: {d}", line_no + 1),
                        }
                    })?);
                }
                ("answer" | "completion", b'"') => {
                    let ans =
                        parse_qa_json_string(line, &mut i).map_err(|d| TrainError::Dataset {
                            path: path_str.clone(),
                            detail: format!("line {}: {d}", line_no + 1),
                        })?;
                    for part in ans.split('|') {
                        let tr = part.trim();
                        if !tr.is_empty() {
                            answers.push(tr.to_string());
                        }
                    }
                }
                ("answers", b'[') => {
                    let arr =
                        parse_qa_json_str_array(line, &mut i).map_err(|d| TrainError::Dataset {
                            path: path_str.clone(),
                            detail: format!("line {}: {d}", line_no + 1),
                        })?;
                    for a in arr {
                        let tr = a.trim();
                        if !tr.is_empty() {
                            answers.push(tr.to_string());
                        }
                    }
                }
                _ => {
                    skip_qa_json_value(line, &mut i).map_err(|d| TrainError::Dataset {
                        path: path_str.clone(),
                        detail: format!("line {}: {d}", line_no + 1),
                    })?;
                }
            }
            while i < b.len() && matches!(b[i], b' ' | b'\t') {
                i += 1;
            }
            if i < b.len() && b[i] == b',' {
                i += 1;
            }
        }

        let Some(q) = question.filter(|s| !s.trim().is_empty()) else {
            return Err(TrainError::Dataset {
                path: path_str,
                detail: format!("line {}: missing 'question' or 'prompt'", line_no + 1),
            });
        };
        if answers.is_empty() {
            return Err(TrainError::Dataset {
                path: path_str,
                detail: format!("line {}: missing 'answer' or 'completion'", line_no + 1),
            });
        }
        out.push(QaSample {
            question: q,
            answers,
        });
    }

    if out.is_empty() {
        return Err(TrainError::Dataset {
            path: path_str,
            detail: "QA JSONL contains 0 valid items".to_string(),
        });
    }
    Ok(out)
}

/// Evaluates closed-book QA accuracy (both containment match and exact match) using `generate_fn`.
pub fn evaluate_closed_book_qa<F>(
    label: &str,
    items: &[QaSample],
    mut generate_fn: F,
) -> Result<QaEvalReport, TrainError>
where
    F: FnMut(&str) -> Result<String, TrainError>,
{
    let t0 = Instant::now();
    let mut contain_correct = 0usize;
    let mut exact_correct = 0usize;
    let mut results = Vec::with_capacity(items.len());

    for (idx, item) in items.iter().enumerate() {
        let pred = generate_fn(&item.question)?;
        let norm_pred = normalize_qa_text(&pred);
        let mut c_ok = false;
        let mut e_ok = false;
        for gold in &item.answers {
            let norm_gold = normalize_qa_text(gold);
            if norm_gold.is_empty() {
                continue;
            }
            if norm_pred == norm_gold {
                e_ok = true;
                c_ok = true;
            } else if norm_pred.contains(&norm_gold) {
                c_ok = true;
            }
        }
        if c_ok {
            contain_correct += 1;
        }
        if e_ok {
            exact_correct += 1;
        }
        results.push(QaItemResult {
            index: idx,
            question: item.question.clone(),
            gold_answers: item.answers.clone(),
            prediction: pred,
            contain_match: c_ok,
            exact_match: e_ok,
        });
    }

    let n = items.len().max(1) as f64;
    Ok(QaEvalReport {
        label: label.to_string(),
        total: items.len(),
        contain_correct,
        contain_acc: (contain_correct as f64) / n,
        exact_correct,
        exact_acc: (exact_correct as f64) / n,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        items: results,
    })
}
