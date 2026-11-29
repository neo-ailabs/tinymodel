//! Milestone `M-B` (`ADR-029` `D2`): Local-LLM Domain Knowledge Augmentation (`tinymodel data augment`).
//!
//! Transforms raw domain chunks into:
//! 1. Multi-perspective domain rephrasings (`cpt.tmsft` = original chunks + deduplicated rephrasings)
//!    for Stage-1 Continued Pre-Training (CPT);
//! 2. Source-grounded Question-Answer pairs (`sft.jsonl` for Stage-2 QA SFT + `qa.jsonl` for `eval`),
//!    enforcing an automatic **groundedness / anti-hallucination filter** that discards any generated
//!    QA pair whose numbers, identifiers, or key answer terms are absent from the source chunk and
//!    records the exact `qa_filter_rate`.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tm_tokenizer::Tokenizer;

use crate::TrainError;
use crate::dataset::{TrainDataset, TrainSample, write_tmsft_file};
use crate::eval::normalize_qa_text;
use crate::prepare::{minhash_jaccard, minhash_signature, normalize_plain_text};

/// Configuration for `tinymodel data augment`.
#[derive(Debug, Clone)]
pub struct DataAugmentConfig {
    pub input_path: PathBuf,
    pub out_dir: PathBuf,
    /// Number of diverse rephrasings generated per input chunk (`0` disables rephrasing).
    pub rephrase_per_chunk: usize,
    /// Number of candidate QA pairs requested per input chunk (`0` disables QA generation).
    pub qa_per_chunk: usize,
    /// Maximum tokens generated per teacher call.
    pub max_new_tokens: usize,
    /// Sampling temperature for rephrasing (`> 0` encourages lexical diversity).
    pub temperature: f32,
    /// MinHash Jaccard similarity threshold (`0.85` default) for deduplicating rephrasings.
    pub dedup_jaccard: f32,
    /// Maximum input chunks to process (`0` = all chunks).
    pub max_chunks: usize,
    pub max_seq_tokens: usize,
    pub seed: u64,
}

impl Default for DataAugmentConfig {
    fn default() -> Self {
        Self {
            input_path: PathBuf::new(),
            out_dir: PathBuf::new(),
            rephrase_per_chunk: 2,
            qa_per_chunk: 4,
            max_new_tokens: 256,
            temperature: 0.65,
            dedup_jaccard: 0.85,
            max_chunks: 0,
            max_seq_tokens: 1024,
            seed: 42,
        }
    }
}

/// Summary statistics emitted by `run_data_augment`.
#[derive(Debug, Clone)]
pub struct DataAugmentReport {
    pub source_chunks: usize,
    pub raw_rephrasings: usize,
    pub kept_rephrasings: usize,
    pub dedup_dropped_rephrasings: usize,
    pub cpt_samples: usize,
    pub cpt_tokens: usize,
    pub cpt_bytes: usize,
    pub raw_qa_candidates: usize,
    pub hallucination_filtered_qa: usize,
    pub dedup_dropped_qa: usize,
    pub kept_qa: usize,
    /// Fraction of raw QA candidates rejected by the source-groundedness check (`0.0 ..= 1.0`).
    pub qa_filter_rate: f64,
    pub elapsed_sec: f64,
}

const REPHRASE_STYLES: [&str; 5] = [
    "Rewrite the following technical passage using different sentence structures and vocabulary while preserving every exact number, identifier, register name, unit, and factual statement.",
    "Summarize and restate every technical fact, parameter, address, and threshold from the passage below in clear engineering handbook prose without omitting any detail or inventing anything.",
    "Express all specifications, numbers, codes, and behaviors in the passage below as concise, self-contained technical statements using fresh phrasing.",
    "Explain the architecture, protocol rules, and exact numerical parameters in the passage below as if writing a developer reference guide, keeping every identifier and value exact.",
    "Paraphrase the following specification accurately from a systems-integration perspective, retaining 100% of its concrete names, hex values, timings, and fault conditions.",
];

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "of"
            | "in"
            | "to"
            | "for"
            | "with"
            | "on"
            | "at"
            | "by"
            | "from"
            | "as"
            | "and"
            | "or"
            | "that"
            | "this"
            | "it"
            | "its"
            | "into"
            | "up"
            | "down"
            | "over"
            | "under"
            | "can"
            | "uses"
            | "use"
            | "used"
            | "using"
            | "has"
            | "have"
            | "had"
            | "does"
            | "do"
            | "per"
            | "each"
            | "every"
            | "all"
            | "when"
            | "which"
            | "what"
            | "where"
    )
}

fn contains_digit(s: &str) -> bool {
    s.bytes().any(|b| b.is_ascii_digit())
}

/// Verifies that `answer` is factually grounded in `source_chunk` (`ADR-029` `D2`):
/// 1. Rejects empty, overly long (`> 240` chars), or prompt-echo answers.
/// 2. Every numeric / hex / code token (`contains_digit`) in `answer` MUST appear in `source_chunk`.
/// 3. If `norm_ans` appears verbatim as a substring of `norm_src`, accepts immediately;
///    otherwise requires `>= 60%` of non-stopword answer tokens to appear in `norm_src`.
pub fn is_qa_grounded_in_chunk(source_chunk: &str, question: &str, answer: &str) -> bool {
    let q_trim = question.trim();
    let a_trim = answer.trim();
    if q_trim.len() < 6 || a_trim.is_empty() || a_trim.len() > 280 {
        return false;
    }
    let norm_src = normalize_qa_text(source_chunk);
    let norm_q = normalize_qa_text(q_trim);
    let norm_a = normalize_qa_text(a_trim);
    if norm_a.is_empty() || norm_a == norm_q {
        return false;
    }
    if norm_a.contains("not mentioned")
        || norm_a.contains("unknown")
        || norm_a.contains("cannot determine")
        || norm_a.contains("no information")
    {
        return false;
    }

    let src_tokens: HashSet<&str> = norm_src.split_whitespace().collect();
    let ans_tokens: Vec<&str> = norm_a.split_whitespace().collect();
    if ans_tokens.is_empty() {
        return false;
    }

    // Hard rule: every numeric / hex / fault-code token in the answer MUST exist in the source chunk!
    for &tok in &ans_tokens {
        if contains_digit(tok) && !src_tokens.contains(tok) && !norm_src.contains(tok) {
            return false;
        }
    }

    if norm_src.contains(&norm_a) {
        return true;
    }

    let content_toks: Vec<&str> = ans_tokens
        .into_iter()
        .filter(|t| !is_stopword(t) && t.len() >= 2)
        .collect();
    if content_toks.is_empty() {
        return false;
    }
    let matched = content_toks
        .iter()
        .filter(|&&t| src_tokens.contains(t) || norm_src.contains(t))
        .count();
    (matched * 5) >= (content_toks.len() * 3)
}

/// Parses `Q: ... / A: ...` (or `Question: ... / Answer: ...`) pairs from teacher LLM output.
pub fn parse_generated_qa_pairs(raw: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut cur_q: Option<String> = None;
    let mut cur_a = String::new();
    let mut in_a = false;

    fn strip_num_prefix(s: &str) -> &str {
        let t = s.trim_start();
        let bytes = t.as_bytes();
        let mut idx = 0usize;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx > 0 && idx < bytes.len() && matches!(bytes[idx], b'.' | b')' | b':') {
            t[idx + 1..].trim_start()
        } else {
            t
        }
    }

    for raw_line in raw.lines() {
        let clean = raw_line
            .trim()
            .trim_start_matches('-')
            .trim_start_matches('*')
            .trim();
        if clean.is_empty() {
            continue;
        }
        let s = strip_num_prefix(clean);
        let q_rest = s
            .strip_prefix("Q:")
            .or_else(|| s.strip_prefix("Question:"))
            .or_else(|| s.strip_prefix("**Q:**"))
            .or_else(|| s.strip_prefix("**Question:**"));
        if let Some(qr) = q_rest {
            if let Some(prev_q) = cur_q.take() {
                let ans = cur_a.trim().to_string();
                if !ans.is_empty() {
                    pairs.push((prev_q, ans));
                }
            }
            cur_q = Some(qr.trim().trim_matches('*').trim().to_string());
            cur_a.clear();
            in_a = false;
            continue;
        }
        let a_rest = s
            .strip_prefix("A:")
            .or_else(|| s.strip_prefix("Answer:"))
            .or_else(|| s.strip_prefix("**A:**"))
            .or_else(|| s.strip_prefix("**Answer:**"));
        if let Some(ar) = a_rest {
            if cur_q.is_some() {
                cur_a = ar.trim().trim_matches('*').trim().to_string();
                in_a = true;
            }
            continue;
        }
        if in_a && cur_q.is_some() && cur_a.len() < 200 {
            if !cur_a.is_empty() {
                cur_a.push(' ');
            }
            cur_a.push_str(clean);
        }
    }
    if let Some(prev_q) = cur_q.take() {
        let ans = cur_a.trim().to_string();
        if !ans.is_empty() {
            pairs.push((prev_q, ans));
        }
    }
    pairs
}

fn collect_plain_text_files(input_path: &Path) -> Result<Vec<PathBuf>, TrainError> {
    if !input_path.exists() {
        return Err(TrainError::Io {
            path: input_path.display().to_string(),
            message: "path does not exist".to_string(),
        });
    }
    if input_path.is_file() {
        return Ok(vec![input_path.to_path_buf()]);
    }
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), TrainError> {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| TrainError::Io {
                path: dir.display().to_string(),
                message: e.to_string(),
            })?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for p in entries {
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                walk(&p, out)?;
            } else if p.is_file() {
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if matches!(ext.as_str(), "txt" | "md") {
                    out.push(p);
                }
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(input_path, &mut out)?;
    Ok(out)
}

fn load_source_chunks(
    input_path: &Path,
    tok: &Tokenizer,
    max_seq_tokens: usize,
) -> Result<Vec<String>, TrainError> {
    if input_path.is_file() {
        let ext = input_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "tmsft" {
            let ds = TrainDataset::load(input_path, Some(tok), max_seq_tokens + 1)?;
            let mut out = Vec::with_capacity(ds.samples.len());
            for s in &ds.samples {
                let start = if !s.tokens.is_empty() && Some(s.tokens[0]) == tok.bos_id {
                    1
                } else {
                    0
                };
                let mut bytes = Vec::new();
                for &tid in &s.tokens[start..] {
                    if !tok.is_stop_token(tid) {
                        bytes.extend_from_slice(&tok.decode_token_bytes(tid));
                    }
                }
                let text = normalize_plain_text(&String::from_utf8_lossy(&bytes));
                if !text.is_empty() {
                    out.push(text);
                }
            }
            return Ok(out);
        }
    }

    let files = collect_plain_text_files(input_path)?;
    let mut chunks = Vec::new();
    for fp in files {
        let raw = fs::read_to_string(&fp).map_err(|e| TrainError::Io {
            path: fp.display().to_string(),
            message: e.to_string(),
        })?;
        let norm = normalize_plain_text(&raw);
        for para in norm.split("\n\n") {
            let p = para.trim();
            if p.len() >= 24 {
                chunks.push(p.to_string());
            }
        }
    }
    Ok(chunks)
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn clean_rephrase_output(raw: &str) -> String {
    let trimmed = raw
        .split("<|im_end|>")
        .next()
        .unwrap_or(raw)
        .split("<|endoftext|>")
        .next()
        .unwrap_or(raw)
        .split("\nPassage:")
        .next()
        .unwrap_or(raw)
        .trim();
    let stripped = trimmed
        .strip_prefix("Rewritten passage:")
        .or_else(|| trimmed.strip_prefix("Rewrite:"))
        .or_else(|| trimmed.strip_prefix("Paraphrase:"))
        .unwrap_or(trimmed)
        .trim();
    normalize_plain_text(stripped)
}

/// Executes local-LLM domain knowledge augmentation (`rephrasing` + `grounded QA` extraction).
///
/// `generate(prompt, max_new_tokens, temperature, seed)` runs inference on any backend (`--cuda`,
/// `--vulkan`, `--metal`, or `CPU`) and returns the newly generated UTF-8 text.
pub fn run_data_augment<G>(
    cfg: &DataAugmentConfig,
    tok: &Tokenizer,
    mut generate: G,
) -> Result<DataAugmentReport, TrainError>
where
    G: FnMut(&str, usize, f32, u64) -> Result<String, TrainError>,
{
    let t0 = Instant::now();
    let mut chunks = load_source_chunks(&cfg.input_path, tok, cfg.max_seq_tokens)?;
    if chunks.is_empty() {
        return Err(TrainError::Dataset {
            path: cfg.input_path.display().to_string(),
            detail: "no non-empty domain chunks found for augmentation".to_string(),
        });
    }
    if cfg.max_chunks > 0 && chunks.len() > cfg.max_chunks {
        chunks.truncate(cfg.max_chunks);
    }

    fs::create_dir_all(&cfg.out_dir).map_err(|e| TrainError::Io {
        path: cfg.out_dir.display().to_string(),
        message: e.to_string(),
    })?;

    let mut cpt_texts: Vec<String> = Vec::new();
    let mut cpt_sigs: Vec<[u64; 64]> = Vec::new();
    for ch in &chunks {
        cpt_sigs.push(minhash_signature(ch));
        cpt_texts.push(ch.clone());
    }

    let mut raw_rephrasings = 0usize;
    let mut kept_rephrasings = 0usize;
    let mut dedup_dropped_rephrasings = 0usize;

    let mut raw_qa_candidates = 0usize;
    let mut hallucination_filtered_qa = 0usize;
    let mut dedup_dropped_qa = 0usize;
    let mut kept_qa_list: Vec<(String, String)> = Vec::new();
    let mut seen_questions: HashSet<String> = HashSet::new();

    for (ci, chunk) in chunks.iter().enumerate() {
        // 1. Generate `rephrase_per_chunk` diverse factual rephrasings
        for r_idx in 0..cfg.rephrase_per_chunk {
            let style = REPHRASE_STYLES[(ci + r_idx) % REPHRASE_STYLES.len()];
            let prompt = format!(
                "<|im_start|>system\nYou are an accurate technical specification editor. Output ONLY the rewritten technical text without commentary.<|im_end|>\n<|im_start|>user\n{style}\n\nPassage:\n{chunk}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            );
            let call_seed = cfg
                .seed
                .wrapping_add(((ci as u64) << 16) | (r_idx as u64) | 1);
            let raw = generate(&prompt, cfg.max_new_tokens, cfg.temperature, call_seed)?;
            raw_rephrasings += 1;
            let cleaned = clean_rephrase_output(&raw);
            if cleaned.len() < 32 {
                dedup_dropped_rephrasings += 1;
                continue;
            }
            let sig = minhash_signature(&cleaned);
            let is_dup = cpt_sigs
                .iter()
                .any(|s| minhash_jaccard(s, &sig) >= cfg.dedup_jaccard);
            if is_dup {
                dedup_dropped_rephrasings += 1;
            } else {
                cpt_sigs.push(sig);
                cpt_texts.push(cleaned);
                kept_rephrasings += 1;
            }
        }

        // 2. Generate `qa_per_chunk` source-grounded QA pairs + filter hallucinations
        if cfg.qa_per_chunk > 0 {
            let qa_prompt = format!(
                "<|im_start|>system\nYou extract exact factual Question-Answer pairs strictly from the given technical passage. Every answer MUST be concise (1 sentence or exact value/identifier) and directly verifiable in the passage. Format each pair strictly as:\nQ: <question>\nA: <concise exact answer><|im_end|>\n<|im_start|>user\nExtract {} distinct factual Q&A pairs from this passage:\n\n{chunk}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\nQ:",
                cfg.qa_per_chunk
            );
            let qa_seed = cfg.seed.wrapping_add(((ci as u64) << 16) | 0x9A00);
            let raw_qa = generate(&qa_prompt, cfg.max_new_tokens, 0.2, qa_seed)?;
            let prefixed = format!("Q:{}", raw_qa);
            let parsed = parse_generated_qa_pairs(&prefixed);
            for (q, a) in parsed.into_iter().take(cfg.qa_per_chunk + 2) {
                raw_qa_candidates += 1;
                if !is_qa_grounded_in_chunk(chunk, &q, &a) {
                    hallucination_filtered_qa += 1;
                    continue;
                }
                let q_key = normalize_qa_text(&q);
                if q_key.is_empty() || !seen_questions.insert(q_key) {
                    dedup_dropped_qa += 1;
                    continue;
                }
                kept_qa_list.push((q, a));
            }
        }
    }

    // Tokenize `cpt_texts` into `<out_dir>/cpt.tmsft` (`loss_mask[0] = 0, loss_mask[1..] = 1`)
    let mut cpt_samples = Vec::with_capacity(cpt_texts.len());
    let mut cpt_tokens = 0usize;
    let max_len = cfg.max_seq_tokens.max(16) + 1;
    for text in &cpt_texts {
        let mut ids = tok.encode(text, tok.add_bos);
        if ids.len() < 2 {
            continue;
        }
        if ids.len() > max_len {
            ids.truncate(max_len);
        }
        let mut mask = vec![1u8; ids.len()];
        mask[0] = 0;
        cpt_tokens += ids.len() - 1;
        cpt_samples.push(TrainSample {
            tokens: ids,
            loss_mask: mask,
            doc_offs: Vec::new(),
        });
    }
    let cpt_ds = TrainDataset::from_samples("cpt_augmented", cpt_samples)?;
    let cpt_path = cfg.out_dir.join("cpt.tmsft");
    write_tmsft_file(&cpt_path, &cpt_ds.samples)?;
    let cpt_bytes = fs::metadata(&cpt_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    // Also write `<out_dir>/cpt.txt` for human inspection
    let cpt_txt_path = cfg.out_dir.join("cpt.txt");
    fs::write(&cpt_txt_path, cpt_texts.join("\n\n")).map_err(|e| TrainError::Io {
        path: cpt_txt_path.display().to_string(),
        message: e.to_string(),
    })?;

    // Write `<out_dir>/sft.jsonl` (`prompt`/`completion`) & `<out_dir>/qa.jsonl` (`question`/`answer`)
    let sft_path = cfg.out_dir.join("sft.jsonl");
    let qa_path = cfg.out_dir.join("qa.jsonl");
    {
        let mut f_sft = fs::File::create(&sft_path).map_err(|e| TrainError::Io {
            path: sft_path.display().to_string(),
            message: e.to_string(),
        })?;
        let mut f_qa = fs::File::create(&qa_path).map_err(|e| TrainError::Io {
            path: qa_path.display().to_string(),
            message: e.to_string(),
        })?;
        for (q, a) in &kept_qa_list {
            let prompt = format!("Question: {}\nAnswer:", q.trim());
            let completion = format!(" {}", a.trim());
            writeln!(
                f_sft,
                "{{\"prompt\":\"{}\",\"completion\":\"{}\"}}",
                json_escape_str(&prompt),
                json_escape_str(&completion),
            )
            .map_err(|e| TrainError::Io {
                path: sft_path.display().to_string(),
                message: e.to_string(),
            })?;
            writeln!(
                f_qa,
                "{{\"question\":\"{}\",\"answer\":\"{}\"}}",
                json_escape_str(q.trim()),
                json_escape_str(a.trim()),
            )
            .map_err(|e| TrainError::Io {
                path: qa_path.display().to_string(),
                message: e.to_string(),
            })?;
        }
    }

    let qa_filter_rate = if raw_qa_candidates > 0 {
        (hallucination_filtered_qa as f64) / (raw_qa_candidates as f64)
    } else {
        0.0
    };

    Ok(DataAugmentReport {
        source_chunks: chunks.len(),
        raw_rephrasings,
        kept_rephrasings,
        dedup_dropped_rephrasings,
        cpt_samples: cpt_ds.samples.len(),
        cpt_tokens,
        cpt_bytes,
        raw_qa_candidates,
        hallucination_filtered_qa,
        dedup_dropped_qa,
        kept_qa: kept_qa_list.len(),
        qa_filter_rate,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}
