//! Domain plain-text corpus preparation pipeline (`ADR-029` `D1`: `tinymodel data prepare`).
//!
//! Recursively ingests UTF-8 `.txt` and `.md` plain-text documents, normalizes whitespace,
//! splits by paragraphs (preserving the nearest section heading `# ...` as context prefix),
//! removes near-duplicate chunks via 5-gram shingle MinHash (`K = 64`), splits at the
//! **document** level into train/validation sets to prevent intra-document leakage, and
//! serializes `TMSFT` v1 files.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use tm_tokenizer::Tokenizer;

use crate::TrainError;
use crate::dataset::{TrainSample, write_tmsft_file};
use crate::optim::SplitMix64;

const MINHASH_K: usize = 64;
const SHINGLE_N: usize = 5;

#[derive(Debug, Clone)]
pub struct DataPrepareConfig {
    pub input_path: PathBuf,
    pub out_train: PathBuf,
    pub out_val: Option<PathBuf>,
    pub chunk_tokens: usize,
    pub val_split: f32,
    pub dedup_jaccard: f32,
    pub seed: u64,
}

impl Default for DataPrepareConfig {
    fn default() -> Self {
        Self {
            input_path: PathBuf::new(),
            out_train: PathBuf::new(),
            out_val: None,
            chunk_tokens: 1024,
            val_split: 0.05,
            dedup_jaccard: 0.85,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DataPrepareReport {
    pub total_docs: usize,
    pub train_docs: usize,
    pub val_docs: usize,
    pub raw_chunks: usize,
    pub dedup_dropped_chunks: usize,
    pub dedup_rate: f64,
    pub train_chunks: usize,
    pub val_chunks: usize,
    pub train_tokens: usize,
    pub val_tokens: usize,
    pub train_bytes: usize,
    pub val_bytes: usize,
    pub single_doc_tail_split: bool,
}

#[derive(Debug, Clone)]
struct RawDoc {
    rel_path: String,
    text: String,
}

fn collect_utf8_text_files(
    root: &Path,
    cur: &Path,
    out: &mut Vec<RawDoc>,
) -> Result<(), TrainError> {
    if cur.is_file() {
        let raw = fs::read(cur).map_err(|e| TrainError::Io {
            path: cur.display().to_string(),
            message: e.to_string(),
        })?;
        let text = String::from_utf8(raw).map_err(|e| TrainError::Dataset {
            path: cur.display().to_string(),
            detail: format!("file is not valid UTF-8 plain text: {e}"),
        })?;
        let rel = cur
            .strip_prefix(root)
            .ok()
            .and_then(|p| {
                let s = p.to_string_lossy();
                if s.is_empty() {
                    None
                } else {
                    Some(s.into_owned())
                }
            })
            .or_else(|| cur.file_name().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| cur.display().to_string());
        out.push(RawDoc {
            rel_path: rel,
            text,
        });
        return Ok(());
    }

    let entries = fs::read_dir(cur).map_err(|e| TrainError::Io {
        path: cur.display().to_string(),
        message: e.to_string(),
    })?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for ent in entries {
        let ent = ent.map_err(|e| TrainError::Io {
            path: cur.display().to_string(),
            message: e.to_string(),
        })?;
        paths.push(ent.path());
    }
    paths.sort();

    for p in paths {
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_utf8_text_files(root, &p, out)?;
        } else if p.is_file() {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "txt" | "md") {
                collect_utf8_text_files(root, &p, out)?;
            }
        }
    }
    Ok(())
}

/// Normalizes CRLF/CR newlines, strips trailing horizontal whitespace per line,
/// and collapses 3+ consecutive newlines into `\n\n`.
pub fn normalize_plain_text(raw: &str) -> String {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut out = String::with_capacity(raw.len());
    let mut blank_run = 0usize;
    for line in raw.split('\n') {
        let trimmed_end = line.trim_end_matches([' ', '\t', '\r']);
        if trimmed_end.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            if blank_run >= 1 && !out.is_empty() {
                out.push('\n');
            }
            blank_run = 0;
            out.push_str(trimmed_end);
            out.push('\n');
        }
    }
    while out.ends_with('\n') {
        out.pop();
    }
    out
}

fn is_heading_line(p: &str) -> bool {
    let first = p.lines().next().unwrap_or("").trim_start();
    first.starts_with('#') && first.len() <= 160
}

fn extract_heading_line(p: &str) -> Option<String> {
    let first = p.lines().next().unwrap_or("").trim();
    if first.starts_with('#') && first.len() <= 160 {
        Some(first.to_string())
    } else {
        None
    }
}

/// Splits a normalized plain-text document into token chunks of length `2 ..= chunk_tokens + 1`
/// along paragraph boundaries, prepending the nearest preceding `# ...` heading line as context
/// when a section spans multiple chunks.
pub fn chunk_document_paragraphs(
    norm_text: &str,
    tok: &Tokenizer,
    chunk_tokens: usize,
) -> Vec<TrainSample> {
    let max_sample_toks = chunk_tokens.max(2) + 1;
    let bos_reserve = usize::from(tok.add_bos);
    let body_budget = max_sample_toks.saturating_sub(bos_reserve).max(2);

    let paragraphs: Vec<&str> = norm_text
        .split("\n\n")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if paragraphs.is_empty() {
        return Vec::new();
    }

    let mut samples = Vec::new();
    let mut cur_heading: Option<String> = None;
    let mut cur_toks: Vec<u32> = Vec::new();
    let mut cur_has_body = false;

    let flush_cur =
        |cur_toks: &mut Vec<u32>, cur_has_body: &mut bool, samples: &mut Vec<TrainSample>| {
            if *cur_has_body && cur_toks.len() >= 2 {
                let mut full = Vec::with_capacity(cur_toks.len() + bos_reserve);
                if tok.add_bos
                    && let Some(bos) = tok.bos_id
                    && cur_toks.first().copied() != Some(bos)
                {
                    full.push(bos);
                }
                let keep = max_sample_toks.saturating_sub(full.len());
                full.extend_from_slice(&cur_toks[..cur_toks.len().min(keep)]);
                if full.len() >= 2 {
                    let mut mask = vec![1u8; full.len()];
                    mask[0] = 0;
                    samples.push(TrainSample {
                        tokens: full,
                        loss_mask: mask,
                        doc_offs: Vec::new(),
                    });
                }
            }
            cur_toks.clear();
            *cur_has_body = false;
        };

    for para in paragraphs {
        if let Some(h) = extract_heading_line(para) {
            cur_heading = Some(h);
        }
        let para_only_heading = is_heading_line(para) && !para.contains('\n');
        let sep_para = if cur_toks.is_empty() {
            para.to_string()
        } else {
            format!("\n\n{para}")
        };
        let p_ids = tok.encode(&sep_para, false);
        if p_ids.is_empty() {
            continue;
        }

        if cur_toks.len() + p_ids.len() <= body_budget {
            cur_toks.extend_from_slice(&p_ids);
            if !para_only_heading {
                cur_has_body = true;
            }
            continue;
        }

        // Current chunk is full: flush it before starting a new chunk.
        flush_cur(&mut cur_toks, &mut cur_has_body, &mut samples);

        // Seed the new chunk with the active heading prefix (if this paragraph isn't already that heading).
        let prefix_ids = if !is_heading_line(para)
            && let Some(ref h) = cur_heading
        {
            let h_ids = tok.encode(&format!("{h}\n\n"), false);
            if h_ids.len() * 3 <= body_budget {
                h_ids
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let raw_p_ids = tok.encode(para, false);
        if prefix_ids.len() + raw_p_ids.len() <= body_budget {
            cur_toks.extend_from_slice(&prefix_ids);
            cur_toks.extend_from_slice(&raw_p_ids);
            cur_has_body = !para_only_heading;
        } else {
            // Paragraph alone exceeds `body_budget`: slice cleanly into windows preserving `prefix_ids`.
            let avail = body_budget.saturating_sub(prefix_ids.len()).max(2);
            let mut off = 0usize;
            while off < raw_p_ids.len() {
                let end = (off + avail).min(raw_p_ids.len());
                cur_toks.extend_from_slice(&prefix_ids);
                cur_toks.extend_from_slice(&raw_p_ids[off..end]);
                cur_has_body = true;
                if end < raw_p_ids.len() {
                    flush_cur(&mut cur_toks, &mut cur_has_body, &mut samples);
                }
                off = end;
            }
        }
    }

    flush_cur(&mut cur_toks, &mut cur_has_body, &mut samples);
    samples
}

fn compute_minhash_sig(tokens: &[u32]) -> [u64; MINHASH_K] {
    let mut sig = [u64::MAX; MINHASH_K];
    let n = tokens.len();
    if n == 0 {
        return sig;
    }
    let win = SHINGLE_N.min(n);
    for i in 0..=(n - win) {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &tok in &tokens[i..i + win] {
            h ^= (tok as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        for (k, slot) in sig.iter_mut().enumerate() {
            let mut z = h.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            if z < *slot {
                *slot = z;
            }
        }
    }
    sig
}

pub(crate) fn minhash_signature(text: &str) -> [u64; MINHASH_K] {
    let words: Vec<u32> = text
        .split_whitespace()
        .map(|w| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for b in w.as_bytes() {
                h ^= b.to_ascii_lowercase() as u64;
                h = h.wrapping_mul(0x1000_0000_01B3);
            }
            (h ^ (h >> 32)) as u32
        })
        .collect();
    compute_minhash_sig(&words)
}

pub(crate) fn minhash_jaccard(a: &[u64; MINHASH_K], b: &[u64; MINHASH_K]) -> f32 {
    let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    (matches as f32) / (MINHASH_K as f32)
}

fn dedup_samples(samples: Vec<TrainSample>, threshold: f32) -> (Vec<TrainSample>, usize) {
    if threshold <= 0.0 || threshold > 1.0 {
        return (samples, 0);
    }
    let mut kept: Vec<TrainSample> = Vec::with_capacity(samples.len());
    let mut sigs: Vec<[u64; MINHASH_K]> = Vec::with_capacity(samples.len());
    let mut exact_seen: HashSet<u64> = HashSet::with_capacity(samples.len());
    let mut dropped = 0usize;

    for s in samples {
        let sig = compute_minhash_sig(&s.tokens);
        if threshold >= 1.0 {
            if !exact_seen.insert(sig[0] ^ sig[1].rotate_left(13)) {
                dropped += 1;
                continue;
            }
        } else if sigs
            .iter()
            .any(|prev| minhash_jaccard(prev, &sig) >= threshold)
        {
            dropped += 1;
            continue;
        }
        sigs.push(sig);
        kept.push(s);
    }
    (kept, dropped)
}

/// Runs the full `tinymodel data prepare` pipeline and writes train (and optional val) `TMSFT` files.
pub fn run_data_prepare(
    cfg: &DataPrepareConfig,
    tok: &Tokenizer,
) -> Result<DataPrepareReport, TrainError> {
    if cfg.chunk_tokens < 4 {
        return Err(TrainError::InvalidConfig(
            "--chunk-tokens must be >= 4".to_string(),
        ));
    }
    if !(0.0..=0.5).contains(&cfg.val_split) {
        return Err(TrainError::InvalidConfig(
            "--val-split must be in 0.0..=0.5".to_string(),
        ));
    }

    let mut raw_docs = Vec::new();
    collect_utf8_text_files(&cfg.input_path, &cfg.input_path, &mut raw_docs)?;
    raw_docs.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    if raw_docs.is_empty() {
        return Err(TrainError::Dataset {
            path: cfg.input_path.display().to_string(),
            detail: "no UTF-8 .txt or .md files found".to_string(),
        });
    }

    let mut doc_chunks: Vec<Vec<TrainSample>> = Vec::new();
    for doc in &raw_docs {
        let norm = normalize_plain_text(&doc.text);
        let chunks = chunk_document_paragraphs(&norm, tok, cfg.chunk_tokens);
        if !chunks.is_empty() {
            doc_chunks.push(chunks);
        }
    }
    let total_docs = doc_chunks.len();
    if total_docs == 0 {
        return Err(TrainError::Dataset {
            path: cfg.input_path.display().to_string(),
            detail: "documents produced 0 valid token chunks (len >= 2)".to_string(),
        });
    }

    let want_val = cfg.val_split > 0.0 || cfg.out_val.is_some();
    let eff_val_split = if want_val && cfg.val_split == 0.0 {
        0.05
    } else {
        cfg.val_split
    };

    let mut train_raw = Vec::new();
    let mut val_raw = Vec::new();
    let train_docs: usize;
    let mut val_docs = 0usize;
    let mut single_doc_tail_split = false;

    if !want_val || eff_val_split <= 0.0 {
        train_docs = total_docs;
        for mut ch in doc_chunks {
            train_raw.append(&mut ch);
        }
    } else if total_docs == 1 {
        // Single-file corpus fallback: take contiguous tail chunks as held-out validation.
        single_doc_tail_split = true;
        let all = doc_chunks.into_iter().next().unwrap_or_default();
        if all.len() >= 2 {
            let n_val = ((all.len() as f32 * eff_val_split).round() as usize)
                .max(1)
                .min(all.len() - 1);
            let split_at = all.len() - n_val;
            train_raw.extend_from_slice(&all[..split_at]);
            val_raw.extend_from_slice(&all[split_at..]);
            train_docs = 1;
            val_docs = 1;
        } else {
            train_raw = all;
            train_docs = 1;
        }
    } else {
        // Deterministic document-level permutation so chunks from the same document NEVER cross train/val.
        let mut order: Vec<usize> = (0..total_docs).collect();
        let mut rng = SplitMix64::new(cfg.seed);
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let n_val_docs = ((total_docs as f32 * eff_val_split).round() as usize)
            .max(1)
            .min(total_docs - 1);
        val_docs = n_val_docs;
        train_docs = total_docs - n_val_docs;
        for (rank, doc_idx) in order.into_iter().enumerate() {
            if rank < n_val_docs {
                val_raw.extend(doc_chunks[doc_idx].iter().cloned());
            } else {
                train_raw.extend(doc_chunks[doc_idx].iter().cloned());
            }
        }
    }

    let raw_chunks = train_raw.len() + val_raw.len();
    let (train_dedup, drop_tr) = dedup_samples(train_raw, cfg.dedup_jaccard);
    // Also deduplicate validation AND ensure no near-duplicate of a train chunk stays in validation!
    let (val_self_dedup, drop_va_self) = dedup_samples(val_raw, cfg.dedup_jaccard);
    let train_sigs: Vec<[u64; MINHASH_K]> = train_dedup
        .iter()
        .map(|s| compute_minhash_sig(&s.tokens))
        .collect();
    let mut val_dedup = Vec::with_capacity(val_self_dedup.len());
    let mut drop_va_cross = 0usize;
    for s in val_self_dedup {
        let sig = compute_minhash_sig(&s.tokens);
        if cfg.dedup_jaccard > 0.0
            && cfg.dedup_jaccard < 1.0
            && train_sigs
                .iter()
                .any(|ts| minhash_jaccard(ts, &sig) >= cfg.dedup_jaccard)
        {
            drop_va_cross += 1;
            continue;
        }
        val_dedup.push(s);
    }

    if train_dedup.is_empty() {
        return Err(TrainError::Dataset {
            path: cfg.input_path.display().to_string(),
            detail: "0 training chunks remained after deduplication".to_string(),
        });
    }

    if let Some(parent) = cfg.out_train.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| TrainError::Io {
            path: parent.display().to_string(),
            message: e.to_string(),
        })?;
    }
    let train_bytes = write_tmsft_file(&cfg.out_train, &train_dedup)?;

    let mut val_bytes = 0usize;
    if !val_dedup.is_empty()
        && let Some(ref vp) = cfg.out_val
    {
        if let Some(parent) = vp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| TrainError::Io {
                path: parent.display().to_string(),
                message: e.to_string(),
            })?;
        }
        val_bytes = write_tmsft_file(vp, &val_dedup)?;
    }

    let dedup_dropped_chunks = drop_tr + drop_va_self + drop_va_cross;
    let dedup_rate = if raw_chunks > 0 {
        (dedup_dropped_chunks as f64) / (raw_chunks as f64)
    } else {
        0.0
    };
    let train_tokens: usize = train_dedup.iter().map(|s| s.tokens.len()).sum();
    let val_tokens: usize = val_dedup.iter().map(|s| s.tokens.len()).sum();

    Ok(DataPrepareReport {
        total_docs,
        train_docs,
        val_docs,
        raw_chunks,
        dedup_dropped_chunks,
        dedup_rate,
        train_chunks: train_dedup.len(),
        val_chunks: val_dedup.len(),
        train_tokens,
        val_tokens,
        train_bytes,
        val_bytes,
        single_doc_tail_split,
    })
}
