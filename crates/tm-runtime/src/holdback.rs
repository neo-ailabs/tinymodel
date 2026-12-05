//! Text-level stop-string detector with suffix holdback and UTF-8 boundary buffering
//! (`AGENTS.md` §9, `ARCHITECTURE.md` §6, `TESTING.md` L5).
//!
//! Never matches stop strings at the sub-token ID level (which would falsely truncate words like
//! `"Nerazim"` when stopping on `"Neraz\n"`, or miss multi-token stop sequences split differently
//! across BPE merges). Also holds back incomplete trailing 1–3 byte UTF-8 sequences so multi-byte
//! characters split across tokens never emit spurious `\u{FFFD}` during streaming.

/// Outcome of feeding newly decoded token bytes into [`StopHoldback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HoldbackStep {
    /// Safe UTF-8 text ready to emit immediately.
    Emit(String),
    /// All pending bytes might still complete a stop string or UTF-8 character; hold for now.
    Hold,
    /// A stop string matched! Emit `text_before_stop` (if non-empty) and terminate generation.
    Stopped {
        text_before_stop: String,
        matched_stop: String,
    },
}

/// Streaming byte-level UTF-8 + stop-string holdback filter.
#[derive(Debug, Clone)]
pub struct StopHoldback {
    stop_bytes: Vec<Vec<u8>>,
    max_stop_len: usize,
    raw_buf: Vec<u8>,
    emitted_len: usize,
    stopped: bool,
    matched_stop: Option<String>,
}

impl StopHoldback {
    /// Creates a new filter from `stop_strings` (empty stop strings are ignored).
    pub fn new<S: AsRef<str>>(stop_strings: &[S]) -> Self {
        let mut stop_bytes = Vec::with_capacity(stop_strings.len());
        let mut max_stop_len = 0usize;
        for s in stop_strings {
            let b = s.as_ref().as_bytes();
            if !b.is_empty() {
                max_stop_len = max_stop_len.max(b.len());
                stop_bytes.push(b.to_vec());
            }
        }
        Self {
            stop_bytes,
            max_stop_len,
            raw_buf: Vec::with_capacity(256),
            emitted_len: 0,
            stopped: false,
            matched_stop: None,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Feeds raw decoded token bytes and returns either safe text to emit, `Hold`, or `Stopped`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> HoldbackStep {
        if self.stopped {
            return HoldbackStep::Hold;
        }
        self.raw_buf.extend_from_slice(bytes);

        // 1. Check for the earliest full occurrence of any stop string in un-emitted tail
        //    (extending backward by `max_stop_len - 1` so matches spanning emitted boundary cannot happen,
        //    because we ALWAYS hold back any suffix that is a prefix of a stop string!).
        if !self.stop_bytes.is_empty() {
            let search_start = self.emitted_len;
            let tail = &self.raw_buf[search_start..];
            let mut earliest: Option<(usize, usize)> = None; // (rel_pos, stop_idx)
            for (s_idx, pat) in self.stop_bytes.iter().enumerate() {
                if let Some(pos) = find_subslice(tail, pat)
                    && earliest.is_none_or(|(best_pos, _)| pos < best_pos)
                {
                    earliest = Some((pos, s_idx));
                }
            }
            if let Some((rel_pos, s_idx)) = earliest {
                let match_abs = search_start + rel_pos;
                let text_before =
                    String::from_utf8_lossy(&self.raw_buf[self.emitted_len..match_abs])
                        .into_owned();
                self.emitted_len = match_abs;
                self.stopped = true;
                let matched = String::from_utf8_lossy(&self.stop_bytes[s_idx]).into_owned();
                self.matched_stop = Some(matched.clone());
                return HoldbackStep::Stopped {
                    text_before_stop: text_before,
                    matched_stop: matched,
                };
            }
        }

        // 2. Compute longest suffix of `raw_buf[emitted_len..]` that is a strict prefix of any stop string.
        let tail = &self.raw_buf[self.emitted_len..];
        let mut stop_hold = 0usize;
        if self.max_stop_len > 1 {
            let max_check = tail.len().min(self.max_stop_len - 1);
            for len in (1..=max_check).rev() {
                let suf = &tail[tail.len() - len..];
                if self
                    .stop_bytes
                    .iter()
                    .any(|p| p.len() > len && p.starts_with(suf))
                {
                    stop_hold = len;
                    break;
                }
            }
        }

        // 3. Also hold back any trailing incomplete UTF-8 codepoint (`1..=3` bytes) so valid UTF-8
        //    split across token boundaries never emits `\u{FFFD}` prematurely.
        let candidate_end = tail.len() - stop_hold;
        let safe_rel = utf8_safe_emit_len(&tail[..candidate_end]);
        if safe_rel == 0 {
            return HoldbackStep::Hold;
        }
        let delta = String::from_utf8_lossy(&tail[..safe_rel]).into_owned();
        self.emitted_len += safe_rel;
        HoldbackStep::Emit(delta)
    }

    /// Flushes any remaining held-back bytes at EOS / `max_tokens` (returns empty if already stopped).
    pub fn finish(&mut self) -> String {
        if self.stopped || self.emitted_len >= self.raw_buf.len() {
            return String::new();
        }
        let rem = String::from_utf8_lossy(&self.raw_buf[self.emitted_len..]).into_owned();
        self.emitted_len = self.raw_buf.len();
        rem
    }
}

/// Finds the earliest occurrence of `needle` inside `haystack`.
#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let last_start = haystack.len() - needle.len();
    let mut i = 0usize;
    while i <= last_start {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Returns the largest prefix length `<= bytes.len()` that does NOT cut off a trailing incomplete
/// (but potentially valid) UTF-8 multi-byte sequence. Invalid byte sequences that cannot possibly
/// become valid with more trailing bytes are INCLUDED so `from_utf8_lossy` recovers immediately.
pub fn utf8_safe_emit_len(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    // Check up to the last 3 bytes to see if the buffer ends with a valid incomplete UTF-8 start.
    let check_start = bytes.len().saturating_sub(3);
    for pos in (check_start..bytes.len()).rev() {
        let b = bytes[pos];
        if b < 0x80 {
            // Pure ASCII ends cleanly.
            return bytes.len();
        }
        if (b & 0xC0) == 0x80 {
            // Continuation byte — keep scanning backwards for the lead byte.
            continue;
        }
        // Found a lead byte at `pos`. Determine expected sequence length.
        let expected_len = if (0xC2..=0xDF).contains(&b) {
            2
        } else if (0xE0..=0xEF).contains(&b) {
            3
        } else if (0xF0..=0xF4).contains(&b) {
            4
        } else {
            // Invalid lead byte (0xC0, 0xC1, 0xF5..=0xFF): cannot become valid -> emit all.
            return bytes.len();
        };
        let have = bytes.len() - pos;
        if have < expected_len {
            // Verify all existing continuation bytes in `pos+1..` are valid UTF-8 continuations
            // (including E0/ED/F0/F4 overlong/surrogate range checks on the second byte).
            let valid_cont = bytes[pos + 1..].iter().all(|&c| (c & 0xC0) == 0x80)
                && (have < 2
                    || match b {
                        0xE0 => bytes[pos + 1] >= 0xA0,
                        0xED => bytes[pos + 1] <= 0x9F,
                        0xF0 => bytes[pos + 1] >= 0x90,
                        0xF4 => bytes[pos + 1] <= 0x8F,
                        _ => true,
                    });
            if valid_cont {
                return pos;
            }
        }
        return bytes.len();
    }
    // Only continuation bytes in the last 3 bytes with no lead byte found within 3 bytes -> invalid, emit all.
    bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nerazim_not_falsely_truncated_by_stop_prefix() {
        let mut hb = StopHoldback::new(&["Neraz\n", "</tool_call>"]);
        let mut out = String::new();
        for piece in ["Hello ", "Neraz", "im", " world"] {
            match hb.push_bytes(piece.as_bytes()) {
                HoldbackStep::Emit(s) => out.push_str(&s),
                HoldbackStep::Hold => {}
                HoldbackStep::Stopped { .. } => panic!("unexpected stop on Nerazim"),
            }
        }
        out.push_str(&hb.finish());
        assert_eq!(out, "Hello Nerazim world");
        assert!(!hb.is_stopped());
    }

    #[test]
    fn multi_token_stop_with_trailing_text_trimmed() {
        let mut hb = StopHoldback::new(&["\nUser:", "END"]);
        let mut out = String::new();
        let mut matched = None;
        for piece in ["Answer is 42", "\nUs", "er: ignored tail"] {
            match hb.push_bytes(piece.as_bytes()) {
                HoldbackStep::Emit(s) => out.push_str(&s),
                HoldbackStep::Hold => {}
                HoldbackStep::Stopped {
                    text_before_stop,
                    matched_stop,
                } => {
                    out.push_str(&text_before_stop);
                    matched = Some(matched_stop);
                    break;
                }
            }
        }
        assert_eq!(out, "Answer is 42");
        assert_eq!(matched.as_deref(), Some("\nUser:"));
        assert!(hb.is_stopped());
    }

    #[test]
    fn utf8_split_byte_by_byte_never_corrupts() {
        let text = "你好，世界🌍！STOP_HERE trailing";
        let mut hb = StopHoldback::new(&["STOP_HERE"]);
        let mut out = String::new();
        for &b in text.as_bytes() {
            match hb.push_bytes(&[b]) {
                HoldbackStep::Emit(s) => {
                    assert!(
                        !s.contains('\u{FFFD}'),
                        "unexpected replacement char in '{s}'"
                    );
                    out.push_str(&s);
                }
                HoldbackStep::Hold => {}
                HoldbackStep::Stopped {
                    text_before_stop,
                    matched_stop,
                } => {
                    out.push_str(&text_before_stop);
                    assert_eq!(matched_stop, "STOP_HERE");
                    break;
                }
            }
        }
        assert_eq!(out, "你好，世界🌍！");
    }

    #[test]
    fn invalid_utf8_recovers_gracefully() {
        let mut hb = StopHoldback::new::<&str>(&[]);
        let mut out = String::new();
        for &b in &[b'A', 0xFF, b'B'] {
            if let HoldbackStep::Emit(s) = hb.push_bytes(&[b]) {
                out.push_str(&s);
            }
        }
        out.push_str(&hb.finish());
        assert_eq!(out, "A\u{FFFD}B");
    }
}
