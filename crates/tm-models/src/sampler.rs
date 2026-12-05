//! Token sampler supporting greedy, temperature, top-k, top-p, min-p,
//! repeat/frequency/presence penalties, and logit bias with deterministic PRNG seeding.

/// Sampling hyperparameters (`F-11`).
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 42,
        }
    }
}

/// Reusable token sampler with pre-allocated candidate and frequency scratch buffers
/// (zero heap allocations during token sampling).
pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
    candidates: Vec<(u32, f32)>,
    freq_counts: Vec<u32>,
    touched_ids: Vec<u32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig, vocab_size: usize) -> Self {
        let seed = if cfg.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            cfg.seed
        };
        Self {
            cfg,
            rng_state: seed,
            candidates: Vec::with_capacity(vocab_size),
            freq_counts: vec![0u32; vocab_size],
            touched_ids: Vec::with_capacity(256),
        }
    }

    pub fn config(&self) -> SamplerConfig {
        self.cfg
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Samples the next token ID from `logits` (optionally penalizing `recent_tokens`).
    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[u32]) -> u32 {
        self.sample_with_bias(logits, recent_tokens, &[])
    }

    /// Samples the next token ID from `logits`, applying optional `logit_bias`,
    /// `repeat_penalty`, `frequency_penalty`, and `presence_penalty` (`F-11`).
    pub fn sample_with_bias(
        &mut self,
        logits: &[f32],
        recent_tokens: &[u32],
        logit_bias: &[(u32, f32)],
    ) -> u32 {
        let has_repeat = (self.cfg.repeat_penalty - 1.0).abs() >= 1e-6;
        let has_freq = self.cfg.frequency_penalty.abs() >= 1e-6;
        let has_pres = self.cfg.presence_penalty.abs() >= 1e-6;
        if self.cfg.temperature <= 0.0
            && !has_repeat
            && !has_freq
            && !has_pres
            && logit_bias.is_empty()
        {
            return argmax(logits);
        }

        self.candidates.clear();
        for (id, &val) in logits.iter().enumerate() {
            self.candidates.push((id as u32, val));
        }

        // Apply additive logit bias (OpenAI `logit_bias`)
        for &(tid, bias) in logit_bias {
            if let Some(entry) = self.candidates.get_mut(tid as usize) {
                entry.1 += bias;
            }
        }

        // Apply repeat / frequency / presence penalties without heap allocation
        if (has_repeat || has_freq || has_pres) && !recent_tokens.is_empty() {
            if self.freq_counts.len() < logits.len() {
                self.freq_counts.resize(logits.len(), 0);
            }
            self.touched_ids.clear();
            for &tid in recent_tokens {
                let idx = tid as usize;
                if idx < self.freq_counts.len() {
                    if self.freq_counts[idx] == 0 {
                        self.touched_ids.push(tid);
                    }
                    self.freq_counts[idx] = self.freq_counts[idx].saturating_add(1);
                }
            }
            let pen = self.cfg.repeat_penalty;
            let fpen = self.cfg.frequency_penalty;
            let ppen = self.cfg.presence_penalty;
            for &tid in &self.touched_ids {
                let idx = tid as usize;
                let cnt = self.freq_counts[idx];
                self.freq_counts[idx] = 0;
                if let Some(entry) = self.candidates.get_mut(idx) {
                    if has_repeat {
                        if entry.1 > 0.0 {
                            entry.1 /= pen;
                        } else {
                            entry.1 *= pen;
                        }
                    }
                    if has_freq {
                        entry.1 -= fpen * (cnt as f32);
                    }
                    if has_pres {
                        entry.1 -= ppen;
                    }
                }
            }
        }

        if self.cfg.temperature <= 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for &(id, v) in &self.candidates {
                if v > best_val {
                    best_val = v;
                    best_id = id;
                }
            }
            return best_id;
        }

        // Sort descending by logit
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Top-k truncation
        if self.cfg.top_k > 0 && self.cfg.top_k < self.candidates.len() {
            self.candidates.truncate(self.cfg.top_k);
        }

        // Temperature + softmax
        let inv_temp = 1.0 / self.cfg.temperature;
        let max_logit = self.candidates[0].1;
        let mut sum = 0.0f32;
        for entry in &mut self.candidates {
            let p = ((entry.1 - max_logit) * inv_temp).exp();
            entry.1 = p;
            sum += p;
        }
        let inv_sum = 1.0 / sum;
        for entry in &mut self.candidates {
            entry.1 *= inv_sum;
        }

        // Min-p filtering
        if self.cfg.min_p > 0.0 {
            let thresh = self.candidates[0].1 * self.cfg.min_p;
            let mut keep = 1usize;
            while keep < self.candidates.len() && self.candidates[keep].1 >= thresh {
                keep += 1;
            }
            self.candidates.truncate(keep);
        }

        // Top-p (nucleus) filtering
        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for entry in &self.candidates {
                cum += entry.1;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        // Renormalize & sample
        let total: f32 = self.candidates.iter().map(|e| e.1).sum();
        let target = self.next_f32() * total;
        let mut acc = 0.0f32;
        for &(id, p) in &self.candidates {
            acc += p;
            if acc >= target {
                return id;
            }
        }
        self.candidates.last().map(|e| e.0).unwrap_or(0)
    }
}

/// Greedy argmax over logits.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_determinism() {
        let logits = [0.1f32, 2.5, 1.8, -0.5, 2.4];
        let mut s_greedy = Sampler::new(SamplerConfig::default(), logits.len());
        assert_eq!(s_greedy.sample(&logits, &[]), 1);

        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 12345,
        };
        let mut s1 = Sampler::new(cfg, logits.len());
        let mut s2 = Sampler::new(cfg, logits.len());
        let seq1: Vec<u32> = (0..16).map(|_| s1.sample(&logits, &[1])).collect();
        let seq2: Vec<u32> = (0..16).map(|_| s2.sample(&logits, &[1])).collect();
        assert_eq!(seq1, seq2);

        // Logit bias & frequency/presence penalty test
        let mut sb = Sampler::new(SamplerConfig::default(), logits.len());
        assert_eq!(sb.sample_with_bias(&logits, &[], &[(3, 10.0)]), 3);
        let cfg_fp = SamplerConfig {
            temperature: 0.0,
            frequency_penalty: 1.0,
            presence_penalty: 0.5,
            ..SamplerConfig::default()
        };
        let mut sfp = Sampler::new(cfg_fp, logits.len());
        // Token 1 appeared twice -> penalty = 2.0 + 0.5 = 2.5 -> 2.5 - 2.5 = 0.0, so token 4 (2.4) wins
        assert_eq!(sfp.sample(&logits, &[1, 1]), 4);
    }
}
