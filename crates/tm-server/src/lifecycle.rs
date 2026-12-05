//! Explicit request lifecycle state machine (`ARCHITECTURE.md` §6 & `04-strata-lessons.md` §5).
//!
//! Valid transitions:
//! - `Queued -> Running(Prefill)` (admitted into an execution slot)
//! - `Queued -> Cancelled` (client dropped before admission; zero KV pages allocated)
//! - `Queued -> Failed` (queue rejected or pre-validation error)
//! - `Running(Prefill) -> Running(Decode)` (prefill finished, first token sampled)
//! - `Running(_) -> Completed(FinishReason)` (EOS, stop string, tool calls, or max_tokens)
//! - `Running(_) -> Cancelled` (client disconnected mid-stream; KV pages reclaimed immediately)
//! - `Running(_) -> Failed` (context overflow, KV exhaustion, or non-finite logits)
//!
//! Terminal states (`Completed`, `Cancelled`, `Failed`) reject any further transition.

use std::time::Instant;

use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunPhase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    Queued,
    Running(RunPhase),
    Completed(FinishReason),
    Cancelled,
    Failed(String),
}

#[derive(Debug, Error)]
#[error("illegal request lifecycle transition from {from} to {to}")]
pub struct LifecycleError {
    pub from: &'static str,
    pub to: &'static str,
}

impl RequestState {
    pub fn label(&self) -> &'static str {
        match self {
            RequestState::Queued => "queued",
            RequestState::Running(RunPhase::Prefill) => "running:prefill",
            RequestState::Running(RunPhase::Decode) => "running:decode",
            RequestState::Completed(_) => "completed",
            RequestState::Cancelled => "cancelled",
            RequestState::Failed(_) => "failed",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            RequestState::Completed(_) | RequestState::Cancelled | RequestState::Failed(_)
        )
    }
}

/// Tracks a single request's validated lifecycle state and phase timings.
#[derive(Debug, Clone)]
pub struct RequestLifecycle {
    pub request_id: String,
    state: RequestState,
    pub enqueued_at: Instant,
    pub prefill_started_at: Option<Instant>,
    pub decode_started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
}

impl RequestLifecycle {
    pub fn new(request_id: impl Into<String>) -> Self {
        Self {
            request_id: request_id.into(),
            state: RequestState::Queued,
            enqueued_at: Instant::now(),
            prefill_started_at: None,
            decode_started_at: None,
            finished_at: None,
        }
    }

    pub fn state(&self) -> &RequestState {
        &self.state
    }

    pub fn is_terminal(&self) -> bool {
        self.state.is_terminal()
    }

    pub fn start_prefill(&mut self) -> Result<(), LifecycleError> {
        match self.state {
            RequestState::Queued => {
                self.state = RequestState::Running(RunPhase::Prefill);
                self.prefill_started_at = Some(Instant::now());
                Ok(())
            }
            _ => Err(LifecycleError {
                from: self.state.label(),
                to: "running:prefill",
            }),
        }
    }

    pub fn start_decode(&mut self) -> Result<(), LifecycleError> {
        match self.state {
            RequestState::Running(RunPhase::Prefill) => {
                self.state = RequestState::Running(RunPhase::Decode);
                self.decode_started_at = Some(Instant::now());
                Ok(())
            }
            _ => Err(LifecycleError {
                from: self.state.label(),
                to: "running:decode",
            }),
        }
    }

    pub fn complete(&mut self, reason: FinishReason) -> Result<(), LifecycleError> {
        match self.state {
            RequestState::Running(_) => {
                self.state = RequestState::Completed(reason);
                self.finished_at = Some(Instant::now());
                Ok(())
            }
            _ => Err(LifecycleError {
                from: self.state.label(),
                to: "completed",
            }),
        }
    }

    pub fn cancel(&mut self) -> Result<(), LifecycleError> {
        if self.state.is_terminal() {
            return Err(LifecycleError {
                from: self.state.label(),
                to: "cancelled",
            });
        }
        self.state = RequestState::Cancelled;
        self.finished_at = Some(Instant::now());
        Ok(())
    }

    pub fn fail(&mut self, error: impl Into<String>) -> Result<(), LifecycleError> {
        if self.state.is_terminal() {
            return Err(LifecycleError {
                from: self.state.label(),
                to: "failed",
            });
        }
        self.state = RequestState::Failed(error.into());
        self.finished_at = Some(Instant::now());
        Ok(())
    }

    pub fn prefill_ms(&self) -> f64 {
        match (
            self.prefill_started_at,
            self.decode_started_at.or(self.finished_at),
        ) {
            (Some(t0), Some(t1)) => t1.saturating_duration_since(t0).as_secs_f64() * 1e3,
            _ => 0.0,
        }
    }

    pub fn decode_ms(&self) -> f64 {
        match (self.decode_started_at, self.finished_at) {
            (Some(t0), Some(t1)) => t1.saturating_duration_since(t0).as_secs_f64() * 1e3,
            (Some(t0), None) => t0.elapsed().as_secs_f64() * 1e3,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_valid_and_invalid_transitions() {
        let mut lc = RequestLifecycle::new("req-1");
        assert_eq!(*lc.state(), RequestState::Queued);
        assert!(lc.start_decode().is_err());
        assert!(lc.complete(FinishReason::Stop).is_err());

        lc.start_prefill().unwrap();
        assert_eq!(*lc.state(), RequestState::Running(RunPhase::Prefill));
        assert!(lc.start_prefill().is_err());

        lc.start_decode().unwrap();
        assert_eq!(*lc.state(), RequestState::Running(RunPhase::Decode));

        lc.complete(FinishReason::ToolCalls).unwrap();
        assert!(lc.is_terminal());
        assert!(lc.cancel().is_err());
        assert!(lc.fail("late").is_err());
    }

    #[test]
    fn queued_request_can_cancel_directly() {
        let mut lc = RequestLifecycle::new("req-2");
        lc.cancel().unwrap();
        assert_eq!(*lc.state(), RequestState::Cancelled);
        assert!(lc.start_prefill().is_err());
    }
}
