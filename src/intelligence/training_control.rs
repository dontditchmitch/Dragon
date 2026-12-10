//! Shared cooperative controls for pretraining and supervised fine-tuning workers.
//!
//! The two training objectives keep separate runners and metrics, but expose
//! the same pause/resume/stop state machine to their background services.
//! Stop is terminal: a late pause or resume request must never restart a job
//! after its worker has observed cancellation.
use std::sync::atomic::{AtomicU8, Ordering};

const RUNNING: u8 = 0;
const PAUSED: u8 = 1;
const STOPPED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingControlState {
    Running,
    Paused,
    Stop,
}

#[derive(Debug)]
pub struct TrainingControl {
    state: AtomicU8,
}

impl TrainingControl {
    pub fn running() -> Self {
        Self {
            state: AtomicU8::new(RUNNING),
        }
    }

    pub fn stopped() -> Self {
        Self {
            state: AtomicU8::new(STOPPED),
        }
    }

    /// Pause only an active run. A stopped run cannot be revived.
    pub fn pause(&self) {
        let _ = self.state.compare_exchange(
            RUNNING,
            PAUSED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Resume only a paused run. A stopped run cannot be revived.
    pub fn resume(&self) {
        let _ = self.state.compare_exchange(
            PAUSED,
            RUNNING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Stop is terminal and takes effect regardless of the current state.
    pub fn stop(&self) {
        self.state.store(STOPPED, Ordering::Release);
    }

    pub fn state(&self) -> TrainingControlState {
        match self.state.load(Ordering::Acquire) {
            PAUSED => TrainingControlState::Paused,
            STOPPED => TrainingControlState::Stop,
            _ => TrainingControlState::Running,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitions_between_running_paused_and_stopped() {
        let control = TrainingControl::running();
        assert_eq!(control.state(), TrainingControlState::Running);
        control.pause();
        assert_eq!(control.state(), TrainingControlState::Paused);
        control.resume();
        assert_eq!(control.state(), TrainingControlState::Running);
        control.stop();
        assert_eq!(control.state(), TrainingControlState::Stop);
    }

    #[test]
    fn pause_and_resume_cannot_revive_a_stopped_run() {
        let control = TrainingControl::running();
        control.stop();

        control.pause();
        assert_eq!(control.state(), TrainingControlState::Stop);

        control.resume();
        assert_eq!(control.state(), TrainingControlState::Stop);
    }

    #[test]
    fn resume_does_not_unpause_a_run_that_was_not_paused() {
        let control = TrainingControl::running();
        control.resume();
        assert_eq!(control.state(), TrainingControlState::Running);

        control.pause();
        control.stop();
        control.resume();
        assert_eq!(control.state(), TrainingControlState::Stop);
    }

    #[test]
    fn stopped_control_is_terminal_from_construction() {
        let control = TrainingControl::stopped();
        control.pause();
        control.resume();
        assert_eq!(control.state(), TrainingControlState::Stop);
    }
}
