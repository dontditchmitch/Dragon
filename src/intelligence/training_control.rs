//! Shared cooperative controls for pretraining and supervised fine-tuning workers.
//!
//! The two training objectives keep separate runners and metrics, but expose
//! the same pause/resume/stop state machine to their background services.
use std::sync::atomic::{AtomicU8, Ordering};

const RUNNING: u8 = 0;
const PAUSED: u8 = 1;
const STOPPED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingControlState { Running, Paused, Stop }

#[derive(Debug)]
pub struct TrainingControl { state: AtomicU8 }

impl TrainingControl {
    pub fn running() -> Self { Self { state: AtomicU8::new(RUNNING) } }
    pub fn stopped() -> Self { Self { state: AtomicU8::new(STOPPED) } }
    pub fn pause(&self) { self.state.store(PAUSED, Ordering::Release); }
    pub fn resume(&self) { self.state.store(RUNNING, Ordering::Release); }
    pub fn stop(&self) { self.state.store(STOPPED, Ordering::Release); }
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
}
