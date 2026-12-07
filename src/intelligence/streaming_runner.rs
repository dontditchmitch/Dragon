//! Disk-backed training runner. It never materializes the full token corpus.
use super::{checkpoint::TrainingProgress, model::DecoderModel, token_corpus::TokenCorpus, training::{AdamW, TrainingError}, training_runner::{TrainingMetrics, TrainingRunConfig, TrainingRunError, TrainingRunSummary}};
use std::time::Instant;

pub fn run_training_from_token_corpus<F, S, C>(
    model: &mut DecoderModel, optimizer: &mut AdamW, training: &TokenCorpus,
    config: &TrainingRunConfig, progress: &mut TrainingProgress,
    checkpoint_interval: u64, mut should_stop: S,
    mut on_checkpoint: C, mut on_progress: F,
) -> Result<TrainingRunSummary, TrainingRunError>
where F: FnMut(&TrainingMetrics), S: FnMut() -> bool,
      C: FnMut(&DecoderModel, &AdamW, &TrainingProgress) -> Result<(), String> {
    config.validate(model.config().context_length)?;
    if progress.optimizer_step != optimizer.state().step { return Err(TrainingError::InvalidConfig("checkpoint progress does not match optimizer step").into()); }
    let stride = config.batch_size.checked_mul(config.sequence_length).ok_or(TrainingError::InvalidConfig("batch dimensions overflow"))?;
    let stride_u64 = u64::try_from(stride).map_err(|_| TrainingError::InvalidConfig("batch dimensions exceed file offsets"))?;
    let batches_per_pass = training.token_count().saturating_sub(1) / stride_u64;
    if batches_per_pass == 0 { return Err(TrainingError::InvalidConfig("training corpus has no complete batch").into()); }
    let identity = serde_json::to_string(&(config.batch_size, config.sequence_length, config.validation_interval, config.max_validation_batches)).map_err(|e| TrainingRunError::Checkpoint(e.to_string()))?;
    if progress.run_config_json.is_empty() { progress.run_config_json = identity; }
    else if progress.run_config_json != identity { return Err(TrainingError::InvalidConfig("resume configuration does not match checkpoint").into()); }
    let initial_tokens = progress.tokens_processed; let started = Instant::now();
    let mut steps = 0_u64; let mut final_loss = f32::NAN; let mut stopped = false; let mut last_checkpoint = None;
    while steps < config.max_steps {
        if should_stop() { stopped = true; break; }
        let batch_index = progress.next_batch_index % batches_per_pass;
        let batch = training.batch_at(batch_index, config.batch_size, config.sequence_length)
            .map_err(|e| TrainingRunError::Checkpoint(e.to_string()))?;
        let result = model.train_step(&batch.inputs, &batch.targets, 0, optimizer)?;
        steps = steps.checked_add(1).ok_or(TrainingError::StepOverflow)?;
        progress.optimizer_step = result.optimizer_step;
        progress.next_batch_index = progress.next_batch_index.checked_add(1).ok_or(TrainingError::StepOverflow)?;
        progress.tokens_processed = progress.tokens_processed.checked_add(stride_u64).ok_or(TrainingError::StepOverflow)?;
        final_loss = result.loss;
        let elapsed = started.elapsed().as_secs_f64();
        on_progress(&TrainingMetrics { optimizer_step: result.optimizer_step, training_loss: result.loss, validation_loss: None, gradient_norm: result.gradient_norm, learning_rate: result.learning_rate, tokens_processed: progress.tokens_processed, elapsed_seconds: elapsed, tokens_per_second: if elapsed > 0.0 { (progress.tokens_processed-initial_tokens) as f64/elapsed } else { 0.0 } });
        if checkpoint_interval > 0 && progress.optimizer_step % checkpoint_interval == 0 { on_checkpoint(model, optimizer, progress).map_err(TrainingRunError::Checkpoint)?; last_checkpoint=Some(progress.optimizer_step); }
    }
    if last_checkpoint != Some(progress.optimizer_step) { on_checkpoint(model, optimizer, progress).map_err(TrainingRunError::Checkpoint)?; }
    let elapsed=started.elapsed().as_secs_f64(); let tokens=progress.tokens_processed-initial_tokens;
    Ok(TrainingRunSummary { steps_completed:steps, tokens_processed:tokens, final_training_loss:final_loss, final_validation_loss:None, elapsed_seconds:elapsed, tokens_per_second:if elapsed>0.0 {tokens as f64/elapsed} else {0.0}, stopped_early:stopped })
}
