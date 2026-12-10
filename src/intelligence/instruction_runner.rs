//! Deterministic response-only supervised fine-tuning runner.
use super::{cross_entropy_with_masked_gradients, AdamW, DecoderModel, SupervisedCorpus, TrainingProgress};
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionRunConfig {
    pub max_steps: u64,
    pub checkpoint_interval: u64,
    pub validation_interval: u64,
}
impl InstructionRunConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_steps == 0 || self.max_steps > 100_000 {
            return Err("instruction training steps must be between 1 and 100,000".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct InstructionTrainingMetrics {
    pub optimizer_step: u64,
    pub training_loss: f32,
    pub validation_loss: Option<f32>,
    pub gradient_norm: f32,
    pub learning_rate: f32,
    pub tokens_processed: u64,
    pub elapsed_seconds: f64,
    pub tokens_per_second: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct InstructionRunSummary {
    pub steps_completed: u64,
    pub tokens_processed: u64,
    pub final_training_loss: f32,
    pub final_validation_loss: Option<f32>,
    pub elapsed_seconds: f64,
    pub stopped_early: bool,
}
fn validate_corpus(corpus: &SupervisedCorpus, context: usize) -> Result<(), String> {
    if corpus.sequences.is_empty() { return Err("instruction corpus is empty".into()); }
    for (index, sequence) in corpus.sequences.iter().enumerate() {
        if sequence.input_ids.is_empty()
            || sequence.input_ids.len() != sequence.target_ids.len()
            || sequence.target_ids.len() != sequence.loss_mask.len()
            || !sequence.loss_mask.iter().any(|enabled| *enabled) {
            return Err(format!("instruction example {} has invalid input/target/loss-mask alignment", index + 1));
        }
        if sequence.input_ids.len() > context {
            return Err(format!("instruction example {} exceeds model context", index + 1));
        }
    }
    Ok(())
}

/// Evaluate only response targets; prompt positions remain context, not labels.
pub fn evaluate_instruction_corpus(model: &DecoderModel, corpus: &SupervisedCorpus) -> Result<f32, String> {
    validate_corpus(corpus, model.config().context_length)?;
    let mut weighted_loss = 0.0_f64;
    let mut supervised_tokens = 0_u64;
    for sequence in &corpus.sequences {
        let logits = model.forward(&sequence.input_ids, 0)
            .map_err(|error| format!("instruction evaluation forward pass failed: {error}"))?;
        let (loss, _) = cross_entropy_with_masked_gradients(&logits, &sequence.target_ids, &sequence.loss_mask)
            .map_err(|error| format!("instruction evaluation loss failed: {error}"))?;
        let count = sequence.loss_mask.iter().filter(|enabled| **enabled).count() as u64;
        weighted_loss += f64::from(loss) * count as f64;
        supervised_tokens = supervised_tokens.checked_add(count)
            .ok_or_else(|| "instruction evaluation token count overflow".to_string())?;
    }
    if supervised_tokens == 0 { return Err("instruction evaluation contains no supervised response tokens".into()); }
    Ok((weighted_loss / supervised_tokens as f64) as f32)
}

/// Run a deterministic sequence-by-sequence SFT segment. Progress advances only
/// after a successful optimizer update. Checkpoint callbacks receive a coherent snapshot.
pub fn run_instruction_training<F, S, C>(
    model: &mut DecoderModel,
    optimizer: &mut AdamW,
    training: &SupervisedCorpus,
    validation: Option<&SupervisedCorpus>,
    progress: &mut TrainingProgress,
    config: &InstructionRunConfig,
    mut should_stop: S,
    mut on_checkpoint: C,
    mut on_progress: F,
) -> Result<InstructionRunSummary, String>
where
    F: FnMut(&InstructionTrainingMetrics),
    S: FnMut() -> bool,
    C: FnMut(&DecoderModel, &AdamW, &TrainingProgress) -> Result<(), String>,
{
    config.validate()?;
    validate_corpus(training, model.config().context_length)?;
    if let Some(validation) = validation { validate_corpus(validation, model.config().context_length)?; }
    if progress.optimizer_step != optimizer.state().step {
        return Err("instruction progress step does not match optimizer state".into());
    }
    let identity = format!("dragon-sft-v1;examples={};checkpoint_interval={};validation_interval={}",
        training.sequences.len(), config.checkpoint_interval, config.validation_interval);
    if progress.run_config_json.is_empty() { progress.run_config_json = identity; }
    else if progress.run_config_json != identity {
        return Err("instruction checkpoint configuration does not match this run".into());
    }

    let initial_tokens = progress.tokens_processed;
    let started = Instant::now();
    let mut steps_completed = 0_u64;
    let mut final_training_loss = f32::NAN;
    let mut final_validation_loss = None;
    let mut stopped_early = false;
    let mut last_checkpoint_step = None;

    while steps_completed < config.max_steps {
        if should_stop() { stopped_early = true; break; }
        let index = (progress.next_batch_index % training.sequences.len() as u64) as usize;
        let sequence = &training.sequences[index];
        let result = model.train_step_masked(&sequence.input_ids, &sequence.target_ids,
            &sequence.loss_mask, 0, optimizer)
            .map_err(|error| format!("instruction optimizer step failed: {error}"))?;
        steps_completed = steps_completed.checked_add(1)
            .ok_or_else(|| "instruction step count overflow".to_string())?;
        progress.optimizer_step = result.optimizer_step;
        progress.next_batch_index = progress.next_batch_index.checked_add(1)
            .ok_or_else(|| "instruction sequence cursor overflow".to_string())?;
        progress.tokens_processed = progress.tokens_processed.checked_add(sequence.input_ids.len() as u64)
            .ok_or_else(|| "instruction token count overflow".to_string())?;
        final_training_loss = result.loss;

        let validation_loss = if config.validation_interval > 0
            && progress.optimizer_step % config.validation_interval == 0 {
            match validation { Some(corpus) => Some(evaluate_instruction_corpus(model, corpus)?), None => None }
        } else { None };
        if validation_loss.is_some() { final_validation_loss = validation_loss; }
        let elapsed = started.elapsed().as_secs_f64();
        on_progress(&InstructionTrainingMetrics {
            optimizer_step: result.optimizer_step, training_loss: result.loss, validation_loss,
            gradient_norm: result.gradient_norm, learning_rate: result.learning_rate,
            tokens_processed: progress.tokens_processed, elapsed_seconds: elapsed,
            tokens_per_second: if elapsed > 0.0 {
                (progress.tokens_processed - initial_tokens) as f64 / elapsed
            } else { 0.0 },
        });
        if config.checkpoint_interval > 0 && progress.optimizer_step % config.checkpoint_interval == 0 {
            on_checkpoint(model, optimizer, progress)?;
            last_checkpoint_step = Some(progress.optimizer_step);
        }
    }
    if last_checkpoint_step != Some(progress.optimizer_step) { on_checkpoint(model, optimizer, progress)?; }
    let elapsed = started.elapsed().as_secs_f64();
    Ok(InstructionRunSummary {
        steps_completed, tokens_processed: progress.tokens_processed - initial_tokens,
        final_training_loss, final_validation_loss, elapsed_seconds: elapsed, stopped_early,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intelligence::{load_checkpoint, save_checkpoint, tokenizer_fingerprint, CheckpointMetadata, ModelConfig, SupervisedSequence, Tokenizer, TrainingConfig};
    fn corpus() -> SupervisedCorpus {
        SupervisedCorpus {
            sequences: vec![
                SupervisedSequence { source_id: "a".into(), input_ids: vec![1,2,3],
                    target_ids: vec![2,3,4], loss_mask: vec![false,true,true] },
                SupervisedSequence { source_id: "b".into(), input_ids: vec![2,3,4],
                    target_ids: vec![3,4,5], loss_mask: vec![false,true,true] },
            ],
            split_sha256: "a".repeat(64), examples: 2, response_tokens: 4, supervised_tokens: 4,
        }
    }
    fn model() -> DecoderModel {
        DecoderModel::new(ModelConfig { vocab_size: 256, context_length: 8, hidden_size: 8,
            num_layers: 1, num_attention_heads: 2, intermediate_size: 16 }, 17).unwrap()
    }
    #[test]
    fn response_only_runner_updates_and_checkpoints() {
        let mut model = model();
        let mut optimizer = AdamW::new(TrainingConfig { learning_rate: 1e-3,
            warmup_steps: 0, total_steps: 2, ..TrainingConfig::default() },
            model.parameter_count() as usize).unwrap();
        let mut progress = TrainingProgress { optimizer_step: 0, tokens_processed: 0,
            next_batch_index: 0, seed: 17, run_config_json: String::new() };
        let config = InstructionRunConfig { max_steps: 2, checkpoint_interval: 1, validation_interval: 1 };
        let validation = corpus();
        let mut checkpoints = 0;
        let summary = run_instruction_training(&mut model, &mut optimizer, &corpus(),
            Some(&validation), &mut progress, &config, || false,
            |_,_,_| { checkpoints += 1; Ok(()) },
            |metrics| assert!(metrics.training_loss.is_finite())).unwrap();
        assert_eq!(summary.steps_completed, 2);
        assert_eq!(progress.optimizer_step, 2);
        assert_eq!(optimizer.state().step, 2);
        assert_eq!(checkpoints, 2);
        assert!(summary.final_validation_loss.unwrap().is_finite());
    }
    #[test]
    fn interrupted_sft_resumes_identically_to_uninterrupted_training() {
        use std::{cell::Cell, fs};

        let training = corpus();
        let config = InstructionRunConfig {
            max_steps: 4,
            checkpoint_interval: 2,
            validation_interval: 0,
        };
        let optimizer_config = TrainingConfig {
            learning_rate: 1e-3,
            warmup_steps: 0,
            total_steps: 4,
            ..TrainingConfig::default()
        };
        let tokenizer = Tokenizer::train(["dragon supervised resume fixture"], 256, 2).unwrap();
        let metadata = CheckpointMetadata {
            tokenizer_sha256: tokenizer_fingerprint(&tokenizer).unwrap(),
            dataset_manifest_sha256: "d".repeat(64),
            code_revision: "test".into(),
            created_unix_seconds: 1,
        };
        let checkpoint_path = std::env::temp_dir()
            .join(format!("dragon-sft-resume-{}.ckpt", std::process::id()));

        let mut uninterrupted_model = model();
        let mut uninterrupted_optimizer =
            AdamW::new(optimizer_config.clone(), uninterrupted_model.parameter_count() as usize).unwrap();
        let mut uninterrupted_progress = TrainingProgress {
            optimizer_step: 0, tokens_processed: 0, next_batch_index: 0,
            seed: 17, run_config_json: String::new(),
        };
        run_instruction_training(
            &mut uninterrupted_model, &mut uninterrupted_optimizer, &training, None,
            &mut uninterrupted_progress, &config, || false, |_, _, _| Ok(()), |_| {},
        ).unwrap();

        let mut interrupted_model = model();
        let mut interrupted_optimizer =
            AdamW::new(optimizer_config, interrupted_model.parameter_count() as usize).unwrap();
        let mut interrupted_progress = TrainingProgress {
            optimizer_step: 0, tokens_processed: 0, next_batch_index: 0,
            seed: 17, run_config_json: String::new(),
        };
        let progress_reports = Cell::new(0_u64);
        let interrupted = run_instruction_training(
            &mut interrupted_model, &mut interrupted_optimizer, &training, None,
            &mut interrupted_progress, &config,
            || progress_reports.get() >= 2,
            |model, optimizer, progress| save_checkpoint(
                &checkpoint_path, model, optimizer, progress.clone(), metadata.clone(),
            ).map_err(|error| error.to_string()),
            |_| progress_reports.set(progress_reports.get() + 1),
        ).unwrap();
        assert!(interrupted.stopped_early);
        assert_eq!(interrupted_progress.optimizer_step, 2);
        assert_eq!(interrupted_progress.next_batch_index, 2);

        let restored = load_checkpoint(
            &checkpoint_path, &metadata.tokenizer_sha256, &metadata.dataset_manifest_sha256,
        ).unwrap();
        let mut resumed_model = restored.model;
        let mut resumed_optimizer = restored.optimizer;
        let mut resumed_progress = restored.progress;
        let continuation = InstructionRunConfig { max_steps: 2, ..config };
        run_instruction_training(
            &mut resumed_model, &mut resumed_optimizer, &training, None,
            &mut resumed_progress, &continuation, || false, |_, _, _| Ok(()), |_| {},
        ).unwrap();

        assert_eq!(
            resumed_model.checkpoint_parameters(),
            uninterrupted_model.checkpoint_parameters(),
        );
        assert_eq!(resumed_optimizer.state(), uninterrupted_optimizer.state());
        assert_eq!(resumed_progress, uninterrupted_progress);
        let _ = fs::remove_file(&checkpoint_path);
        let _ = fs::remove_file(checkpoint_path.with_file_name(
            format!("{}.bak", checkpoint_path.file_name().unwrap().to_string_lossy()),
        ));
    }

    #[test]
    fn response_only_runner_rejects_empty_supervision() {
        let mut model = model();
        let mut optimizer = AdamW::new(TrainingConfig::default(), model.parameter_count() as usize).unwrap();
        let mut progress = TrainingProgress { optimizer_step: 0, tokens_processed: 0,
            next_batch_index: 0, seed: 17, run_config_json: String::new() };
        let mut invalid = corpus();
        invalid.sequences[0].loss_mask = vec![false,false,false];
        let error = run_instruction_training(&mut model, &mut optimizer, &invalid, None,
            &mut progress, &InstructionRunConfig { max_steps: 1, checkpoint_interval: 1, validation_interval: 0 },
            || false, |_,_,_| Ok(()), |_| {}).unwrap_err();
        assert!(error.contains("invalid input/target/loss-mask"));
    }
}
