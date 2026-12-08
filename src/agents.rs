//! Manager and SubManager agents.
//!
//! The SubManager reads text samples, applies the personality profile and the
//! emotion/state map, and reports back. It runs on its own thread and talks to
//! exactly one party: the [`Manager`], over a private channel pair. It is given
//! no database, file, model or network handle, so by construction it can only
//! return data.
//!
//! The SubManager may *propose* a shift of the model (a request for an
//! evaluated fine-tuning run that emphasises a style). It can never change
//! weights itself: proposals are stored as `pending`, need the user's explicit
//! approval, and any real change must still go through the training,
//! evaluation, promotion and rollback path. Sustained negative states
//! (frustrated, worried, low) never produce a proposal to train toward them.
use crate::{
    memory::{Database, PersonalityRow},
    personality::{derive_from_texts, read_states, read_training_sample, StateReading, TraitKind},
};
use anyhow::{anyhow, Result};
use std::{
    path::Path,
    sync::mpsc::{self, Receiver, Sender},
    thread::{self, JoinHandle},
    time::Duration,
};

/// Samples needed before any proposal can be made.
pub const MIN_SAMPLES_FOR_PROPOSAL: usize = 20;
/// Default share of samples showing a state before it counts as sustained.
pub const DEFAULT_PROPOSAL_SHARE: f32 = 0.4;
/// Share required when the profile contains a cautious or steady trait.
pub const CAUTIOUS_PROPOSAL_SHARE: f32 = 0.6;
/// Days before the same state can produce another proposal.
pub const PROPOSAL_COOLDOWN_DAYS: i64 = 7;
const REVIEW_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, PartialEq)]
pub struct WeightShiftProposal {
    pub state: &'static str,
    pub share: f32,
    pub sample_count: usize,
    pub rationale: String,
}

/// Everything the SubManager reports for one batch of samples.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Review {
    pub traits: Vec<(TraitKind, String)>,
    pub readings: Vec<StateReading>,
    pub proposals: Vec<WeightShiftProposal>,
    pub notes: Vec<String>,
}

enum ToSub {
    Review(Vec<String>),
    Shutdown,
}

/// The SubManager's reasoning. Pure: no I/O, no handles to anything.
pub struct SubManager {
    profile: Vec<PersonalityRow>,
}

impl SubManager {
    pub fn new(profile: Vec<PersonalityRow>) -> Self {
        Self { profile }
    }

    /// A profile that asks for caution makes the SubManager harder to move.
    pub fn proposal_share(&self) -> f32 {
        let cautious = self.profile.iter().filter(|row| row.enabled).any(|row| {
            let text = row.text.to_lowercase();
            text.contains("cautious") || text.contains("steady")
        });
        if cautious { CAUTIOUS_PROPOSAL_SHARE } else { DEFAULT_PROPOSAL_SHARE }
    }

    pub fn review(&self, samples: &[String]) -> Review {
        let readings = read_states(samples);
        let threshold = self.proposal_share();
        let mut proposals = Vec::new();
        let mut notes = Vec::new();
        for reading in &readings {
            if reading.sample_count < MIN_SAMPLES_FOR_PROPOSAL || reading.share < threshold {
                continue;
            }
            let percent = (reading.share * 100.0).round();
            if reading.valence < 0 {
                notes.push(format!(
                    "Sustained '{}' in {percent}% of {} samples. No weight change proposed: Dragon does not train toward negative states.",
                    reading.name, reading.sample_count
                ));
            } else {
                proposals.push(WeightShiftProposal {
                    state: reading.name,
                    share: reading.share,
                    sample_count: reading.sample_count,
                    rationale: format!(
                        "'{}' appeared in {percent}% of {} samples. Proposes an evaluated fine-tuning run that favours a matching style. Nothing changes unless you approve and the run passes evaluation.",
                        reading.name, reading.sample_count
                    ),
                });
            }
        }
        Review { traits: derive_from_texts(samples), readings, proposals, notes }
    }

    fn serve(self, requests: Receiver<ToSub>, replies: Sender<Review>) {
        while let Ok(message) = requests.recv() {
            match message {
                ToSub::Review(samples) => {
                    if replies.send(self.review(&samples)).is_err() {
                        break;
                    }
                }
                ToSub::Shutdown => break,
            }
        }
    }
}

/// The Manager owns the only link to a running SubManager.
pub struct Manager {
    to_sub: Sender<ToSub>,
    from_sub: Receiver<Review>,
    worker: Option<JoinHandle<()>>,
}

impl Manager {
    pub fn start(profile: Vec<PersonalityRow>) -> Result<Self> {
        let (to_sub, requests) = mpsc::channel();
        let (replies, from_sub) = mpsc::channel();
        let sub = SubManager::new(profile);
        let worker = thread::Builder::new()
            .name("dragon-submanager".into())
            .spawn(move || sub.serve(requests, replies))
            .map_err(|error| anyhow!("could not start the submanager: {error}"))?;
        Ok(Self { to_sub, from_sub, worker: Some(worker) })
    }

    pub fn review(&self, samples: Vec<String>) -> Result<Review> {
        self.to_sub
            .send(ToSub::Review(samples))
            .map_err(|_| anyhow!("the submanager is not running"))?;
        self.from_sub
            .recv_timeout(REVIEW_TIMEOUT)
            .map_err(|error| anyhow!("the submanager did not answer: {error}"))
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        let _ = self.to_sub.send(ToSub::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// What a refresh found, for display.
#[derive(Clone, Debug, Default)]
pub struct RefreshSummary {
    pub derived_traits: usize,
    pub proposals_added: usize,
    pub readings: Vec<StateReading>,
    pub notes: Vec<String>,
}

/// Run the Manager/SubManager review over the user's memories (and the training
/// text in `dataset_dir`, if present), store the derived traits and any new
/// proposals, and return a summary.
pub fn refresh_via_submanager(database: &Database, dataset_dir: Option<&Path>) -> Result<RefreshSummary> {
    let profile = database.list_personality_traits()?;
    let manager = Manager::start(profile)?;
    let mut summary = RefreshSummary::default();

    let mut memory_samples = database.recent_user_messages(200)?;
    memory_samples.extend(database.recent_memory_texts(200)?);
    let sources: Vec<(&str, Vec<String>)> = {
        let mut list = vec![("memory", memory_samples)];
        if let Some(dir) = dataset_dir {
            if dir.join("train.txt").is_file() {
                list.push(("training", read_training_sample(dir)));
            }
        }
        list
    };

    for (source, samples) in sources {
        let review = manager.review(samples)?;
        let wanted: Vec<(String, String)> = review
            .traits
            .iter()
            .map(|(kind, text)| (kind.as_str().to_string(), text.clone()))
            .collect();
        database.sync_derived_personality(source, &wanted)?;
        summary.derived_traits += wanted.len();
        for proposal in &review.proposals {
            if database.add_weight_proposal(
                proposal.state,
                proposal.share,
                proposal.sample_count,
                &proposal.rationale,
                PROPOSAL_COOLDOWN_DAYS,
            )? {
                summary.proposals_added += 1;
            }
        }
        summary.notes.extend(review.notes.iter().map(|note| format!("{source}: {note}")));
        if source == "memory" {
            summary.readings = review.readings;
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(text: &str) -> PersonalityRow {
        PersonalityRow {
            id: text.into(),
            kind: "trait".into(),
            text: text.into(),
            source: "submitted".into(),
            source_ref: String::new(),
            enabled: true,
        }
    }

    fn samples(text: &str, count: usize) -> Vec<String> {
        (0..count).map(|_| text.to_string()).collect()
    }

    #[test]
    fn sustained_positive_state_yields_a_proposal() {
        let review = SubManager::new(Vec::new()).review(&samples("this is awesome", 25));
        assert_eq!(review.proposals.len(), 1);
        assert_eq!(review.proposals[0].state, "enthusiastic");
    }

    #[test]
    fn too_few_samples_never_propose() {
        assert!(SubManager::new(Vec::new()).review(&samples("this is awesome", 5)).proposals.is_empty());
    }

    #[test]
    fn negative_states_never_become_proposals() {
        let review = SubManager::new(Vec::new()).review(&samples("this is broken and useless", 30));
        assert!(review.proposals.is_empty());
        assert!(review.notes.iter().any(|note| note.contains("frustrated")));
    }

    #[test]
    fn a_cautious_profile_raises_the_bar() {
        let mixed: Vec<String> = samples("this is awesome", 12).into_iter().chain(samples("plain text", 13)).collect();
        assert_eq!(SubManager::new(Vec::new()).review(&mixed).proposals.len(), 1);
        assert!(SubManager::new(vec![row("cautious and steady")]).review(&mixed).proposals.is_empty());
    }

    #[test]
    fn manager_talks_to_the_submanager_over_its_channel() {
        let manager = Manager::start(Vec::new()).unwrap();
        let review = manager.review(samples("this is awesome", 25)).unwrap();
        assert_eq!(review.proposals.len(), 1);
        drop(manager);
    }

    #[test]
    fn proposals_are_stored_pending_rate_limited_and_decidable_once() {
        let database = crate::memory::open_temp_database();
        let conversation = database.create_conversation("t").unwrap();
        let origin = uuid::Uuid::new_v4();
        for _ in 0..25 {
            database.add_message(conversation, origin, "user", "this is awesome").unwrap();
        }
        let first = refresh_via_submanager(&database, None).unwrap();
        assert_eq!(first.proposals_added, 1);
        // The same state cannot be proposed again while one is pending or cooling down.
        assert_eq!(refresh_via_submanager(&database, None).unwrap().proposals_added, 0);
        let proposals = database.list_weight_proposals().unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].status, "pending");
        assert!(database.decide_weight_proposal(&proposals[0].id, true).unwrap());
        assert!(!database.decide_weight_proposal(&proposals[0].id, false).unwrap());
        assert_eq!(database.list_weight_proposals().unwrap()[0].status, "approved");
    }
}
