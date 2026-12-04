//! Main Body update-rollout planning.
//!
//! This module is deliberately transport-agnostic: it decides which connected
//! installations may receive a verified release, but does not send packages.
//! Peer transport must be authenticated before wiring it to this planner.
use std::collections::BTreeMap;
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeerUpdateState {
    Online,
    Offline,
    Downloading,
    Verified,
    Installing,
    Healthy,
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerUpdate {
    pub instance_id: Uuid,
    pub target: String,
    pub installed_version: String,
    pub state: PeerUpdateState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutRelease {
    pub version: String,
    pub target: String,
    pub package_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoordinatorError {
    NotMainBody,
    InvalidRelease,
    UnknownPeer,
    InvalidTransition,
}

#[derive(Clone, Debug)]
pub struct UpdateCoordinator {
    main_body: Uuid,
    release: Option<RolloutRelease>,
    peers: BTreeMap<Uuid, PeerUpdate>,
}

impl UpdateCoordinator {
    pub fn new(main_body: Uuid) -> Self {
        Self { main_body, release: None, peers: BTreeMap::new() }
    }

    /// Leadership changes do not discard the release plan or peer progress.
    pub fn assume_main_body(&mut self, instance: Uuid) {
        self.main_body = instance;
    }

    pub fn publish_verified_release(
        &mut self,
        caller: Uuid,
        release: RolloutRelease,
        signature_and_digest_verified: bool,
    ) -> Result<(), CoordinatorError> {
        if caller != self.main_body { return Err(CoordinatorError::NotMainBody); }
        if !signature_and_digest_verified
            || release.version.trim().is_empty()
            || release.target.trim().is_empty()
            || release.package_sha256.len() != 64
            || !release.package_sha256.chars().all(|c| c.is_ascii_hexdigit())
        {
            return Err(CoordinatorError::InvalidRelease);
        }
        self.release = Some(release);
        for peer in self.peers.values_mut() {
            peer.state = if peer.installed_version == self.release.as_ref().unwrap().version {
                PeerUpdateState::Healthy
            } else if peer.state == PeerUpdateState::Offline {
                PeerUpdateState::Offline
            } else {
                PeerUpdateState::Online
            };
        }
        Ok(())
    }

    pub fn report_peer(&mut self, caller: Uuid, peer: PeerUpdate) -> Result<(), CoordinatorError> {
        if caller != self.main_body { return Err(CoordinatorError::NotMainBody); }
        self.peers.insert(peer.instance_id, peer);
        Ok(())
    }

    /// Only online peers on the same platform target are eligible. Offline
    /// peers remain recorded and become eligible after reporting online.
    pub fn eligible_peers(&self) -> Vec<Uuid> {
        let Some(release) = &self.release else { return Vec::new(); };
        self.peers.values()
            .filter(|peer| peer.target == release.target
                && peer.installed_version != release.version
                && peer.state == PeerUpdateState::Online)
            .map(|peer| peer.instance_id)
            .collect()
    }

    pub fn record_state(
        &mut self, caller: Uuid, peer_id: Uuid, next: PeerUpdateState,
    ) -> Result<(), CoordinatorError> {
        if caller != self.main_body { return Err(CoordinatorError::NotMainBody); }
        let peer = self.peers.get_mut(&peer_id).ok_or(CoordinatorError::UnknownPeer)?;
        let allowed = matches!(
            (&peer.state, &next),
            (PeerUpdateState::Online, PeerUpdateState::Downloading)
                | (PeerUpdateState::Downloading, PeerUpdateState::Verified)
                | (PeerUpdateState::Downloading, PeerUpdateState::Failed(_))
                | (PeerUpdateState::Verified, PeerUpdateState::Installing)
                | (PeerUpdateState::Verified, PeerUpdateState::Failed(_))
                | (PeerUpdateState::Installing, PeerUpdateState::Healthy)
                | (PeerUpdateState::Installing, PeerUpdateState::Failed(_))
                | (PeerUpdateState::Failed(_), PeerUpdateState::Online)
                | (PeerUpdateState::Offline, PeerUpdateState::Online)
        );
        if !allowed { return Err(CoordinatorError::InvalidTransition); }
        peer.state = next;
        Ok(())
    }

    pub fn release(&self) -> Option<&RolloutRelease> { self.release.as_ref() }
    pub fn peers(&self) -> &BTreeMap<Uuid, PeerUpdate> { &self.peers }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release() -> RolloutRelease {
        RolloutRelease { version: "0.3.0".into(), target: "windows-x86_64".into(), package_sha256: "a".repeat(64) }
    }
    fn peer(id: Uuid, state: PeerUpdateState, target: &str) -> PeerUpdate {
        PeerUpdate { instance_id:id, target:target.into(), installed_version:"0.2.8".into(), state }
    }

    #[test]
    fn only_main_body_can_publish_verified_release() {
        let main=Uuid::new_v4(); let other=Uuid::new_v4();
        let mut c=UpdateCoordinator::new(main);
        assert_eq!(c.publish_verified_release(other,release(),true),Err(CoordinatorError::NotMainBody));
        assert_eq!(c.publish_verified_release(main,release(),false),Err(CoordinatorError::InvalidRelease));
        c.publish_verified_release(main,release(),true).unwrap();
    }

    #[test]
    fn rollout_targets_only_online_matching_platforms() {
        let main=Uuid::new_v4(); let online=Uuid::new_v4(); let offline=Uuid::new_v4(); let linux=Uuid::new_v4();
        let mut c=UpdateCoordinator::new(main);
        c.report_peer(main,peer(online,PeerUpdateState::Online,"windows-x86_64")).unwrap();
        c.report_peer(main,peer(offline,PeerUpdateState::Offline,"windows-x86_64")).unwrap();
        c.report_peer(main,peer(linux,PeerUpdateState::Online,"linux-x86_64")).unwrap();
        assert!(c.eligible_peers().is_empty());
        c.publish_verified_release(main,release(),true).unwrap();
        assert_eq!(c.eligible_peers(),vec![online]);
        c.record_state(main,offline,PeerUpdateState::Online).unwrap();
        assert!(c.eligible_peers().contains(&offline));
    }

    #[test]
    fn each_peer_must_verify_before_installing_and_report_health() {
        let main=Uuid::new_v4(); let id=Uuid::new_v4();
        let mut c=UpdateCoordinator::new(main);
        c.report_peer(main,peer(id,PeerUpdateState::Online,"windows-x86_64")).unwrap();
        c.publish_verified_release(main,release(),true).unwrap();
        assert_eq!(c.record_state(main,id,PeerUpdateState::Installing),Err(CoordinatorError::InvalidTransition));
        for state in [PeerUpdateState::Downloading,PeerUpdateState::Verified,PeerUpdateState::Installing,PeerUpdateState::Healthy] {
            c.record_state(main,id,state).unwrap();
        }
        assert_eq!(c.peers()[&id].state,PeerUpdateState::Healthy);
    }

    #[test]
    fn new_main_body_inherits_release_and_peer_progress() {
        let main=Uuid::new_v4(); let successor=Uuid::new_v4(); let id=Uuid::new_v4();
        let mut c=UpdateCoordinator::new(main);
        c.report_peer(main,peer(id,PeerUpdateState::Online,"windows-x86_64")).unwrap();
        c.publish_verified_release(main,release(),true).unwrap();
        c.assume_main_body(successor);
        assert_eq!(c.release(),Some(&release()));
        assert_eq!(c.eligible_peers(),vec![id]);
        assert_eq!(c.record_state(main,id,PeerUpdateState::Downloading),Err(CoordinatorError::NotMainBody));
    }
}
