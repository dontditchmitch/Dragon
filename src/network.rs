use crate::core::Identity;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    net::{SocketAddr, UdpSocket},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};
use uuid::Uuid;

const DISCOVERY_PORT: u16 = 45872;
const BEACON_INTERVAL: Duration = Duration::from_secs(3);
const PEER_TIMEOUT: Duration = Duration::from_secs(12);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role {
    MainBody,
    Member,
    Standalone,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerInfo {
    pub dragon_id: Uuid,
    pub instance_id: Uuid,
    pub hostname: String,
    pub address: String,
    pub protocol: u32,
    pub last_seen_unix: i64,
}

#[derive(Serialize, Deserialize)]
struct Beacon {
    protocol: u32,
    dragon_id: Uuid,
    instance_id: Uuid,
    hostname: String,
}

impl Beacon {
    fn decode(bytes: &[u8], expected_dragon: Uuid, own_instance: Uuid) -> Option<Self> {
        let beacon = serde_json::from_slice::<Self>(bytes).ok()?;
        if beacon.protocol != 1
            || beacon.dragon_id != expected_dragon
            || beacon.instance_id == own_instance
            || beacon.hostname.trim().is_empty()
            || beacon.hostname.len() > 255
        {
            return None;
        }
        Some(beacon)
    }
}

#[derive(Clone)]
pub struct NodeState {
    pub role: Role,
    pub leader_instance: String,
    pub connected_instances: usize,
    peers: Arc<Mutex<Vec<PeerInfo>>>,
    discovery_status: Arc<Mutex<String>>,
}

impl NodeState {
    pub fn standalone_main(identity: Identity) -> Self {
        Self {
            role: Role::Standalone,
            leader_instance: identity.instance_id.to_string(),
            connected_instances: 1,
            peers: Arc::new(Mutex::new(Vec::new())),
            discovery_status: Arc::new(Mutex::new("Starting local discovery…".into())),
        }
    }

    pub fn start_discovery(&self, identity: Identity) -> Result<()> {
        let socket = UdpSocket::bind(("0.0.0.0", DISCOVERY_PORT)).map_err(|error| {
            // Without this the Network page would say "Starting local discovery…" forever.
            if let Ok(mut current) = self.discovery_status.lock() {
                *current = format!("Local discovery unavailable: {error}");
            }
            anyhow::Error::new(error).context(format!(
                "bind Dragon discovery UDP port {DISCOVERY_PORT}; another Dragon instance may already be running on this computer"
            ))
        })?;
        socket.set_broadcast(true)?;
        socket.set_nonblocking(true)?;
        let sender = socket.try_clone()?;
        let peers = Arc::clone(&self.peers);
        let status = Arc::clone(&self.discovery_status);

        thread::Builder::new()
            .name("dragon-discovery".into())
            .spawn(move || {
                let mut buf = [0u8; 2048];
                let mut last_beacon = Instant::now() - BEACON_INTERVAL;
                loop {
                    if last_beacon.elapsed() >= BEACON_INTERVAL {
                        let beacon = Beacon {
                            protocol: 1,
                            dragon_id: identity.dragon_id,
                            instance_id: identity.instance_id,
                            hostname: identity.hostname.clone(),
                        };
                        match serde_json::to_vec(&beacon)
                            .map_err(anyhow::Error::from)
                            .and_then(|bytes| {
                                sender
                                    .send_to(&bytes, ("255.255.255.255", DISCOVERY_PORT))
                                    .map(|_| ())
                                    .map_err(anyhow::Error::from)
                            }) {
                            Ok(()) => {
                                if let Ok(mut current) = status.lock() {
                                    *current = format!(
                                        "Broadcast discovery active on UDP {DISCOVERY_PORT}; beacon sent"
                                    );
                                }
                            }
                            Err(error) => {
                                if let Ok(mut current) = status.lock() {
                                    *current = format!("Discovery beacon send failed: {error}");
                                }
                            }
                        }
                        last_beacon = Instant::now();
                    }

                    // Drain queued datagrams, but cap work per pass. A continuously
                    // replenished socket queue must not starve beacon scheduling or
                    // stale-peer expiry.
                    const MAX_DATAGRAMS_PER_PASS: usize = 128;
                    for _ in 0..MAX_DATAGRAMS_PER_PASS {
                        match socket.recv_from(&mut buf) {
                            Ok((len, addr)) => {
                                Self::accept_beacon(&buf[..len], addr, &identity, &peers)
                            }
                            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                            Err(error) => {
                                if let Ok(mut current) = status.lock() {
                                    *current = format!("Discovery receive error: {error}");
                                }
                                break;
                            }
                        }
                    }

                    if let Ok(mut list) = peers.lock() {
                        let now = chrono::Utc::now().timestamp();
                        list.retain(|peer| {
                            now.saturating_sub(peer.last_seen_unix)
                                <= PEER_TIMEOUT.as_secs() as i64
                        });
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            })
            .context("start discovery worker")?;

        if let Ok(mut current) = self.discovery_status.lock() {
            *current = format!("Broadcast discovery active on UDP {DISCOVERY_PORT}");
        }
        Ok(())
    }

    fn accept_beacon(
        bytes: &[u8],
        addr: SocketAddr,
        identity: &Identity,
        peers: &Arc<Mutex<Vec<PeerInfo>>>,
    ) {
        let Some(beacon) = Beacon::decode(bytes, identity.dragon_id, identity.instance_id) else {
            return;
        };
        let now = chrono::Utc::now().timestamp();
        if let Ok(mut list) = peers.lock() {
            let peer = PeerInfo {
                dragon_id: beacon.dragon_id,
                instance_id: beacon.instance_id,
                hostname: beacon.hostname,
                address: addr.to_string(),
                protocol: beacon.protocol,
                last_seen_unix: now,
            };
            if let Some(old) = list
                .iter_mut()
                .find(|old| old.instance_id == peer.instance_id)
            {
                *old = peer;
            } else {
                list.push(peer);
            }
        }
    }

    pub fn peers(&self) -> Vec<PeerInfo> {
        self.peers.lock().map(|peers| peers.clone()).unwrap_or_default()
    }

    pub fn discovery_status(&self) -> String {
        self.discovery_status
            .lock()
            .map(|status| status.clone())
            .unwrap_or_else(|_| "Status unavailable".into())
    }

    pub fn refresh_count(&mut self) {
        self.connected_instances = 1 + self.peers().len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_beacon() {
        assert!(Beacon::decode(b"not json", Uuid::new_v4(), Uuid::new_v4()).is_none());
    }

    #[test]
    fn rejects_wrong_dragon_identity() {
        let expected = Uuid::new_v4();
        let beacon = Beacon {
            protocol: 1,
            dragon_id: Uuid::new_v4(),
            instance_id: Uuid::new_v4(),
            hostname: "peer".into(),
        };
        let bytes = serde_json::to_vec(&beacon).unwrap();
        assert!(Beacon::decode(&bytes, expected, Uuid::new_v4()).is_none());
    }

    #[test]
    fn rejects_self_and_unsupported_protocol() {
        let dragon = Uuid::new_v4();
        let own_instance = Uuid::new_v4();
        let self_beacon = Beacon {
            protocol: 1,
            dragon_id: dragon,
            instance_id: own_instance,
            hostname: "self".into(),
        };
        assert!(Beacon::decode(
            &serde_json::to_vec(&self_beacon).unwrap(),
            dragon,
            own_instance
        )
        .is_none());

        let future_protocol = Beacon {
            protocol: 99,
            dragon_id: dragon,
            instance_id: Uuid::new_v4(),
            hostname: "peer".into(),
        };
        assert!(Beacon::decode(
            &serde_json::to_vec(&future_protocol).unwrap(),
            dragon,
            own_instance
        )
        .is_none());
    }

    #[test]
    fn accepts_valid_peer_beacon() {
        let dragon = Uuid::new_v4();
        let own_instance = Uuid::new_v4();
        let peer_instance = Uuid::new_v4();
        let beacon = Beacon {
            protocol: 1,
            dragon_id: dragon,
            instance_id: peer_instance,
            hostname: "peer-host".into(),
        };
        let bytes = serde_json::to_vec(&beacon).unwrap();
        let decoded = Beacon::decode(&bytes, dragon, own_instance).unwrap();
        assert_eq!(decoded.instance_id, peer_instance);
    }
}
