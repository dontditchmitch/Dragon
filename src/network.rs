use crate::core::Identity;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{net::{SocketAddr, UdpSocket}, sync::{Arc, Mutex}, thread, time::{Duration, Instant}};
use uuid::Uuid;

const DISCOVERY_PORT: u16 = 45872;
const BEACON_INTERVAL: Duration = Duration::from_secs(3);
const PEER_TIMEOUT: Duration = Duration::from_secs(12);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role { MainBody, Member, Standalone }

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
struct Beacon { protocol: u32, dragon_id: Uuid, instance_id: Uuid, hostname: String }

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
        Self { role: Role::Standalone, leader_instance: identity.instance_id.to_string(),
            connected_instances: 1, peers: Arc::new(Mutex::new(Vec::new())),
            discovery_status: Arc::new(Mutex::new("Starting local discovery…".into())) }
    }

    pub fn start_discovery(&self, identity: Identity) -> Result<()> {
        let socket = UdpSocket::bind(("0.0.0.0", DISCOVERY_PORT))
            .with_context(|| format!("bind Dragon discovery UDP port {DISCOVERY_PORT}; another Dragon instance may already be running on this computer"))?;
        socket.set_broadcast(true)?;
        socket.set_nonblocking(true)?;
        let sender = socket.try_clone()?;
        let peers = Arc::clone(&self.peers);
        let status = Arc::clone(&self.discovery_status);
        thread::Builder::new().name("dragon-discovery".into()).spawn(move || {
            let mut buf = [0u8; 2048];
            let mut last_beacon = Instant::now() - BEACON_INTERVAL;
            loop {
                if last_beacon.elapsed() >= BEACON_INTERVAL {
                    let beacon = Beacon { protocol: 1, dragon_id: identity.dragon_id,
                        instance_id: identity.instance_id, hostname: identity.hostname.clone() };
                    if let Ok(bytes) = serde_json::to_vec(&beacon) {
                        let _ = sender.send_to(&bytes, ("255.255.255.255", DISCOVERY_PORT));
                    }
                    last_beacon = Instant::now();
                }
                match socket.recv_from(&mut buf) {
                    Ok((len, addr)) => Self::accept_beacon(&buf[..len], addr, &identity, &peers),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {},
                    Err(e) => { if let Ok(mut s) = status.lock() { *s = format!("Discovery receive error: {e}"); } }
                }
                if let Ok(mut list) = peers.lock() {
                    let now = chrono::Utc::now().timestamp();
                    list.retain(|p| now - p.last_seen_unix <= PEER_TIMEOUT.as_secs() as i64);
                }
                thread::sleep(Duration::from_millis(100));
            }
        }).context("start discovery worker")?;
        if let Ok(mut s) = self.discovery_status.lock() {
            *s = format!("Broadcast discovery active on UDP {DISCOVERY_PORT}");
        }
        Ok(())
    }

    fn accept_beacon(bytes: &[u8], addr: SocketAddr, identity: &Identity, peers: &Arc<Mutex<Vec<PeerInfo>>>) {
        let Ok(b) = serde_json::from_slice::<Beacon>(bytes) else { return; };
        if b.protocol != 1 || b.dragon_id != identity.dragon_id || b.instance_id == identity.instance_id { return; }
        let now = chrono::Utc::now().timestamp();
        if let Ok(mut list) = peers.lock() {
            let peer = PeerInfo { dragon_id: b.dragon_id, instance_id: b.instance_id,
                hostname: b.hostname, address: addr.to_string(), protocol: b.protocol, last_seen_unix: now };
            if let Some(old) = list.iter_mut().find(|p| p.instance_id == peer.instance_id) { *old = peer; }
            else { list.push(peer); }
        }
    }
    pub fn peers(&self) -> Vec<PeerInfo> { self.peers.lock().map(|p| p.clone()).unwrap_or_default() }
    pub fn discovery_status(&self) -> String { self.discovery_status.lock().map(|s| s.clone()).unwrap_or_else(|_| "Status unavailable".into()) }
    pub fn refresh_count(&mut self) { self.connected_instances = 1 + self.peers().len(); }
}
