//! Local cryptographic identity and explicit trust registry.
//! This module does not open network sessions; it provides the primitives that
//! a future authenticated transport must call before accepting a peer.
use anyhow::{bail, Context, Result};
use curve25519_dalek::montgomery::MontgomeryPoint;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerIdentity {
    pub dragon_id: Uuid,
    pub instance_id: Uuid,
    pub hostname: String,
    /// Hex-encoded 32-byte Ed25519 public key.
    pub public_key: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrustedPeer {
    pub identity: PeerIdentity,
    pub approved_at: String,
}

#[derive(Default, Serialize, Deserialize)]
struct TrustDocument {
    version: u32,
    peers: BTreeMap<Uuid, TrustedPeer>,
}

/// Stable, length-delimited inputs used to bind peer signatures to a handshake.
pub struct SessionContext<'a> {
    pub protocol_version: u16,
    pub dragon_id: Uuid,
    pub initiator_instance: Uuid,
    pub responder_instance: Uuid,
    pub initiator_public_key: &'a [u8; 32],
    pub responder_public_key: &'a [u8; 32],
    pub capabilities: &'a [String],
    pub handshake_hash: &'a [u8],
}

/// Construct the canonical context shared by both handshake participants.
pub fn canonical_session_context(input: &SessionContext<'_>) -> Result<Vec<u8>> {
    if input.protocol_version == 0 { bail!("peer protocol version must be nonzero"); }
    if input.initiator_instance == input.responder_instance {
        bail!("peer session cannot use the same installation on both sides");
    }
    if input.handshake_hash.len() != 32 { bail!("Noise handshake hash must be exactly 32 bytes"); }
    if input.capabilities.len() > 64 { bail!("peer session has too many negotiated capabilities"); }
    let mut capabilities = input.capabilities.to_vec();
    if capabilities.iter().any(|cap| cap.is_empty() || cap.len() > 64 || !cap.is_ascii()) {
        bail!("peer capability names must be nonempty ASCII strings of at most 64 bytes");
    }
    capabilities.sort_unstable();
    if capabilities.windows(2).any(|pair| pair[0] == pair[1]) {
        bail!("peer session contains duplicate capabilities");
    }
    let mut out = Vec::with_capacity(160 + capabilities.iter().map(String::len).sum::<usize>());
    out.extend_from_slice(b"dragon-peer-auth-v1");
    out.extend_from_slice(&input.protocol_version.to_be_bytes());
    // This release supports one suite; bind its exact identifier to prevent downgrade ambiguity.
    let suite = b"Noise_XX_25519_ChaChaPoly_BLAKE2s";
    out.extend_from_slice(&(suite.len() as u16).to_be_bytes());
    out.extend_from_slice(suite);
    out.extend_from_slice(input.dragon_id.as_bytes());
    out.extend_from_slice(input.initiator_instance.as_bytes());
    out.extend_from_slice(input.responder_instance.as_bytes());
    out.extend_from_slice(input.initiator_public_key);
    out.extend_from_slice(input.responder_public_key);
    out.extend_from_slice(&(capabilities.len() as u16).to_be_bytes());
    for capability in capabilities {
        out.extend_from_slice(&(capability.len() as u16).to_be_bytes());
        out.extend_from_slice(capability.as_bytes());
    }
    out.extend_from_slice(&(input.handshake_hash.len() as u16).to_be_bytes());
    out.extend_from_slice(input.handshake_hash);
    Ok(out)
}

/// Role labels prevent a valid peer-authentication signature from being reflected
/// into the opposite side of the same handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerSessionRole {
    Initiator,
    Responder,
}

impl PeerSessionRole {
    fn domain(self) -> &'static [u8] {
        match self {
            Self::Initiator => b"dragon-peer-auth-v1/initiator",
            Self::Responder => b"dragon-peer-auth-v1/responder",
        }
    }
}

pub struct PeerSecurity {
    dragon_id: Uuid,
    instance_id: Uuid,
    signing_key: SigningKey,
    noise_static_private: [u8; 32],
    noise_static_public: [u8; 32],
    trust_path: PathBuf,
    trust_lock_path: PathBuf,
}

impl PeerSecurity {
    /// Load or create the installation key. The private key is stored separately
    /// from the shareable identity and must never be copied to another installation.
    pub fn load_or_create(config_dir: &Path, dragon_id: Uuid, instance_id: Uuid) -> Result<Self> {
        fs::create_dir_all(config_dir)?;
        let key_path = config_dir.join("peer-identity.key");
        let mut key_options = OpenOptions::new();
        key_options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            key_options.mode(0o600);
        }
        let signing_key = match key_options.open(&key_path) {
            Ok(mut file) => {
                // Generate the full Ed25519 seed directly from the operating
                // system CSPRNG. UUIDs have fixed version/variant bits and are not
                // appropriate as a substitute for a 32-byte cryptographic seed.
                let mut bytes = [0u8; 32];
                let written = (|| -> Result<()> {
                    getrandom::getrandom(&mut bytes)
                        .map_err(|error| anyhow::anyhow!("obtain cryptographically secure peer identity key material: {error}"))?;
                    file.write_all(hex::encode(bytes).as_bytes())?;
                    file.sync_all()?;
                    Ok(())
                })();
                if let Err(error) = written {
                    // Never leave an empty or truncated key behind (for example after
                    // a full disk): every later start would then fail on it. Close the
                    // handle first so Windows allows the removal.
                    drop(file);
                    let _ = fs::remove_file(&key_path);
                    return Err(error).context("write new private peer key");
                }
                SigningKey::from_bytes(&bytes)
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                // Another Dragon process may have created the key concurrently.
                // Read the winner's complete key rather than failing or overwriting it.
                let metadata = fs::symlink_metadata(&key_path)
                    .with_context(|| format!("inspect private peer key {}", key_path.display()))?;
                if !metadata.file_type().is_file() || metadata.len() > 128 {
                    bail!("private peer key must be a regular file no larger than 128 bytes");
                }
                // The process that won create_new may still be writing its seed.
                // Retry only incomplete reads for a bounded interval; never replace
                // the key and never accept malformed completed content.
                let mut complete_key = None;
                for attempt in 0..80 {
                    let raw = fs::read_to_string(&key_path)
                        .with_context(|| format!("read private peer key {}", key_path.display()))?;
                    let trimmed = raw.trim();
                    if trimmed.len() == 64 {
                        let decoded = hex::decode(trimmed)
                            .context("peer private key is not valid hex")?;
                        let bytes: [u8; 32] = decoded.try_into()
                            .map_err(|_| anyhow::anyhow!("peer private key must contain exactly 32 bytes"))?;
                        complete_key = Some(bytes);
                        break;
                    }
                    if !trimmed.is_empty() && attempt == 79 {
                        bail!("concurrently created private peer key remained incomplete");
                    }
                    if attempt < 79 {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                }
                let bytes = complete_key.context("concurrently created private peer key was not completed within 2 seconds")?;
                SigningKey::from_bytes(&bytes)
            }
            Err(error) => return Err(error).with_context(|| format!("create private peer key {}", key_path.display())),
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600))
                .with_context(|| format!("restrict private peer key permissions {}", key_path.display()))?;
        }
        let (noise_static_private, noise_static_public) = load_or_create_noise_static_key(config_dir)?;
        Ok(Self {
            dragon_id,
            instance_id,
            signing_key,
            noise_static_private,
            noise_static_public,
            trust_path: config_dir.join("trusted-peers.toml"),
            trust_lock_path: config_dir.join("trusted-peers.lock"),
        })
    }

    pub fn noise_static_public_key(&self) -> [u8; 32] { self.noise_static_public }
    pub(crate) fn noise_static_private_key(&self) -> &[u8; 32] { &self.noise_static_private }

    pub fn public_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    pub fn fingerprint(&self) -> String {
        let digest = sha2::Sha256::digest(self.signing_key.verifying_key().as_bytes());
        hex::encode(&digest[..8])
    }

    /// Sign a canonical handshake context with a role-separated domain.
    /// The caller must include the protocol version, both installation identities,
    /// both pinned Ed25519 keys, negotiated capabilities, and the final Noise
    /// handshake hash in `context`.
    pub fn sign_session_context(&self, role: PeerSessionRole, context: &[u8]) -> Vec<u8> {
        self.signing_key.sign(&session_signature_message(role, context)).to_bytes().to_vec()
    }

    /// Verify a role-separated session-context signature against the already
    /// pinned Ed25519 identity key. This alone does not approve or authorize a peer.
    pub fn verify_session_context(
        public_key_hex: &str,
        role: PeerSessionRole,
        context: &[u8],
        signature: &[u8],
    ) -> Result<()> {
        let key_bytes = hex::decode(public_key_hex).context("peer public key is not valid hex")?;
        let key_bytes: [u8; 32] = key_bytes.try_into()
            .map_err(|_| anyhow::anyhow!("peer public key must contain exactly 32 bytes"))?;
        let key = VerifyingKey::from_bytes(&key_bytes).context("invalid Ed25519 public key")?;
        let signature = Signature::from_slice(signature).context("invalid Ed25519 signature encoding")?;
        key.verify(&session_signature_message(role, context), &signature)
            .context("peer session-context signature verification failed")?;
        Ok(())
    }

    pub fn sign_challenge(&self, challenge: &[u8]) -> Vec<u8> {
        self.signing_key.sign(challenge).to_bytes().to_vec()
    }

    pub fn verify_challenge(public_key_hex: &str, challenge: &[u8], signature: &[u8]) -> Result<()> {
        let key_bytes = hex::decode(public_key_hex).context("peer public key is not valid hex")?;
        let key_bytes: [u8; 32] = key_bytes.try_into()
            .map_err(|_| anyhow::anyhow!("peer public key must contain exactly 32 bytes"))?;
        let key = VerifyingKey::from_bytes(&key_bytes).context("invalid Ed25519 public key")?;
        let signature = Signature::from_slice(signature).context("invalid Ed25519 signature encoding")?;
        key.verify(challenge, &signature).context("peer challenge signature verification failed")?;
        Ok(())
    }

    /// Approve a peer only after the user has independently confirmed its identity
    /// and fingerprint. Discovery alone must never call this method.
    pub fn approve_peer(&self, identity: PeerIdentity, user_confirmed_fingerprint: &str) -> Result<()> {
        // Serialize the entire read-modify-write transaction across processes.
        let _registry_lock = self.lock_trust_registry()?;
        if identity.dragon_id != self.dragon_id {
            bail!("cannot pair a peer belonging to a different Dragon identity");
        }
        if identity.instance_id == self.instance_id {
            bail!("cannot pair this installation with itself");
        }
        let key_bytes = hex::decode(&identity.public_key).context("peer public key is not valid hex")?;
        let key_bytes: [u8; 32] = key_bytes.try_into()
            .map_err(|_| anyhow::anyhow!("peer public key must contain exactly 32 bytes"))?;
        let key = VerifyingKey::from_bytes(&key_bytes).context("invalid peer Ed25519 public key")?;
        let fingerprint = hex::encode(&sha2::Sha256::digest(key.as_bytes())[..8]);
        if !fingerprint.eq_ignore_ascii_case(user_confirmed_fingerprint.trim()) {
            bail!("peer fingerprint does not match the fingerprint explicitly confirmed by the user");
        }
        let mut doc = self.load_trust()?;
        doc.version = 1;
        if let Some(existing) = doc.peers.get(&identity.instance_id) {
            if !existing.identity.public_key.eq_ignore_ascii_case(&identity.public_key) {
                bail!("this installation ID is already pinned to a different public key; explicit key replacement is required");
            }
        }
        doc.peers.insert(identity.instance_id, TrustedPeer {
            identity,
            approved_at: chrono::Utc::now().to_rfc3339(),
        });
        self.save_trust(&doc)
    }

    pub fn revoke_peer(&self, instance_id: Uuid) -> Result<bool> {
        // Keep concurrent approvals/revocations from overwriting each other's updates.
        let _registry_lock = self.lock_trust_registry()?;
        let mut doc = self.load_trust()?;
        let removed = doc.peers.remove(&instance_id).is_some();
        if removed { self.save_trust(&doc)?; }
        Ok(removed)
    }

    pub fn trusted_peers(&self) -> Result<Vec<TrustedPeer>> {
        Ok(self.load_trust()?.peers.into_values().collect())
    }

    pub fn is_trusted(&self, instance_id: Uuid, public_key_hex: &str) -> Result<bool> {
        Ok(self.load_trust()?.peers.get(&instance_id)
            .map(|peer| peer.identity.public_key.eq_ignore_ascii_case(public_key_hex))
            .unwrap_or(false))
    }

    fn lock_trust_registry(&self) -> Result<fs::File> {
        // std's OS-backed file lock is automatically released when this handle drops,
        // including process termination. Unlike lock files based on create_new, it
        // cannot remain permanently stale after a crash.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.trust_lock_path)
            .with_context(|| format!("open trust-registry lock {}", self.trust_lock_path.display()))?;
        file.lock()
            .with_context(|| format!("lock trust registry {}", self.trust_path.display()))?;
        Ok(file)
    }

    fn load_trust(&self) -> Result<TrustDocument> {
        if !self.trust_path.exists() { return Ok(TrustDocument::default()); }
        let metadata = fs::symlink_metadata(&self.trust_path)
            .with_context(|| format!("inspect trust registry {}", self.trust_path.display()))?;
        if !metadata.file_type().is_file() {
            bail!("trusted-peer registry must be a regular file");
        }
        if metadata.len() > 1024 * 1024 {
            bail!("trusted-peer registry exceeds the 1 MiB safety limit");
        }
        let raw = fs::read_to_string(&self.trust_path)
            .with_context(|| format!("read trust registry {}", self.trust_path.display()))?;
        let doc: TrustDocument = toml::from_str(&raw).context("invalid trusted-peers.toml")?;
        if doc.version > 1 { bail!("trusted-peer registry version is newer than this Dragon build"); }
        for (instance_id, peer) in &doc.peers {
            if *instance_id != peer.identity.instance_id {
                bail!("trusted-peer registry key does not match its installation identity");
            }
            let key_bytes = hex::decode(&peer.identity.public_key)
                .context("trusted-peer registry contains an invalid public key")?;
            let key_bytes: [u8; 32] = key_bytes.try_into()
                .map_err(|_| anyhow::anyhow!("trusted-peer registry public key must be 32 bytes"))?;
            VerifyingKey::from_bytes(&key_bytes)
                .context("trusted-peer registry contains an invalid Ed25519 public key")?;
        }
        Ok(doc)
    }

    fn save_trust(&self, doc: &TrustDocument) -> Result<()> {
        let parent = self.trust_path.parent().context("trust registry has no parent directory")?;
        let content = toml::to_string_pretty(doc)?;
        // A unique, exclusively-created sibling avoids collisions and keeps
        // replacement on the same filesystem.
        let temp = parent.join(format!("trusted-peers.{}.tmp", Uuid::new_v4()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let result = (|| -> Result<()> {
            let mut file = options.open(&temp)
                .with_context(|| format!("create temporary trust registry {}", temp.display()))?;
            file.write_all(content.as_bytes())?;
            file.sync_all()?;
            replace_file(&temp, &self.trust_path)
                .with_context(|| format!("replace trust registry {}", self.trust_path.display()))?;
            #[cfg(unix)]
            fs::File::open(parent)?.sync_all()
                .with_context(|| format!("flush trust registry directory {}", parent.display()))?;
            Ok(())
        })();
        if result.is_err() { let _ = fs::remove_file(&temp); }
        result
    }
}


fn load_or_create_noise_static_key(config_dir: &Path) -> Result<([u8; 32], [u8; 32])> {
 let path=config_dir.join("noise-static.key"); let mut o=OpenOptions::new(); o.write(true).create_new(true);
 #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; o.mode(0o600); }
 let private=match o.open(&path) {
  Ok(mut f)=>{ let mut k=[0u8;32]; let r=(||->Result<()> { getrandom::getrandom(&mut k).map_err(|e|anyhow::anyhow!("obtain Noise key from OS CSPRNG: {e}"))?; f.write_all(hex::encode(k).as_bytes())?; f.sync_all()?; Ok(()) })(); if let Err(e)=r { drop(f); let _=fs::remove_file(&path); return Err(e); } k },
  Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists=>{ let m=fs::symlink_metadata(&path)?; if !m.file_type().is_file()||m.len()>64 { bail!("Noise static key must be a regular file no larger than 64 bytes"); } let mut found=None; for n in 0..80 { let s=fs::read_to_string(&path)?; if s.len()==64 { let b=hex::decode(s).context("invalid Noise key hex")?; found=Some(<[u8;32]>::try_from(b).map_err(|_|anyhow::anyhow!("Noise key must be 32 bytes"))?); break; } if n<79 { std::thread::sleep(std::time::Duration::from_millis(25)); } } found.context("concurrent Noise key creation incomplete after two seconds")? },
  Err(e)=>return Err(e).context("create Noise static key file"),
 };
 #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&path,fs::Permissions::from_mode(0o600))?; }
 let public=MontgomeryPoint::mul_base_clamped(private).to_bytes(); Ok((private,public))
}

#[cfg(test)] mod noise_key_tests { use super::*;
 #[test] fn noise_key_persists() { let d=std::env::temp_dir().join(format!("dragon-noise-{}",Uuid::new_v4())); fs::create_dir_all(&d).unwrap(); let a=load_or_create_noise_static_key(&d).unwrap(); let b=load_or_create_noise_static_key(&d).unwrap(); assert_eq!(a,b); assert_eq!(fs::metadata(d.join("noise-static.key")).unwrap().len(),64); fs::remove_dir_all(d).unwrap(); }
 #[test] fn concurrent_noise_key_creation_converges() { let d=std::env::temp_dir().join(format!("dragon-noise-race-{}",Uuid::new_v4())); fs::create_dir_all(&d).unwrap(); let gate=std::sync::Arc::new(std::sync::Barrier::new(8)); let jobs:Vec<_>=(0..8).map(|_|{let d=d.clone();let g=gate.clone();std::thread::spawn(move||{g.wait();load_or_create_noise_static_key(&d).unwrap().1})}).collect(); let keys:Vec<_>=jobs.into_iter().map(|j|j.join().unwrap()).collect(); assert!(keys.iter().all(|k|k==&keys[0])); fs::remove_dir_all(d).unwrap(); }
 #[test] fn malformed_noise_key_fails_closed() { let d=std::env::temp_dir().join(format!("dragon-noise-bad-{}",Uuid::new_v4())); fs::create_dir_all(&d).unwrap(); fs::write(d.join("noise-static.key"),"bad").unwrap(); assert!(load_or_create_noise_static_key(&d).is_err()); fs::remove_dir_all(d).unwrap(); }
}
#[cfg(not(windows))]
fn replace_file(source: &Path, destination: &Path) -> Result<()> {
    fs::rename(source, destination)?;
    Ok(())
}

#[cfg(windows)]
fn replace_file(source: &Path, destination: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    #[link(name = "Kernel32")]
    extern "system" {
        fn MoveFileExW(existing_name: *const u16, new_name: *const u16, flags: u32) -> i32;
    }
    let source_wide: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination_wide: Vec<u16> = destination.as_os_str().encode_wide().chain(Some(0)).collect();
    // Unlike std::fs::rename, MoveFileExW supports replacing an existing file.
    let succeeded = unsafe {
        MoveFileExW(source_wide.as_ptr(), destination_wide.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)
    };
    if succeeded == 0 {
        return Err(std::io::Error::last_os_error()).context("Windows trust-registry replacement failed");
    }
    Ok(())
}

use sha2::Digest;

fn session_signature_message(role: PeerSessionRole, context: &[u8]) -> Vec<u8> {
    let mut message = Vec::with_capacity(role.domain().len() + 8 + context.len());
    message.extend_from_slice(role.domain());
    message.extend_from_slice(&(context.len() as u64).to_be_bytes());
    message.extend_from_slice(context);
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir() -> PathBuf {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("dragon-peer-security-{stamp}"));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn canonical_context_binds_dragon_and_installation_identity() {
        let dragon = Uuid::new_v4();
        let initiator = Uuid::new_v4();
        let responder = Uuid::new_v4();
        let key_a = [1u8; 32];
        let key_b = [2u8; 32];
        let hash = [3u8; 32];
        let caps = vec!["memory.read".to_string()];
        let original_input = SessionContext {
            protocol_version: 1, dragon_id: dragon, initiator_instance: initiator,
            responder_instance: responder, initiator_public_key: &key_a,
            responder_public_key: &key_b, capabilities: &caps, handshake_hash: &hash,
        };
        let other_dragon_input = SessionContext { dragon_id: Uuid::new_v4(), ..original_input };
        let other_initiator_input = SessionContext { initiator_instance: Uuid::new_v4(), ..original_input };
        let original = canonical_session_context(&original_input).unwrap();
        assert_ne!(original, canonical_session_context(&other_dragon_input).unwrap());
        assert_ne!(original, canonical_session_context(&other_initiator_input).unwrap());
    }

    #[test]
    fn canonical_context_sorts_capabilities_and_rejects_duplicates() {
        let dragon = Uuid::new_v4();
        let initiator = Uuid::new_v4();
        let responder = Uuid::new_v4();
        let key_a = [1u8; 32];
        let key_b = [2u8; 32];
        let hash = [3u8; 32];
        let first = vec!["memory.read".to_string(), "tasks.delegate".to_string()];
        let second = vec!["tasks.delegate".to_string(), "memory.read".to_string()];
        let first_input = SessionContext {
            protocol_version: 1, dragon_id: dragon, initiator_instance: initiator,
            responder_instance: responder, initiator_public_key: &key_a,
            responder_public_key: &key_b, capabilities: &first, handshake_hash: &hash,
        };
        let second_input = SessionContext { capabilities: &second, ..first_input };
        assert_eq!(canonical_session_context(&first_input).unwrap(),
                   canonical_session_context(&second_input).unwrap());
        let duplicate = vec!["memory.read".to_string(), "memory.read".to_string()];
        let duplicate_input = SessionContext { capabilities: &duplicate, ..first_input };
        assert!(canonical_session_context(&duplicate_input).is_err());
    }

    #[test]
    fn session_signatures_are_bound_to_context_and_role() {
        let dir = temp_dir();
        let security = PeerSecurity::load_or_create(&dir, Uuid::new_v4(), Uuid::new_v4()).unwrap();
        let context = b"canonical transcript-bound peer context";
        let signature = security.sign_session_context(PeerSessionRole::Initiator, context);

        PeerSecurity::verify_session_context(
            &security.public_key_hex(), PeerSessionRole::Initiator, context, &signature
        ).unwrap();
        assert!(PeerSecurity::verify_session_context(
            &security.public_key_hex(), PeerSessionRole::Responder, context, &signature
        ).is_err());
        assert!(PeerSecurity::verify_session_context(
            &security.public_key_hex(), PeerSessionRole::Initiator, b"altered context", &signature
        ).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn persistent_key_survives_reload_and_signs_challenge() {
        let dir = temp_dir();
        let dragon = Uuid::new_v4();
        let instance = Uuid::new_v4();
        let first = PeerSecurity::load_or_create(&dir, dragon, instance).unwrap();
        let public = first.public_key_hex();
        let signature = first.sign_challenge(b"pairing challenge");
        PeerSecurity::verify_challenge(&public, b"pairing challenge", &signature).unwrap();
        let second = PeerSecurity::load_or_create(&dir, dragon, instance).unwrap();
        assert_eq!(public, second.public_key_hex());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_key_creation_converges_on_one_identity() {
        let dir = temp_dir();
        let dragon = Uuid::new_v4();
        let instance = Uuid::new_v4();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let workers: Vec<_> = (0..8).map(|_| {
            let dir = dir.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                PeerSecurity::load_or_create(&dir, dragon, instance)
                    .unwrap()
                    .public_key_hex()
            })
        }).collect();
        let keys: Vec<_> = workers.into_iter().map(|worker| worker.join().unwrap()).collect();
        assert!(keys.iter().all(|key| key == &keys[0]));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pairing_requires_matching_user_confirmed_fingerprint() {
        let dir_a = temp_dir();
        let dir_b = temp_dir();
        let dragon = Uuid::new_v4();
        let a = PeerSecurity::load_or_create(&dir_a, dragon, Uuid::new_v4()).unwrap();
        let b_id = Uuid::new_v4();
        let b = PeerSecurity::load_or_create(&dir_b, dragon, b_id).unwrap();
        let identity = PeerIdentity {
            dragon_id: dragon,
            instance_id: b_id,
            hostname: "test-peer".into(),
            public_key: b.public_key_hex(),
        };
        assert!(a.approve_peer(identity.clone(), "wrong-fingerprint").is_err());
        a.approve_peer(identity.clone(), &b.fingerprint()).unwrap();
        assert!(a.is_trusted(b_id, &identity.public_key).unwrap());
        assert!(a.revoke_peer(b_id).unwrap());
        assert!(!a.is_trusted(b_id, &identity.public_key).unwrap());
        fs::remove_dir_all(dir_a).unwrap();
        fs::remove_dir_all(dir_b).unwrap();
    }

    #[test]
    fn concurrent_approvals_preserve_every_peer() {
        let owner_dir = temp_dir();
        let peer_dirs: Vec<_> = (0..8).map(|_| temp_dir()).collect();
        let dragon = Uuid::new_v4();
        let owner = std::sync::Arc::new(
            PeerSecurity::load_or_create(&owner_dir, dragon, Uuid::new_v4()).unwrap()
        );
        let peers: Vec<_> = peer_dirs.iter().map(|dir| {
            let instance = Uuid::new_v4();
            let security = PeerSecurity::load_or_create(dir, dragon, instance).unwrap();
            let identity = PeerIdentity {
                dragon_id: dragon,
                instance_id: instance,
                hostname: "concurrent-test-peer".into(),
                public_key: security.public_key_hex(),
            };
            (identity, security.fingerprint())
        }).collect();
        let workers: Vec<_> = peers.into_iter().map(|(identity, fingerprint)| {
            let owner = owner.clone();
            std::thread::spawn(move || owner.approve_peer(identity, &fingerprint).unwrap())
        }).collect();
        for worker in workers { worker.join().unwrap(); }
        assert_eq!(owner.trusted_peers().unwrap().len(), 8);
        fs::remove_dir_all(owner_dir).unwrap();
        for dir in peer_dirs { fs::remove_dir_all(dir).unwrap(); }
    }

    #[test]
    fn refuses_silent_key_replacement_for_existing_instance() {
        let dir_a = temp_dir();
        let dir_b = temp_dir();
        let dragon = Uuid::new_v4();
        let instance = Uuid::new_v4();
        let owner = PeerSecurity::load_or_create(&dir_a, dragon, Uuid::new_v4()).unwrap();
        let original = PeerSecurity::load_or_create(&dir_b, dragon, instance).unwrap();
        let original_identity = PeerIdentity {
            dragon_id: dragon,
            instance_id: instance,
            hostname: "peer".into(),
            public_key: original.public_key_hex(),
        };
        owner.approve_peer(original_identity, &original.fingerprint()).unwrap();

        // A new key claiming the same installation UUID must not silently replace
        // the public key already pinned in the local trust registry.
        let dir_replacement = temp_dir();
        let replacement = PeerSecurity::load_or_create(&dir_replacement, dragon, instance).unwrap();
        let replacement_identity = PeerIdentity {
            dragon_id: dragon,
            instance_id: instance,
            hostname: "peer".into(),
            public_key: replacement.public_key_hex(),
        };
        assert!(owner.approve_peer(
            replacement_identity,
            &replacement.fingerprint()
        ).is_err());

        fs::remove_dir_all(dir_a).unwrap();
        fs::remove_dir_all(dir_b).unwrap();
        fs::remove_dir_all(dir_replacement).unwrap();
    }

    #[test]
    fn refuses_oversized_trust_registry() {
        let dir = temp_dir();
        let security = PeerSecurity::load_or_create(&dir, Uuid::new_v4(), Uuid::new_v4()).unwrap();
        fs::write(dir.join("trusted-peers.toml"), vec![b'x'; 1024 * 1024 + 1]).unwrap();
        assert!(security.trusted_peers().is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_different_dragon_identity() {
        let dir = temp_dir();
        let security = PeerSecurity::load_or_create(&dir, Uuid::new_v4(), Uuid::new_v4()).unwrap();
        let other = PeerIdentity {
            dragon_id: Uuid::new_v4(),
            instance_id: Uuid::new_v4(),
            hostname: "other".into(),
            public_key: security.public_key_hex(),
        };
        assert!(security.approve_peer(other, &security.fingerprint()).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
