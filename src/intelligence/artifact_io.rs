//! Shared content-integrity primitives for local training artifacts.
//!
//! Dataset, tokenizer, and corpus formats keep their own manifests and
//! validation rules; this module centralizes the byte and streaming SHA-256
//! implementations so those formats cannot drift in hashing behavior.
use sha2::{Digest, Sha256};
use std::io::{self, Read};

/// Return the lowercase hexadecimal SHA-256 digest of an in-memory artifact.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Hash a reader without buffering the complete artifact in memory.
pub fn sha256_reader(reader: &mut impl Read) -> io::Result<String> {
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 { break; }
        digest.update(&buffer[..count]);
    }
    Ok(hex::encode(digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn byte_and_stream_hashes_match() {
        let bytes = b"Dragon local artifact integrity";
        assert_eq!(sha256_bytes(bytes), sha256_reader(&mut Cursor::new(bytes)).unwrap());
    }

    #[test]
    fn streaming_hash_handles_empty_input() {
        assert_eq!(sha256_bytes(b""), sha256_reader(&mut Cursor::new([])).unwrap());
    }
}
