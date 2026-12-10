//! Bounded, seekable storage for pre-tokenized training corpora.
//!
//! Format v1 is a fixed 16-byte header (8-byte magic, little-endian u64
//! token count) followed by little-endian u32 token IDs. Corpus data stays
//! outside Git. Reads allocate only the requested training batch.

use super::training::{TokenBatch, TrainingError};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"DRGTOK01";
const HEADER_BYTES: u64 = 16;
const MAX_TOKEN_COUNT: u64 = 4_000_000_000;

#[derive(Debug)]
pub enum TokenCorpusError {
    Io(io::Error),
    InvalidFormat(&'static str),
    InvalidBatch(&'static str),
    Training(TrainingError),
}
impl std::fmt::Display for TokenCorpusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "token corpus I/O error: {e}"),
            Self::InvalidFormat(m) => write!(f, "invalid token corpus: {m}"),
            Self::InvalidBatch(m) => write!(f, "invalid token batch: {m}"),
            Self::Training(e) => write!(f, "token batch error: {e}"),
        }
    }
}
impl std::error::Error for TokenCorpusError {}
impl From<io::Error> for TokenCorpusError {
    fn from(value: io::Error) -> Self { Self::Io(value) }
}
impl From<TrainingError> for TokenCorpusError {
    fn from(value: TrainingError) -> Self { Self::Training(value) }
}

/// An immutable token file. The file handle is opened per read so callers can
/// share this descriptor across workers without sharing a mutable seek cursor.
#[derive(Clone, Debug)]
pub struct TokenCorpus {
    path: PathBuf,
    token_count: u64,
}

impl TokenCorpus {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, TokenCorpusError> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)?;
        let mut header = [0_u8; HEADER_BYTES as usize];
        file.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(TokenCorpusError::InvalidFormat("unrecognized magic/version"));
        }
        let token_count = u64::from_le_bytes(header[8..16].try_into().unwrap());
        if token_count > MAX_TOKEN_COUNT {
            return Err(TokenCorpusError::InvalidFormat("token count exceeds safety limit"));
        }
        let expected = HEADER_BYTES.checked_add(token_count.checked_mul(4)
            .ok_or(TokenCorpusError::InvalidFormat("token count overflow"))?)
            .ok_or(TokenCorpusError::InvalidFormat("file size overflow"))?;
        if file.metadata()?.len() != expected {
            return Err(TokenCorpusError::InvalidFormat("file length does not match token count"));
        }
        Ok(Self { path, token_count })
    }

    pub fn token_count(&self) -> u64 { self.token_count }
    pub fn path(&self) -> &Path { &self.path }

    /// Read a bounded corpus into memory. Intended for the small held-out
    /// validation/test splits; the training corpus remains disk-backed.
    pub fn read_all(&self, maximum_tokens: u64) -> Result<Vec<u32>, TokenCorpusError> {
        if self.token_count > maximum_tokens {
            return Err(TokenCorpusError::InvalidFormat("corpus exceeds in-memory read limit"));
        }
        let count = usize::try_from(self.token_count)
            .map_err(|_| TokenCorpusError::InvalidFormat("token count does not fit memory index"))?;
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(HEADER_BYTES))?;
        let mut values = Vec::with_capacity(count);
        let mut bytes = [0_u8; 64 * 1024];
        let mut remaining = count;
        while remaining > 0 {
            let token_count = remaining.min(bytes.len() / 4);
            let byte_count = token_count * 4;
            file.read_exact(&mut bytes[..byte_count])?;
            values.extend(bytes[..byte_count].chunks_exact(4).map(|chunk| {
                u32::from_le_bytes(chunk.try_into().expect("four-byte token"))
            }));
            remaining -= token_count;
        }
        Ok(values)
    }

    /// Return the deterministic batch at a zero-based index in one corpus pass.
    /// Only batch_size * sequence_length + 1 tokens are read.
    pub fn batch_at(
        &self,
        batch_index: u64,
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<TokenBatch, TokenCorpusError> {
        if batch_size == 0 || sequence_length == 0 {
            return Err(TokenCorpusError::InvalidBatch("dimensions must be nonzero"));
        }
        let stride = batch_size.checked_mul(sequence_length)
            .ok_or(TokenCorpusError::InvalidBatch("batch dimensions overflow"))?;
        let stride_u64 = u64::try_from(stride)
            .map_err(|_| TokenCorpusError::InvalidBatch("batch dimensions exceed file offsets"))?;
        let pass_batches = self.token_count.saturating_sub(1) / stride_u64;
        if batch_index >= pass_batches {
            return Err(TokenCorpusError::InvalidBatch("batch index outside corpus pass"));
        }
        let start = batch_index.checked_mul(stride_u64)
            .ok_or(TokenCorpusError::InvalidBatch("batch offset overflow"))?;
        let read_count = stride.checked_add(1)
            .ok_or(TokenCorpusError::InvalidBatch("read size overflow"))?;
        let byte_offset = HEADER_BYTES.checked_add(start.checked_mul(4)
            .ok_or(TokenCorpusError::InvalidBatch("byte offset overflow"))?)
            .ok_or(TokenCorpusError::InvalidBatch("byte offset overflow"))?;
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(byte_offset))?;
        let byte_count = read_count.checked_mul(4)
            .ok_or(TokenCorpusError::InvalidBatch("read allocation overflow"))?;
        let mut bytes = vec![0_u8; byte_count];
        file.read_exact(&mut bytes)?;
        let tokens: Vec<u32> = bytes.chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        let mut inputs = Vec::with_capacity(stride);
        let mut targets = Vec::with_capacity(stride);
        for row in 0..batch_size {
            let offset = row * sequence_length;
            inputs.extend_from_slice(&tokens[offset..offset + sequence_length]);
            targets.extend_from_slice(&tokens[offset + 1..offset + sequence_length + 1]);
        }
        Ok(TokenBatch { inputs, targets, batch_size, sequence_length })
    }

    /// Validate every token ID against a tokenizer vocabulary without loading
    /// the corpus into memory.
    pub fn validate_vocabulary(&self, vocabulary_size: usize) -> Result<(), TokenCorpusError> {
        if vocabulary_size == 0 {
            return Err(TokenCorpusError::InvalidFormat("tokenizer vocabulary is empty"));
        }
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(HEADER_BYTES))?;
        let mut remaining = self.token_count;
        let mut bytes = [0_u8; 64 * 1024];
        while remaining > 0 {
            let count = remaining.min((bytes.len() / 4) as u64) as usize;
            let byte_count = count * 4;
            file.read_exact(&mut bytes[..byte_count])?;
            for chunk in bytes[..byte_count].chunks_exact(4) {
                let token = u32::from_le_bytes(chunk.try_into().expect("four-byte token"));
                if token as u64 >= vocabulary_size as u64 {
                    return Err(TokenCorpusError::InvalidFormat("token ID exceeds tokenizer vocabulary"));
                }
            }
            remaining -= count as u64;
        }
        Ok(())
    }

    /// Stream the complete file through SHA-256 without loading it into memory.
    pub fn sha256(&self) -> Result<String, TokenCorpusError> {
        let mut file = File::open(&self.path)?;
        let mut digest = Sha256::new();
        let mut buffer = [0_u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer)?;
            if read == 0 { break; }
            digest.update(&buffer[..read]);
        }
        Ok(hex::encode(digest.finalize()))
    }
}

/// Create a v1 corpus file from a token iterator. Writes are streamed and the
/// temporary file is renamed only after the complete file has been synced.
pub fn write_token_corpus(
    path: impl AsRef<Path>,
    tokens: impl IntoIterator<Item = u32>,
) -> Result<u64, TokenCorpusError> {
    use std::io::Write;
    let path = path.as_ref();
    let temporary = path.with_extension("tok.tmp");
    let mut file = File::create(&temporary)?;
    file.write_all(MAGIC)?;
    file.write_all(&0_u64.to_le_bytes())?;
    let mut count = 0_u64;
    for token in tokens {
        count = count.checked_add(1)
            .filter(|value| *value <= MAX_TOKEN_COUNT)
            .ok_or(TokenCorpusError::InvalidFormat("token count exceeds safety limit"))?;
        file.write_all(&token.to_le_bytes())?;
    }
    file.seek(SeekFrom::Start(8))?;
    file.write_all(&count.to_le_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&temporary, path)?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!("dragon-{label}-{}.tok", std::process::id()))
    }

    #[test]
    fn writes_and_reads_deterministic_shifted_batches() {
        let path = temp_path("streaming");
        write_token_corpus(&path, 10_u32..19).unwrap();
        let corpus = TokenCorpus::open(&path).unwrap();
        assert_eq!(corpus.token_count(), 9);
        let batch = corpus.batch_at(0, 2, 2).unwrap();
        assert_eq!(batch.inputs, vec![10, 11, 12, 13]);
        assert_eq!(batch.targets, vec![11, 12, 13, 14]);
        let next = corpus.batch_at(1, 2, 2).unwrap();
        assert_eq!(next.inputs, vec![14, 15, 16, 17]);
        assert_eq!(corpus.sha256().unwrap().len(), 64);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn bounded_read_all_returns_exact_tokens_and_enforces_limit() {
        let path = temp_path("read-all");
        let expected: Vec<u32> = (0..257).collect();
        write_token_corpus(&path, expected.iter().copied()).unwrap();
        let corpus = TokenCorpus::open(&path).unwrap();
        assert_eq!(corpus.read_all(257).unwrap(), expected);
        assert!(corpus.read_all(256).is_err());
        std::fs::remove_file(path).unwrap();
    }


    #[test]
    fn validates_token_ids_against_tokenizer_vocabulary() {
        let path = temp_path("vocabulary");
        write_token_corpus(&path, [0_u32, 1, 2, 3]).unwrap();
        let corpus = TokenCorpus::open(&path).unwrap();
        assert!(corpus.validate_vocabulary(4).is_ok());
        assert!(corpus.validate_vocabulary(3).is_err());
        assert!(corpus.validate_vocabulary(0).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_truncated_or_malformed_corpus() {
        let path = temp_path("invalid");
        std::fs::write(&path, b"not-a-token-file").unwrap();
        assert!(TokenCorpus::open(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_batch_outside_file_bounds() {
        let path = temp_path("bounds");
        write_token_corpus(&path, 0_u32..5).unwrap();
        let corpus = TokenCorpus::open(&path).unwrap();
        assert!(corpus.batch_at(2, 1, 2).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
