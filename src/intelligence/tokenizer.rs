//! Deterministic byte-level Byte Pair Encoding tokenizer.
//!
//! The initial vocabulary is the complete 256-byte alphabet. Training learns
//! merges from caller-supplied text; no external vocabulary or pretrained
//! tokenizer is loaded. The implementation favors reproducibility and
//! correctness over training speed and is intended for small initial corpora.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

const BYTE_VOCAB_SIZE: usize = 256;
const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    InvalidVocabularySize,
    InvalidMinimumFrequency,
    InvalidTokenId(u32),
    InvalidUtf8,
    UnsupportedFormatVersion(u32),
    InvalidMerge(u32, u32),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVocabularySize => write!(f, "vocabulary size must be at least 256"),
            Self::InvalidMinimumFrequency => write!(f, "minimum merge frequency must be at least 2"),
            Self::InvalidTokenId(id) => write!(f, "token ID {id} is outside the vocabulary"),
            Self::InvalidUtf8 => write!(f, "decoded token sequence is not valid UTF-8"),
            Self::UnsupportedFormatVersion(version) => write!(f, "unsupported tokenizer format version {version}"),
            Self::InvalidMerge(left, right) => write!(f, "invalid BPE merge ({left}, {right})"),
        }
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Tokenizer {
    format_version: u32,
    vocabulary: Vec<Vec<u8>>,
    merges: Vec<(u32, u32)>,
}

impl Tokenizer {
    pub fn train<'a, I>(
        texts: I,
        vocabulary_size: usize,
        minimum_frequency: usize,
    ) -> Result<Self, TokenizerError>
    where
        I: IntoIterator<Item = &'a str>,
    {
        if vocabulary_size < BYTE_VOCAB_SIZE {
            return Err(TokenizerError::InvalidVocabularySize);
        }
        if minimum_frequency < 2 {
            return Err(TokenizerError::InvalidMinimumFrequency);
        }

        let mut vocabulary: Vec<Vec<u8>> = (0..BYTE_VOCAB_SIZE)
            .map(|byte| vec![byte as u8])
            .collect();
        let mut sequences: Vec<Vec<u32>> = texts
            .into_iter()
            .map(|text| text.as_bytes().iter().map(|byte| *byte as u32).collect())
            .collect();
        let mut merges = Vec::new();

        while vocabulary.len() < vocabulary_size {
            let mut frequencies: HashMap<(u32, u32), usize> = HashMap::new();
            for sequence in &sequences {
                for pair in sequence.windows(2) {
                    *frequencies.entry((pair[0], pair[1])).or_insert(0) += 1;
                }
            }

            // Highest frequency wins; lexicographic pair ordering makes ties
            // deterministic across runs and hash-map iteration orders.
            let best = frequencies
                .into_iter()
                .filter(|(_, count)| *count >= minimum_frequency)
                .max_by(|(pair_a, count_a), (pair_b, count_b)| {
                    count_a.cmp(count_b).then_with(|| pair_b.cmp(pair_a))
                });

            let Some(((left, right), _)) = best else {
                break;
            };

            let left_bytes = vocabulary
                .get(left as usize)
                .ok_or(TokenizerError::InvalidTokenId(left))?;
            let right_bytes = vocabulary
                .get(right as usize)
                .ok_or(TokenizerError::InvalidTokenId(right))?;
            let mut merged_bytes = Vec::with_capacity(left_bytes.len() + right_bytes.len());
            merged_bytes.extend_from_slice(left_bytes);
            merged_bytes.extend_from_slice(right_bytes);

            let new_id = vocabulary.len() as u32;
            vocabulary.push(merged_bytes);
            merges.push((left, right));

            for sequence in &mut sequences {
                let mut merged = Vec::with_capacity(sequence.len());
                let mut index = 0;
                while index < sequence.len() {
                    if index + 1 < sequence.len()
                        && sequence[index] == left
                        && sequence[index + 1] == right
                    {
                        merged.push(new_id);
                        index += 2;
                    } else {
                        merged.push(sequence[index]);
                        index += 1;
                    }
                }
                *sequence = merged;
            }
        }

        Ok(Self {
            format_version: FORMAT_VERSION,
            vocabulary,
            merges,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.validate()?;
        let mut tokens: Vec<u32> = text.as_bytes().iter().map(|byte| *byte as u32).collect();
        let ranks: HashMap<(u32, u32), (usize, u32)> = self
            .merges
            .iter()
            .enumerate()
            .map(|(rank, (left, right))| ((*left, *right), (rank, BYTE_VOCAB_SIZE as u32 + rank as u32)))
            .collect();

        loop {
            let best = tokens
                .windows(2)
                .enumerate()
                .filter_map(|(index, pair)| ranks.get(&(pair[0], pair[1])).map(|(rank, _)| (index, *rank)))
                .min_by_key(|(_, rank)| *rank);
            let Some((_, rank)) = best else {
                break;
            };
            let merge_id = BYTE_VOCAB_SIZE as u32 + rank as u32;
            let (left, right) = self.merges[rank];
            let mut merged = Vec::with_capacity(tokens.len());
            let mut index = 0;
            while index < tokens.len() {
                if index + 1 < tokens.len() && tokens[index] == left && tokens[index + 1] == right {
                    merged.push(merge_id);
                    index += 2;
                } else {
                    merged.push(tokens[index]);
                    index += 1;
                }
            }
            tokens = merged;
        }
        Ok(tokens)
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        self.validate()?;
        let mut bytes = Vec::new();
        for token in tokens {
            let piece = self
                .vocabulary
                .get(*token as usize)
                .ok_or(TokenizerError::InvalidTokenId(*token))?;
            bytes.extend_from_slice(piece);
        }
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }

    /// Decode generated token bytes without failing on an incomplete UTF-8 tail.
    /// This is intended for streaming/generation output; artifact validation
    /// and ordinary round-trip decoding should continue to use decode().
    pub fn decode_lossy(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        self.validate()?;
        let mut bytes = Vec::new();
        for token in tokens {
            let piece = self.vocabulary.get(*token as usize)
                .ok_or(TokenizerError::InvalidTokenId(*token))?;
            bytes.extend_from_slice(piece);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary.len()
    }

    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    pub fn validate(&self) -> Result<(), TokenizerError> {
        if self.format_version != FORMAT_VERSION {
            return Err(TokenizerError::UnsupportedFormatVersion(self.format_version));
        }
        if self.vocabulary.len() < BYTE_VOCAB_SIZE
            || self.vocabulary[..BYTE_VOCAB_SIZE]
                .iter()
                .enumerate()
                .any(|(byte, token)| token.as_slice() != [byte as u8])
            || self.vocabulary.len() != BYTE_VOCAB_SIZE + self.merges.len()
        {
            return Err(TokenizerError::InvalidVocabularySize);
        }
        for (index, (left, right)) in self.merges.iter().enumerate() {
            if *left as usize >= BYTE_VOCAB_SIZE + index
                || *right as usize >= BYTE_VOCAB_SIZE + index
            {
                return Err(TokenizerError::InvalidMerge(*left, *right));
            }
            let mut expected = self.vocabulary[*left as usize].clone();
            expected.extend_from_slice(&self.vocabulary[*right as usize]);
            if self.vocabulary[BYTE_VOCAB_SIZE + index] != expected {
                return Err(TokenizerError::InvalidMerge(*left, *right));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_fallback_round_trips_unicode_and_empty_text() {
        let tokenizer = Tokenizer::train(["hello"], 256, 2).unwrap();
        assert_eq!(tokenizer.decode(&tokenizer.encode("Dragon 🐉").unwrap()).unwrap(), "Dragon 🐉");
        assert_eq!(tokenizer.encode("").unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn learns_repeated_pairs_and_round_trips() {
        let tokenizer = Tokenizer::train(["abababab", "abab"], 260, 2).unwrap();
        assert!(tokenizer.merge_count() > 0);
        let sample = "abab Dragon";
        assert_eq!(tokenizer.decode(&tokenizer.encode(sample).unwrap()).unwrap(), sample);
    }

    #[test]
    fn training_is_deterministic() {
        let first = Tokenizer::train(["abcabc", "abc"], 270, 2).unwrap();
        let second = Tokenizer::train(["abcabc", "abc"], 270, 2).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn lossy_decoder_handles_incomplete_generated_utf8() {
        let tokenizer = Tokenizer::train(["Dragon"], 256, 2).unwrap();
        assert_eq!(tokenizer.decode_lossy(&[0xF0, 0x9F]).unwrap(), "�");
        assert!(tokenizer.decode(&[0xF0, 0x9F]).is_err());
    }

    #[test]
    fn refuses_invalid_training_parameters() {
        assert_eq!(Tokenizer::train(["text"], 255, 2).unwrap_err(), TokenizerError::InvalidVocabularySize);
        assert_eq!(Tokenizer::train(["text"], 256, 1).unwrap_err(), TokenizerError::InvalidMinimumFrequency);
    }

    #[test]
    fn detects_corrupted_merge_table() {
        let mut tokenizer = Tokenizer::train(["aaaa"], 257, 2).unwrap();
        tokenizer.merges[0] = (300, 300);
        assert!(matches!(tokenizer.validate(), Err(TokenizerError::InvalidMerge(_, _))));
    }
}
