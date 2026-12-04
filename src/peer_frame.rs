//! Bounded framing primitives for the future authenticated peer stream.
//!
//! This module does not encrypt or authenticate data. Callers must only use it
//! inside an already-authenticated transport and must not expose application
//! messages before peer identity verification has completed.
use std::io::{self, Read, Write};

/// Maximum plaintext frame size accepted by Dragon's peer protocol.
pub const MAX_PEER_FRAME_BYTES: usize = 64 * 1024;

/// Write one non-empty, length-prefixed frame.
pub fn write_frame<W: Write>(writer: &mut W, payload: &[u8]) -> io::Result<()> {
    if payload.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "peer frames cannot be empty"));
    }
    if payload.len() > MAX_PEER_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "peer frame exceeds the 64 KiB limit"));
    }
    let length = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "peer frame length is invalid"))?;
    writer.write_all(&length.to_be_bytes())?;
    writer.write_all(payload)?;
    writer.flush()
}

/// Read exactly one non-empty, length-prefixed frame without unbounded allocation.
pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    reader.read_exact(&mut header)?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "peer frame cannot be empty"));
    }
    if length > MAX_PEER_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "peer frame exceeds the 64 KiB limit"));
    }
    let mut payload = vec![0u8; length];
    reader.read_exact(&mut payload)?;
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trip() {
        let mut encoded = Vec::new();
        write_frame(&mut encoded, b"authenticated payload").unwrap();
        assert_eq!(read_frame(&mut encoded.as_slice()).unwrap(), b"authenticated payload");
    }

    #[test]
    fn rejects_empty_outbound_frame() {
        let error = write_frame(&mut Vec::new(), b"").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn rejects_oversized_outbound_frame() {
        let payload = vec![0u8; MAX_PEER_FRAME_BYTES + 1];
        let error = write_frame(&mut Vec::new(), &payload).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn rejects_zero_length_inbound_frame() {
        let error = read_frame(&mut &[0, 0, 0, 0][..]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_oversized_inbound_frame_before_allocating_payload() {
        let length = (MAX_PEER_FRAME_BYTES as u32 + 1).to_be_bytes();
        let error = read_frame(&mut length.as_slice()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn rejects_truncated_payload() {
        let encoded = [0, 0, 0, 4, b'a', b'b'];
        let error = read_frame(&mut encoded.as_slice()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }
}
