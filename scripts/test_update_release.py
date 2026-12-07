"""Unit tests for Dragon's signed release manifest generator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from scripts.create_update_manifests import (
    build_release_payload,
    parse_version,
    sha256_file,
    signed_manifest,
    validate_version_policy,
)


class ReleaseManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.private_key = Ed25519PrivateKey.generate()
        self.public_key = self.private_key.public_key()

    def test_signed_payload_round_trips_and_verifies(self) -> None:
        payload = {
            "product": "Dragon",
            "version": "0.2.9",
            "channel": "stable",
            "target": "linux-x86_64",
            "package_url": "https://github.com/example/releases/download/v0.2.9/dragon",
            "sha256": "a" * 64,
            "release_notes": "Dragon test release",
            "minimum_supported_version": "0.2.8",
        }
        manifest = signed_manifest(payload, self.private_key)
        signature = bytes.fromhex(manifest["signature_hex"])
        self.public_key.verify(signature, manifest["signed_payload"].encode("utf-8"))
        self.assertEqual(json.loads(manifest["signed_payload"]), payload)

    def test_signature_rejects_payload_tampering(self) -> None:
        manifest = signed_manifest({"version": "0.2.9"}, self.private_key)
        with self.assertRaises(InvalidSignature):
            self.public_key.verify(
                bytes.fromhex(manifest["signature_hex"]),
                (manifest["signed_payload"] + " ").encode("utf-8"),
            )

    def test_payload_uses_public_release_asset_url_and_real_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "dragon-0.2.9-linux-x86_64"
            executable.write_bytes(b"dragon test executable")
            payload = build_release_payload(
                version="0.2.9",
                channel="stable",
                minimum_supported_version="0.2.8",
                target="linux-x86_64",
                package_path=executable,
                repository="example/Dragon-Releases",
                tag="v0.2.9",
            )
            self.assertEqual(
                payload["package_url"],
                "https://github.com/example/Dragon-Releases/releases/download/v0.2.9/dragon-0.2.9-linux-x86_64",
            )
            self.assertEqual(payload["sha256"], sha256_file(executable))
            self.assertEqual(len(payload["sha256"]), 64)

    def test_version_comparison_is_numeric(self) -> None:
        self.assertGreater(parse_version("0.2.10"), parse_version("0.2.9"))
        self.assertLessEqual(parse_version("0.2.8"), parse_version("0.2.9"))
        self.assertEqual(parse_version("0.2.8"), parse_version("0.2.8.0"))

    def test_minimum_supported_version_must_precede_release(self) -> None:
        validate_version_policy("0.2.9", "0.2.8")
        with self.assertRaises(ValueError):
            validate_version_policy("0.2.9", "0.2.9")
        with self.assertRaises(ValueError):
            validate_version_policy("0.2.9", "0.2.10")


if __name__ == "__main__":
    unittest.main()
