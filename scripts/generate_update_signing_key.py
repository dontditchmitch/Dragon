#!/usr/bin/env python3
"""Create a local Ed25519 seed for Dragon's GitHub Actions release signer.

The private seed is written only to the requested local file. The public key is
printed for client configuration. Never commit or upload the private seed.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dragon-update-signing-key.hex"),
        help="local file for the 32-byte private seed in hex (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"refusing to overwrite existing key file: {args.output}")

    private_key = Ed25519PrivateKey.generate()
    seed = private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii") as output:
        output.write(seed.hex() + "\n")

    if os.name != "nt":
        args.output.chmod(0o600)

    print(f"Private seed saved locally to: {args.output}")
    print("Add the file's single 64-character hex value as the GitHub Actions secret:")
    print("  DRAGON_UPDATE_SIGNING_KEY_HEX")
    print("Public key (safe to distribute and place in dragon.toml):")
    print(public_key.hex())
    print("Keep the private seed offline after adding it to the repository secret.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
