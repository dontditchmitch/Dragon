#!/usr/bin/env python3
"""Create per-platform, Ed25519-signed Dragon update manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

TARGETS = {
    "windows-x86_64": "windows",
    "linux-x86_64": "linux",
}
VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}$")


def parse_version(value: str) -> tuple[int, ...]:
    if not VERSION_RE.fullmatch(value):
        raise ValueError(f"version must be numeric dot-separated components: {value!r}")
    parts = [int(part) for part in value.split(".")]
    return tuple(parts + [0] * (4 - len(parts)))


def validate_version_policy(version: str, minimum_supported_version: str) -> None:
    if parse_version(minimum_supported_version) >= parse_version(version):
        raise ValueError("minimum supported version must be older than the release version")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signed_manifest(payload: dict, private_key: Ed25519PrivateKey) -> dict:
    signed_payload = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    signature = private_key.sign(signed_payload.encode("utf-8"))
    return {"signed_payload": signed_payload, "signature_hex": signature.hex()}


def build_release_payload(
    *,
    version: str,
    channel: str,
    minimum_supported_version: str,
    target: str,
    package_path: Path,
    repository: str,
    tag: str,
) -> dict:
    if target not in TARGETS:
        raise ValueError(f"unsupported release target: {target}")
    if not package_path.is_file() or package_path.stat().st_size == 0:
        raise ValueError(f"missing or empty executable package: {package_path}")
    return {
        "product": "Dragon",
        "version": version,
        "channel": channel,
        "target": target,
        "package_url": (
            f"https://github.com/{repository}/releases/download/{tag}/{package_path.name}"
        ),
        "sha256": sha256_file(package_path),
        "release_notes": f"Dragon {version} ({channel})",
        "minimum_supported_version": minimum_supported_version,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--channel", choices=("stable", "beta", "development"), required=True)
    parser.add_argument("--minimum-supported-version", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repository", required=True, help="public release repository owner/name")
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        parser.error("release tag must contain only safe Git ref characters")
    try:
        validate_version_policy(args.version, args.minimum_supported_version)
    except ValueError as error:
        parser.error(str(error))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("repository must be in owner/name form")

    private_hex = os.environ.get("DRAGON_UPDATE_SIGNING_KEY_HEX", "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", private_hex):
        parser.error(
            "DRAGON_UPDATE_SIGNING_KEY_HEX is missing or invalid; expected a 32-byte Ed25519 seed"
        )
    private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_hex))
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    args.dist.mkdir(parents=True, exist_ok=True)
    for target, platform in TARGETS.items():
        suffix = ".exe" if platform == "windows" else ""
        executable = args.dist / f"dragon-{args.version}-{target}{suffix}"
        payload = build_release_payload(
            version=args.version,
            channel=args.channel,
            minimum_supported_version=args.minimum_supported_version,
            target=target,
            package_path=executable,
            repository=args.repository,
            tag=args.tag,
        )
        manifest = signed_manifest(payload, private_key)
        manifest_path = args.dist / f"manifest-{target}.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Created {manifest_path}")

    (args.dist / "UPDATE-PUBLIC-KEY.txt").write_text(
        public_key.hex() + "\n", encoding="ascii"
    )
    print(f"Public key: {public_key.hex()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
