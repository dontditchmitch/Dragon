#!/usr/bin/env python3
"""Require a meaningful changelog section whenever Dragon's package version changes."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HEADING_RE = re.compile(r"^##\\s+\\[?([0-9]+(?:\\.[0-9]+){1,3})\\]?(?:\\s|$)", re.MULTILINE)


def package_version(text: str) -> str:
    return str(tomllib.loads(text)["package"]["version"])


def has_release_notes(changelog: str, version: str) -> bool:
    headings = list(HEADING_RE.finditer(changelog))
    for index, heading in enumerate(headings):
        if heading.group(1) != version:
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(changelog)
        section = changelog[heading.end():end]
        return any(line.strip() and not line.lstrip().startswith("<!--") for line in section.splitlines())
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", help="Git ref to compare Cargo.toml against")
    parser.add_argument("--require-version", action="store_true",
                        help="require notes for the current Cargo.toml version")
    args = parser.parse_args()

    current = package_version(Path("Cargo.toml").read_text(encoding="utf-8"))
    changelog = Path("CHANGELOG.md").read_text(encoding="utf-8")
    changed = args.require_version
    if args.base_ref and not re.fullmatch(r"[0-9a-fA-F]{40}", args.base_ref):
        parser.error("--base-ref must be a full Git commit SHA")
    if args.base_ref:
        previous_text = subprocess.run(
            ["git", "show", f"{args.base_ref}:Cargo.toml"],
            check=True, capture_output=True, text=True,
        ).stdout
        previous = package_version(previous_text)
        changed = changed or previous != current

    if changed and not has_release_notes(changelog, current):
        print(
            f"CHANGELOG.md must contain a non-empty '## [{current}]' section "
            "when the Dragon package version changes or a release is published.",
            file=sys.stderr,
        )
        return 1
    print(f"Changelog version check passed (package version {current}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
