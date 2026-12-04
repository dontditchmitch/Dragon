#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
command -v cargo >/dev/null 2>&1 || { echo "Cargo not found; install Rust using rustup." >&2; exit 1; }
cargo build --release
BIN="./target/release/dragon"
[[ -x "$BIN" ]] || { echo "Executable missing: $BIN" >&2; exit 1; }
read -r -p "Enable portable mode (store data beside executable)? [y/N] " answer
if [[ "$answer" =~ ^[Yy]$ ]]; then touch "./target/release/portable"; else rm -f "./target/release/portable"; fi
exec "$BIN"
