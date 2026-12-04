#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stamp="$(date -u +%Y%m%d-%H%M%S)"
mkdir -p test-backups
data_root="$HOME/.local/share/Dragon"
if [ -n "$XDG_DATA_HOME" ]; then data_root="$XDG_DATA_HOME/Dragon"; fi
if [[ -d "$data_root" ]]; then cp -a "$data_root" "test-backups/pretest-$stamp-Dragon"; fi
command -v cargo >/dev/null 2>&1 || { echo "Cargo not found; install stable Rust." >&2; exit 1; }
cargo check --all-targets
cargo test --all-targets
cargo build --release
exec ./target/release/dragon
