#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stamp="$(date -u +%Y%m%d-%H%M%S)"
mkdir -p test-backups
data_root="$HOME/.local/share/Dragon"
xdg_data_home="$(printenv XDG_DATA_HOME || true)"
if [[ -n "$xdg_data_home" ]]; then data_root="$xdg_data_home/Dragon"; fi
if [[ -d "$data_root" ]]; then
  echo "Backing up existing Dragon data. Close Dragon first for a consistent copy."
  cp -a "$data_root" "test-backups/pretest-$stamp-Dragon"
fi
command -v cargo >/dev/null 2>&1 || { echo "Cargo not found; install stable Rust." >&2; exit 1; }
cargo check --all-targets
cargo test --all-targets
cargo build --release
exec ./target/release/dragon
