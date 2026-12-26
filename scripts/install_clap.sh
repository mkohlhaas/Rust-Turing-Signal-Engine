#!/usr/bin/env bash
# Install the compiled CLAP plugin to ~/.clap/TuringSynth.clap
# Usage: ./scripts/install_clap.sh [--release|--debug]

set -euo pipefail

PROFILE="release"
if [[ "${1:-}" == "--debug" ]]; then
  PROFILE="debug"
fi

TARGET_DIR="target/$PROFILE"
SOURCE_LIB="$TARGET_DIR/libturing_dsp.so"
DEST_DIR="$HOME/.clap"
DEST_LIB="$DEST_DIR/TuringSynth.clap"
DEST_LIB_LOWER="$DEST_DIR/turingsynth.clap"

if [[ ! -f "$SOURCE_LIB" ]]; then
  echo "Error: $SOURCE_LIB not found. Run: cargo build --$PROFILE" >&2
  exit 1
fi

mkdir -p "$DEST_DIR"
cp "$SOURCE_LIB" "$DEST_LIB"
cp "$SOURCE_LIB" "$DEST_LIB_LOWER"
echo "Installed CLAP plugin: $DEST_LIB"
echo "Installed CLAP plugin: $DEST_LIB_LOWER"
