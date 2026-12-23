#!/usr/bin/env bash
# Local launcher for the Linux call transcriber (uses bundled .libs for PortAudio,
# PulseAudio client tools, and the ALSA->PulseAudio plugin).
set -euo pipefail
cd "$(dirname "$0")"

LIB_DIR="$PWD/.libs"
export LD_LIBRARY_PATH="$LIB_DIR/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$LIB_DIR/usr/bin:$PATH"
export ALSA_CONFIG_PATH="/usr/share/alsa/alsa.conf:$LIB_DIR/asound.conf"
export ALSA_PLUGIN_DIR="$LIB_DIR/usr/lib/aarch64-linux-gnu/alsa-lib"

exec "$PWD/.venv/bin/python" -u worker_linux.py "$@"
