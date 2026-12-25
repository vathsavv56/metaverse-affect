#!/usr/bin/env bash
# Download the SraVaani 1.0 Q8_0 GGUF and import it into the local Hex app.
#
# Idempotent: re-running skips the import when Hex already knows the model,
# reuses a cached GGUF, and prints the resulting Hex model id.
#
# Usage:
#   bash speech_router/scripts/setup_hex_sravaani.sh
#
# Environment overrides:
#   HEX_BIN                 Hex CLI executable (default: `hex` on PATH)
#   AFFECTAR_CACHE_DIR      Cache directory (default: ~/.cache/affectar)
#   SRAVAANI_MODEL_NAME     Display name in Hex (default: SraVaani-Q8)
#   SRAVAANI_MODEL_URL      Download URL (default: the HF resolve URL below)
set -euo pipefail

MODEL_URL="${SRAVAANI_MODEL_URL:-https://huggingface.co/V3SPER/sravaani-1.0-gguf/resolve/main/sravaani-1.0-Q8_0.gguf}"
CACHE_DIR="${AFFECTAR_CACHE_DIR:-$HOME/.cache/affectar}"
MODEL_PATH="$CACHE_DIR/sravaani-1.0-Q8_0.gguf"
MODEL_NAME="${SRAVAANI_MODEL_NAME:-SraVaani-Q8}"
EXPECTED_MODEL_ID="custom-4d5a80ac254fcd52"

die() { echo "error: $*" >&2; exit 1; }

is_gguf() {
  [[ -f "$1" ]] && [[ "$(head -c 4 "$1" 2>/dev/null || true)" == "GGUF" ]]
}

# --- 1. Locate the Hex CLI ---------------------------------------------------
if [[ -z "${HEX_BIN:-}" ]]; then
  if command -v hex >/dev/null 2>&1; then
    HEX_BIN="hex"
  elif [[ -n "${APPDATA:-}" && -x "$APPDATA/hex/bin/hex.com" ]]; then
    HEX_BIN="$APPDATA/hex/bin/hex.com" # Git Bash / MSYS on Windows
  else
    die "Hex CLI not found. Add 'hex' to PATH or set HEX_BIN to the executable (for example %APPDATA%\\hex\\bin\\hex.com on Windows)."
  fi
fi
if ! "$HEX_BIN" --version >/dev/null 2>&1; then
  die "Hex CLI '$HEX_BIN' could not be run. Check HEX_BIN or add Hex to PATH."
fi

# --- 2. Skip everything when Hex already has the model -----------------------
# `hex model list --json` reads the local model store without starting Hex.
list_output="$("$HEX_BIN" model list --json 2>/dev/null || true)"
if printf '%s\n' "$list_output" | grep -Eq "\"id\"[[:space:]]*:[[:space:]]*\"$EXPECTED_MODEL_ID\""; then
  echo "SraVaani is already registered in Hex; skipping download and import."
  echo "SraVaani model ready. Model id: $EXPECTED_MODEL_ID"
  exit 0
fi

# --- 3. Download the GGUF into the cache (unless a valid copy exists) --------
mkdir -p "$CACHE_DIR"
if is_gguf "$MODEL_PATH"; then
  echo "Using cached GGUF: $MODEL_PATH"
else
  command -v curl >/dev/null 2>&1 || die "curl is required to download the model."
  tmp="$MODEL_PATH.part"
  rm -f "$tmp"
  echo "Downloading SraVaani Q8_0 GGUF (this can take a while) from Hugging Face..."
  if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "$tmp" "$MODEL_URL"; then
    rm -f "$tmp"
    die "download failed: $MODEL_URL"
  fi
  if ! is_gguf "$tmp"; then
    rm -f "$tmp"
    die "downloaded file is not a GGUF file (bad URL or interrupted download)."
  fi
  mv -f "$tmp" "$MODEL_PATH"
  echo "Saved $MODEL_PATH"
fi

# --- 4. Import into Hex -------------------------------------------------------
# Hex copies the GGUF into its own model store and prints the resulting model id.
echo "Importing into Hex as '$MODEL_NAME'..."
set +e
import_output="$("$HEX_BIN" model import "$MODEL_PATH" --name "$MODEL_NAME" 2>&1)"
import_status=$?
set -e

model_id="$(printf '%s\n' "$import_output" | grep -Eo 'custom-[0-9a-f]{8,}' | head -n 1 || true)"

if [[ $import_status -ne 0 ]]; then
  if printf '%s\n' "$import_output" | grep -qiE 'already[[:space:]]+(exists|imported|present|registered)'; then
    echo "Hex reports the model is already imported; reusing it."
  else
    printf '%s\n' "$import_output" >&2
    die "hex model import failed (exit code $import_status)."
  fi
fi

if [[ -z "$model_id" ]]; then
  model_id="$EXPECTED_MODEL_ID"
fi

if [[ "$model_id" != "$EXPECTED_MODEL_ID" ]]; then
  echo "note: Hex reported model id '$model_id' (expected '$EXPECTED_MODEL_ID')."
  echo "      Start the router with HEX_INDIC_MODEL=$model_id if they differ."
fi

echo "SraVaani model ready. Model id: $model_id"
