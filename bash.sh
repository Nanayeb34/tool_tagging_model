#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./bash.sh [kaggle_dataset_id] [destination_dir]
# Defaults:
#   kaggle_dataset_id: mengcius/cinic10
#   destination_dir:   /content/drive/MyDrive/cinic10

DATASET_ID="${1:-mengcius/cinic10}"
DEST_DIR="${2:-/content/drive/MyDrive/cinic10}"

# Optional: provide path to kaggle.json via env var KAGGLE_JSON_PATH
KAGGLE_JSON_SRC="${KAGGLE_JSON_PATH:-}"
if [ -z "$KAGGLE_JSON_SRC" ]; then
  if [ -f "./kaggle.json" ]; then
    KAGGLE_JSON_SRC="./kaggle.json"
  elif [ -f "$HOME/kaggle.json" ]; then
    KAGGLE_JSON_SRC="$HOME/kaggle.json"
  else
    KAGGLE_JSON_SRC=""
  fi
fi

# Configure Kaggle credentials if not already configured
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  if [ -n "$KAGGLE_JSON_SRC" ]; then
    echo "Configuring Kaggle credentials from $KAGGLE_JSON_SRC"
    mkdir -p "$HOME/.kaggle"
    cp "$KAGGLE_JSON_SRC" "$HOME/.kaggle/kaggle.json"
    chmod 600 "$HOME/.kaggle/kaggle.json"
  else
    if [ -z "${KAGGLE_USERNAME:-}" ] || [ -z "${KAGGLE_KEY:-}" ]; then
      echo "ERROR: Kaggle credentials not found."
      echo "- Place kaggle.json in this directory, or"
      echo "- Set KAGGLE_JSON_PATH to your kaggle.json, or"
      echo "- Export KAGGLE_USERNAME and KAGGLE_KEY environment variables."
      exit 1
    fi
  fi
fi

# Ensure Kaggle CLI is installed
if ! command -v kaggle >/dev/null 2>&1; then
  echo "Installing Kaggle CLI..."
  python3 -m pip install --quiet --upgrade pip
  python3 -m pip install --quiet kaggle
fi

# Ensure destination directory exists
mkdir -p "$DEST_DIR"

# Warn if expected Google Drive mount isn't present (typical in Colab)
if [[ "$DEST_DIR" == /content/drive/* ]] && [ ! -d "/content/drive" ]; then
  echo "WARNING: /content/drive not found. If using Colab, mount Drive first:"
  echo "from google.colab import drive; drive.mount('/content/drive')"
fi

# Download and unzip the dataset
echo "Downloading dataset: $DATASET_ID"
echo "Destination: $DEST_DIR"
kaggle datasets download -d "$DATASET_ID" -p "$DEST_DIR" --unzip

echo "Download complete. Listing contents:"
ls -lah "$DEST_DIR" | sed -n '1,200p'


