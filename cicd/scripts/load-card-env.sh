#!/usr/bin/env bash
# Load per-card CI environment overrides for a single-runner mixed-GPU host (#756).
#
# A mixed-GPU host (e.g. GTX 1080 Ti sm61 + RTX 3060 sm86) runs one GitHub Actions
# runner carrying all of its card labels so the runner binary itself enforces strict
# one-job-at-a-time execution across every workflow. Shared host settings stay in
# the runner's .env; per-card pins (GPU UUID, k3s Deployment, VRAM ceiling, ports)
# live in ${OLLAMA37_CARDS_DIR:-/etc/ollama37/cards}/${RUNNER_LABEL}.env.
#
# Single-tier hosts (e.g. Tesla K80 sm37) have neither OLLAMA37_CARDS_DIR set nor
# /etc/ollama37/cards present, so this script exits 0 as a no-op.
#
# Once a cards directory is active (OLLAMA37_CARDS_DIR is set, or /etc/ollama37/cards
# exists), the script fails closed on an empty/invalid RUNNER_LABEL, a missing card
# file, or a malformed line so a misconfigured mixed-GPU job can never fall back to
# OLLAMA37_GPU_DEVICES=all or skip GPU yield.
#
# Knobs:
#   OLLAMA37_CARDS_DIR  directory holding <label>.env files (default /etc/ollama37/cards)
#   RUNNER_LABEL        card label for this job (e.g. sm61, sm86)
#   GITHUB_ENV          GitHub Actions environment file to append KEY=VALUE lines to
set -euo pipefail

default_dir="/etc/ollama37/cards"
if [ -n "${OLLAMA37_CARDS_DIR:-}" ]; then
  cards_dir="$OLLAMA37_CARDS_DIR"
elif [ -d "$default_dir" ]; then
  cards_dir="$default_dir"
else
  exit 0
fi

if [ ! -d "$cards_dir" ]; then
  echo "load-card-env: OLLAMA37_CARDS_DIR '$cards_dir' is not a directory" >&2
  exit 1
fi

label="${RUNNER_LABEL:-}"
if [ -z "$label" ]; then
  echo "load-card-env: RUNNER_LABEL is empty while card config dir '$cards_dir' is active" >&2
  exit 1
fi
if [[ ! "$label" =~ ^[A-Za-z0-9._-]+$ ]] || [ "$label" = "." ] || [ "$label" = ".." ]; then
  echo "load-card-env: invalid RUNNER_LABEL '$label'" >&2
  exit 1
fi

env_file="${cards_dir%/}/${label}.env"
if [ ! -f "$env_file" ] || [ ! -r "$env_file" ]; then
  echo "load-card-env: missing or unreadable card config '$env_file'" >&2
  exit 1
fi

if [ -z "${GITHUB_ENV:-}" ]; then
  echo "load-card-env: GITHUB_ENV is unset; cannot export '$env_file'" >&2
  exit 1
fi

lines=()
keys=()
lineno=0
while IFS= read -r raw || [ -n "$raw" ]; do
  lineno=$((lineno + 1))
  line="${raw%$'\r'}"
  # Skip blank lines and comments (optional leading whitespace).
  if [[ "$line" =~ ^[[:space:]]*$ ]] || [[ "$line" =~ ^[[:space:]]*# ]]; then
    continue
  fi
  if [[ ! "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
    echo "load-card-env: malformed line $lineno in '$env_file' (expected KEY=VALUE)" >&2
    exit 1
  fi
  key="${BASH_REMATCH[1]}"
  val="${BASH_REMATCH[2]}"
  # Strip one pair of matching surrounding quotes without shell evaluation.
  if [ "${#val}" -ge 2 ]; then
    first="${val:0:1}"
    last="${val: -1}"
    if { [ "$first" = '"' ] && [ "$last" = '"' ]; } || { [ "$first" = "'" ] && [ "$last" = "'" ]; }; then
      val="${val:1:${#val}-2}"
    fi
  fi
  lines+=("${key}=${val}")
  keys+=("$key")
done < "$env_file"

# Write only after the entire file validates cleanly.
if [ "${#lines[@]}" -gt 0 ]; then
  printf '%s\n' "${lines[@]}" >> "$GITHUB_ENV"
fi

if [ "${#keys[@]}" -eq 0 ]; then
  echo "load-card-env: loaded '$env_file' (0 keys)"
else
  key_list=""
  for k in "${keys[@]}"; do
    key_list="${key_list:+$key_list, }$k"
  done
  echo "load-card-env: loaded '$env_file' (${#keys[@]} keys: $key_list)"
fi
