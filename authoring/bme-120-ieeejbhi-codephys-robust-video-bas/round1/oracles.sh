#!/bin/bash
set -euo pipefail
w=$(dirname "$(realpath "$0")")
for k in dev fresh unseen holdout qualification postfreeze independent; do
  case "$k" in
   dev) key="";;
   fresh) key=$(cat "$w/validation-seed");;
   qualification) key=$(cat "$w/before/qualification-key");;
   *) key=$(cat "$w/$k-seed");;
  esac
  bash "$w/run.sh" oracle "$k${1:-}" "$key" &
done
wait
