#!/usr/bin/env bash
set -euo pipefail
umask 0002
export CODEX_HOME="/home/shiqilong/.codex"
export CODEX_AUTH_JSON_PATH="/home/shiqilong/.codex/auth.json"
export BME_CODEX_BIN="/home/shiqilong/.local/bin/codex"
export BME_REAL_CODEX_BIN="/home/shiqilong/.local/share/codex-vendor-0.179.0/bin/codex"
export BME_CODE_MODE_BIN="/home/shiqilong/.local/share/codex-vendor-0.179.0/bin/codex-code-mode-host"
export BME_AGY_BIN="/home/shiqilong/.local/bin/agy"
export BME_CONTROL_PATH="/data/shared/benchmarks/bme-bench/synth/CONTROL.sql.json"
export SHARD_ACCOUNT_TAG="shiqilong"
export SHARD_SELF_QUOTA_ONLY="1"
export SHARD_MAX_USED_PCT="${SHARD_MAX_USED_PCT:-93.0}"
export PATH="/home/shiqilong/.local/bin:/data/shared/envs/harbor-bench/bin:$PATH"
exec /usr/bin/python3 -u /data/shared/benchmarks/bme-bench/synth/bme_synth_worker.py "$@"
