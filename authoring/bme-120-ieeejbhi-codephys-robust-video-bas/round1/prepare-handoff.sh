#!/bin/bash
set -euo pipefail
w=$(dirname "$(realpath "$0")")
a=$(dirname "$w")
t=$(dirname "$(dirname "$a")")/tasks/$(basename "$a")
cd "$t"
python3 "$a/manifest-optical.py"
cat >> "$a/PUBLIC-HANDOFF.md" <<'NOTE'

## Round 1 interface review

Use the contract for the three block deadlines, telemetry, calibration units, field replay, pooled and regime checks. The two submission markers retain their original locations. The only fixture exercises the unloaded interface and prints shapes. The public image has no evaluator, keyed sampler, control or reference implementation.
NOTE
sed -n '/^```text$/,/^```$/p' "$a/PUBLIC-HANDOFF.md" | sed '1d;$d' | sha256sum -c -
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$w/release.sha256"
