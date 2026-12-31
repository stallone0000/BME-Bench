#!/bin/bash
set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
cd "$(dirname "$(dirname "$a")")/tasks/$(basename "$a")"
{
cat <<'EOF'
# Round 2 public handoff

Build the environment on the local ARM64 physics and robotics base. The workspace provides the masked navigation loop, variable-length collation, goal and action modules, causal load interface and an idealized singleton smoke test. The simulated task combines prefix-only vision with independent calibration recordings and live wrist loading. The evaluator commits guidance before the first load and each action before the next load.

CONTRACT.md specifies the physical frames, time conventions, input availability, API, action replay, resource and motion bounds, integration tests, aggregation and six pooled and per-fixture score ceilings. The agent edits both named modules and may add helpers. The only public test is python3 smoke.py. It checks the interface without scoring.

The following SHA-256 inventory is relative to the task root.

```text
EOF
sha256sum environment/* instruction.md task.toml
echo '```'
} > "$a/PUBLIC-HANDOFF.md"
