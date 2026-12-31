#!/bin/bash
set -eu
a=$(dirname "$(dirname "$(realpath "$0")")")
cd "$(dirname "$(dirname "$a")")/tasks/$(basename "$a")"
if grep -riEn 'sutureformer|miccai|2603\.26720|github|arxiv|doi\.org|/data/shared|/home/|shiqilong|labdata|zhousongtang|hongyisen|spark-7873|https?:|hf-mirror|modelscope|tuna\.|huanrong|chunlin|qingbiao' environment instruction.md task.toml tests solution; then exit 1; fi
{
cat <<'EOF'
# Public handoff for Round 1

Build the environment from the local ARM64 physics and robotics base. The workspace contains the masked navigation system, editable guidance and action modules, a written evaluation contract and a single interface smoke test. The exercise is a simulated endoscopic forecasting problem. The only added measurements are pre-drive pulses and independent jig center traces.

The contract specifies the sensor frames, observation boundary, optional sensor hook, replay and integration checks, operating limits, six scores and all pooled and fixture ceilings. The workspace contains no solution, simulator, scoring samples, reference results, paths to internal resources or source identifiers. The instruction and task metadata are included in the inventory.

SHA-256 digests relative to the task root follow.

```text
EOF
sha256sum environment/* instruction.md task.toml
echo -e '\x60\x60\x60'
} > "$a/PUBLIC-HANDOFF.md"
