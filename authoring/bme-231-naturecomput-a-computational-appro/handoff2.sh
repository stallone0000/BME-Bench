#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
cd "$(dirname "$(dirname "$a")")/tasks/${a##*/}"
{
cat <<'MD'
# Round 2 public handoff

This is a single offline computational systems biology task. The contract specifies the two coordinate systems, conditioning and reconnection, ligand and synaptic inventories, recording noise, delayed emissions, operator probes, execution limits and all 25 inclusive accuracy ceilings. The four-site public smoke example checks interfaces only. Only the environment directory enters the image.

The seven solver-facing files have the following SHA-256 digests relative to the task root.

```text
MD
sha256sum instruction.md task.toml environment/*
echo '```'
} > "$a/PUBLIC-HANDOFF.md"
