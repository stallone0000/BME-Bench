# Private Round 1 controls

Each folder contains a standalone setup.sh for the authoring Docker wrapper. Invoke it from the authoring directory with `bash run.sh <mode> <mode>`. The archived replay uses `bash run.sh r0_winner archive`. The private wrapper mounts the selected control and verifier read-only and installs only the selected submission. It never mounts the reference solution during control evaluation.

| Mode | Test |
|---|---|
| r0_winner | Exact source replay of the successful trial. See ../r1/replay.py and ../r1/winner.log. |
| strong_competent_baseline | Joint contact, history and source estimation weighted by marginal line variance |
| short_memory | Correlated-noise tracking with a two-trigger impulse approximation |
| decoupled_or_static | Archived reference inverse independently applied at each trigger |
| standalone_bypass | Direct full-model differentiator and joint decoder in an external program |
| nop | Untouched starter |

The complete per-case reports are in each control's verifier.log. The acceptance audit is ../r1/check.py. The separate upstream, normalization and direct decoder checks are in ../r1/audit-locked.log.
