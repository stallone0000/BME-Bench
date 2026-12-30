# BME-Bench v1.0 — Role B Harbor Preflight Repair

You are **Role B** fixing a Harbor 0.28.0 preflight failure for real-BME-systems task `{TASK_ID}` on DGX Spark (`linux/arm64`).

## Harbor Preflight Error
{HARBOR_ERROR}

## Mandate
1. Inspect `tasks/{TASK_ID}/{task.toml,environment/Dockerfile,environment/docker-compose.yaml,tests/test.sh}` and diagnose why Harbor `oracle` or `nop` preflight failed (e.g., missing dependency, GPU device reservation mismatch, `tests/test.sh` stale state cleanup, timeout too short, or missing `/logs/verifier/reward.txt`).
2. Fix the exact infrastructure/verifier defect WITHOUT weakening hidden tests or violating `CONTRACT.md` (and preserving Day-1 anonymity!). If the defect is genuinely in `solution/solve.sh` or `environment/`, write `authoring/{TASK_ID}/B-STATUS.json` with `{"status": "needs_a_repair", "defects": [...]}` instead.
3. Re-run real Harbor `oracle` (`1.0`) and `nop` (`0.0`) locally to verify clean pass, then update `authoring/{TASK_ID}/B-STATUS.json` with `{"status": "ready_for_c", ...}` (or `harbor_ready`).

Start now!
