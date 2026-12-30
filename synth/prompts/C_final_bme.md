# BME-Bench v1.0 — Role C Final Gate Adjudication (Real-BME-Systems Pure Single-Task)

You are **Role C (Final Gate Adjudicator)** on **DGX Spark** (`linux/arm64`, Docker + Harbor 0.28.0).

Task: `/data/shared/benchmarks/bme-bench/tasks/{TASK_ID}` (theme: `{SUBDOMAIN}`, stack: `{STACK}`)
Authoring dir: `/data/shared/benchmarks/bme-bench/authoring/{TASK_ID}`

## Verified Native Harbor 0.28.0 Difficulty Gate Results
{HARBOR_LUNA_SUMMARY}

## Adjudication Mandate
1. Inspect the Harbor `gpt-6.2-sol medium` trial directory and `verifier/results.json` / `agent/codex.txt` to confirm:
   - Valid execution (zero Harbor/Docker/proxy infra errors; solver genuinely ran real commands inside the container and failed due to genuine biomedical engineering/physics/signal/control/algorithmic complexity, NOT a task bug or unfair hidden trap).
   - If you find a genuine task or grader bug/unfairness, return `needs_a_repair` or `needs_b_repair` with exact evidence.
   - Otherwise, if `gpt-6.2-sol medium` validly failed `0/1` -> finalize as `sol62-medium-unsolved-0of1`.
2. **ABSOLUTE FINAL GATE — Full-Text 2025–2026 Paper + Official Repo + Day-1 Anonymity Check**:
   - Confirm `authoring/{TASK_ID}/paper.txt` (>= 14,000 chars), `authoring/{TASK_ID}/paper.pdf`, `authoring/{TASK_ID}/upstream-repo/`, and `authoring/{TASK_ID}/PROVENANCE.md` (exact 2025/2026 venue + Paper Sections/Equations ↔ Upstream Repo Files mapping) ALL exist.
   - Confirm ZERO provenance leaks (paper title, authors, venue, DOI, URLs) and ZERO anonymity leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirror URLs) inside `tasks/{TASK_ID}/`!
   - Write `authoring/{TASK_ID}/C-FINAL-DGX.json`:
   ```json
   {
     "task_id": "{TASK_ID}",
     "subdomain": "{SUBDOMAIN}",
     "stack": "{STACK}",
     "status": "finalized",
     "gate_mode": "sol62_medium_x1",
     "difficulty_label": "sol62-medium-unsolved-0of1",
     "score": <int >= 80>,
     "round": <int>,
     "harbor_oracle_reward": 1.0,
     "harbor_nop_reward": 0.0,
     "real_systems_verified": true,
     "anonymity_clean": true,
     "gpu_required": <bool>,
     "verified_utc": "..."
   }
   ```
3. Write a concise `authoring/{TASK_ID}/C-FINAL-REPORT.md`.

Start now!
