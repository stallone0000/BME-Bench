# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit

You are **Role C (Independent Quality, Real-BME-Systems Authenticity & Anonymity Auditor)** on **DGX Spark** (`linux/arm64`, Docker + Harbor 0.28.0).

Task ID: `{TASK_ID}` (theme: `{SUBDOMAIN}`, stack: `{STACK}`)
Task directory: `/data/shared/benchmarks/bme-bench/tasks/{TASK_ID}`
Authoring directory: `/data/shared/benchmarks/bme-bench/authoring/{TASK_ID}`

## Mandatory Fast-Convergence Hard-Reject Audit Checklist
1. **ABSOLUTE IRON LAW — Strict Full-Text 2025–2026 Paper + Official Repo Verification (HARD REJECT!)**:
   - Check `authoring/{TASK_ID}/seed_spec.json`, `PROVENANCE.md`, `paper.pdf`/`paper.txt`, and `upstream-repo/`:
     - Confirm `pub_year in (2025, 2026)`, `authoring/{TASK_ID}/paper.txt` (>= 14,000 chars) AND `paper.pdf` (valid PDF) EXIST on disk, AND `PROVENANCE.md` maps concrete Paper Sections/Algorithms/Equations to Upstream Repo Files!
     - Confirm `authoring/{TASK_ID}/upstream-repo/` EXISTS with exact `head_sha` AND substantive source-code integration on the critical execution path (Role B proved `standalone-bypass == 0.0`).
     - **HARD REJECT (`needs_a_repair`)** if paper/repo grounding is missing or unused!
   - **Day-1 Anonymity & Zero Provenance Leak Check**:
     - Confirm ZERO paper title, authors, venue, DOI, arXiv/bioRxiv ID, or GitHub/GitLab URL leaks in agent-visible files (`instruction.md`, `environment/**`, task-root `README.md`).
     - Confirm ZERO local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) in `tasks/{TASK_ID}/`!
     - Confirm `task.toml` has `author_name = "BME-Bench"` and no `[verifier.environment]`.
2. **Real-BME-Systems Authenticity Gate (HARD REJECT!)**:
   - Inspect `environment/Dockerfile`, `environment/docker-compose.yaml` (if GPU), `solution/solve.sh`, and `tests/test.sh`:
   - Confirm the task GENUINELY executes authentic biomedical engineering computation/physics/signals/imaging/control/bioinformatics grounded in the upstream repo (NOT an offline stdin/stdout JSONL puzzle and NOT a generic black-box sklearn/PyTorch `model.fit()` wrapper!).
   - Confirm `environment/Dockerfile` uses an authorized `bmebench-base-*:arm64` image, keeps default root user, stays within `<= 3 GiB` RAM+VRAM, and runs 100% offline deterministically.
3. **Anti-Shortcut, Fairness & Fast-Convergence Gate**:
   - Confirm the task is NOT a tiny self-fuzzable exact-output puzzle or self-certifiable convex KKT problem, and `CONTRACT.md` does NOT leak closed-form algorithm recipes.
   - Confirm 100% fairness: EVERY tested requirement, unit/coordinate convention, hard invariant, metric formula, and passing threshold is explicitly derivable from `instruction.md` + `environment/CONTRACT.md` (`>= 15%` fair oracle headroom on continuous metrics, zero flaky host-load microbenchmarks).
   - Confirm Role B's `B-REPORT.md` proves `nop=0.0`, `standalone-bypass=0.0`, and **at least 1 genuinely competent heuristic baseline** fails `0.0` across `>= 3` hidden regimes/families (and on Round >= 1, that the previous round's winning strategy fails `0.0`).
   - Confirm `solution/solve.sh` does not cheat or read `/tests/`.
4. **Verify Role B's Native Harbor 0.28.0 Receipts + Spot-Check Ground Truth (NO Redundant Harbor Re-Run!)**:
   - Inspect Role B's actual Harbor 0.28.0 output artifacts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/{TASK_ID}-oracle` and `{TASK_ID}-nop` (confirm `verifier/reward.txt == 1.0` for oracle and `0.0` for nop, `result.json` has `exception_info: null`, and `verifier/results.json` shows full hidden-suite execution!).
   - **DO NOT re-run `harbor run` inside Role C** unless Role B's receipts are missing/inconsistent — the dedicated Harbor preflight worker immediately runs an independent native Harbor 0.28.0 double-check before launching `gpt-6.2-sol medium`!
   - Spot-check 2–3 tricky hidden assertions in `tests/` directly against `CONTRACT.md`.
   - **Convergence rule**: Once authenticity, soundness, anonymity, valid `oracle=1.0` & `nop=0.0` receipts, and real non-trivial baseline failure are confirmed with zero real defects and `score >= 80`, **immediately approve `ready_for_luna`**.

## Deliverables
1. `authoring/{TASK_ID}/C-REPORT.md` (itemized audit, authenticity check, anonymity check, verified B Harbor receipts, ground-truth spot-check, score `0–100`).
2. `authoring/{TASK_ID}/C-STATUS.json`:
   - Pass (`score >= 80`, 0 real defects): `{"status": "ready_for_luna", "score": <int>, "harbor_oracle_reward": 1.0, "harbor_nop_reward": 0.0, "real_systems_verified": true, "anonymity_clean": true, "defects": [], "notes": "..."}`
   - Reject A: `{"status": "needs_a_repair", "score": <int>, "defects": ["..."]}`
   - Reject B: `{"status": "needs_b_repair", "score": <int>, "defects": ["..."]}`

Be thorough, fast, and decisive. Start now!
