# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-214-bioinformati-cabs-flex-standalone`)

- **Task ID**: `bme-214-bioinformati-cabs-flex-standalone`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`gpus = 0`, offline CPU)
- **Verdict**: **`ready_for_luna`**
- **Score**: **`96 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict 2025–2026 Full-Text Paper + Official Upstream Repo Verification

| Check | Evidence | Status |
| --- | --- | :---: |
| Publication year in `(2025, 2026)` | `seed_spec.json` records `pub_year: 2026`, venue `Bioinformatics`, DOI `10.1093/bioinformatics/btag876`, arXiv `2606.24487v1` | PASS |
| `paper.pdf` valid PDF on disk | `file -L` confirms `PDF document, version 1.4, 8 page(s)` (`912,846` bytes) | PASS |
| `paper.txt` full text (`>= 14,000` chars) | `19,302` bytes / `295` lines on disk | PASS |
| `PROVENANCE.md` section-to-code mapping | Maps manuscript §§1–5, Fig 1A/1B, and Table 1 to exact upstream files & line ranges (`CABS/utils/utils.py:335-386`, `CABS/core/trajectory.py:77-100,258-290,379-392`, `CABS/analysis/cmap.py:20-52,57-58,96-105,116-127`, `CABS/analysis/cluster.py:8-18,114-120`, `CABS/core/job.py:901,1382-1390,2240-2251,2348`); all verified present in `upstream-repo/` | PASS |
| `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` == `8c2b291bd8276fee1443a7d172bf0eadab759537` (exact match to `seed_spec.json`) | PASS |
| Substantive critical-path integration | Extracted upstream `utils.kabsch`, `utils.ranges`, `Trajectory.superimpose_to`, `ContactMapFactory.{mk_dmtx,mk_cmtx}`, and `Clustering.representatives` execute directly in `pipeline.analyze`; enforced by exact SHA-256 digests, prefix SHA-256 up to `# EDIT BELOW`, and pre/post bytecode anti-monkeypatch snapshots (`ctrl2_standalone_bypass == 0.0`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- Full recursive case-insensitive scan across all 15 files in `tasks/bme-214-bioinformati-cabs-flex-standalone/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **0 hits** for paper title, authors (`Nithin`, `Wroblewski`, `Szukalo`, `Fasemire`, `Kuriata`, `Kurcinski`, `Kolinski`, `Kmiecik`), venue (`Bioinformatics`), DOI (`10.1093`, `btag876`), arXiv (`2606.24487`), upstream package/repo tokens (`cabs`, `cabs-flex`, `cabsflex`, `lcbio`), or `github.com`/`gitlab.com`.
  - **0 hits** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `task.toml` verified: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `gpus = 0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic BME Computation**: Executes genuine coarse-grained Cα protein flexibility analysis grounded in the upstream platform: confidence-weighted proper rigid Kabsch superposition, nonlocal residue-pair contact map construction (`j - i >= 4`, strict `< cutoff`), multi-state restraint-reweighted conformational ensemble reduction (`Clustering.reduce`), and weighted structural/dynamic observable computation (`Trajectory.profiles`: mean conformation `M`, mean Euclidean excursion `A`, full `N x N` displacement covariance `D`, and contact occupancy `H`).
- **Not a Toy / Generic Wrapper**: Requires coupled discrete subset selection (`k` observed conformations from `F <= 300`) and continuous simplex base-population optimization simultaneously accurate under up to `S = 6` competing Boltzmann/restraint reweightings across four distinct nonlinear/second-order structural observables.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets thread env vars, and runs 100% offline.
  - Peak RSS on full 377-check oracle run is `196.85 MiB` (well within `<= 3072 MiB` budget; 15.6× margin).
  - `solution/solve.sh` cleanly injects `solution/profiles.inc` and `solution/reduce.inc` below `# EDIT BELOW` in `trajectory.py` and `cluster.py`; zero access to `/tests/` and zero cheating.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **No Algorithm Recipe Leak**: `instruction.md` and `environment/CONTRACT.md` specify data layouts, physical units (Å, Å²), mathematical observable definitions, tolerance bounds, and the 8 inclusive float64 error limits without leaking any selection/optimization recipe.
- **100% Contract Fairness & Headroom**:
  - Oracle headroom across all 8 quantitative metrics is **+38.2% to +76.7%** (minimum binding headroom `+38.2%` on pooled contact, exceeding the `>= 15%` fairness requirement).
  - Role B's independent prototype solver (`RKHS Frank-Wolfe + 1-swap + L-BFGS`) also passes `377/377` (`reward=1.0`, minimum binding headroom `+17.2%`), proving the problem is cleanly solvable by independent methods.
  - Zero host-load speed scoring; `verify_suite.py` checks only accuracy, invariants, determinism (`<= 1e-12`), and 3 GiB RSS.
- **Verified Discrimination (`b-controls/results/*.json`)**:
  - `ctrl1_nop`: `0.0` (`16/318`)
  - `ctrl2_standalone_bypass`: `0.0` (`4/5`, caught immediately by SHA-256 integrity gate)
  - `ctrl3_decoupled_kmedoids_base`: `0.0` (`339/377`, fails 13 families)
  - `ctrl4a_strong_medoid_reweight` (multi-state PAM k-medoids + exact L-BFGS): `0.0` (`372/377`, fails pooled pos `-28.2%`, pooled con `-16.2%`, worst pos `-17.6%` across `R07`, `R08`, and pooled/worst SLA)
  - `ctrl4b_strong_single_state_coreset` (full coreset on unbiased base only): `0.0` (`336/377`, fails 13 families)
  - `ctrl4c_strong_fps_reweight` (farthest-point sampling + exact L-BFGS): `0.0` (`346/377`, fails 12 families)

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

- **Oracle** (`synth/b-verify-jobs/bme-214-bioinformati-cabs-flex-standalone-oracle/bme-214-bioinformati-cabs-flex-s__Qc6AuqN`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`, `agent_info.name: "oracle"`
  - `verifier/results.json`: `377/377` passed (`0` failed) across all 17 families (`integrity_and_boundary`, `profiles_exact_invariants`, `interface_edges_and_bounds`, `R01`–`R12`, `pooled_and_worst_sla`, `determinism_isolation_and_resources`).
  - Runtime: `18.806 s` (vs `600.0 s` timeout = 31.9× margin); Peak RSS: `196.85 MiB`.
  - Pooled RMSEs: pos `0.01043` (`+51.7%`), exc `0.00907` (`+58.6%`), cov `0.01122` (`+69.2%`), con `0.05615` (`+38.2%`).
  - Worst-regime RMSEs: pos `0.01554` (`+54.3%`), exc `0.01227` (`+66.7%`), cov `0.01498` (`+76.7%`), con `0.06605` (`+56.0%`).
- **NOP** (`synth/b-verify-jobs/bme-214-bioinformati-cabs-flex-standalone-nop/bme-214-bioinformati-cabs-flex-s__bBcN2rW`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`, `agent_info.name: "nop"`
  - `verifier/results.json`: `16/318` passed (`302` failed), runtime `3.069 s`, peak RSS `55.02 MiB`.

---

## 6. Independent Ground-Truth Spot-Checks (`tests/verify_suite.py` vs `CONTRACT.md`)

1. **SHA-256 & Immutable Prefix Alignment**: Verified all 3 immutable file SHA-256 hashes (`pipeline.py`, `utils.py`, `cmap.py`) and both prefix byte counts/SHA-256 hashes (`cluster.py[:1128]`, `trajectory.py[:2594]`, each ending cleanly with `    # EDIT BELOW\n`) match the starter workspace exactly.
2. **Exhaustive Contract Bound & Precondition Audit Across All 296 Test Cases** (8 edge cases + 288 regime trajectories):
   - Verified 100% satisfy `8 <= N <= 80`, `1 <= R <= 4`, `1 <= T <= 100`, `6 <= F <= 300`, `2 <= S <= 6`, `3 <= k <= min(40, F - 1)`, positive `confidence`, positive `base` summing to `1.0`, positive `bias` containing an exact all-ones row, positive `cutoff`, and well-conditioned denominators (`min V = 0.3592`, `min J = 0.2136`).
3. **Bit-Exact Agreement Between Upstream Pipeline and Independent Verifier Reference**:
   - Across all 296 cases, `max |env_align - ref_align| == 0.0` and `max |env_contacts - ref_contacts| == 0.0` (0 contact mismatches).
   - *Non-blocking note*: In `edge_exact_cutoff_equality`, centered Kabsch alignment on `ref6` perturbs `dist(0, 4)` by `-2 ULP` (`5.9999999999999982 < 6.0`), so both immutable `ContactMapFactory` and `ref_contacts` identically produce `1.0` rather than exercising the `== 6.0 -> 0.0` branch. Because both sides agree bit-for-bit and `ContactMapFactory` is immutable, this causes zero fairness or verification defect.
4. **Observable Formulas & Excursion-vs-RMSF Check**: Confirmed `ref_observables` and `profiles_excursion_vs_rmsf` exactly match `CONTRACT.md` (mean Euclidean norm `A`, full population-normalized `N x N` covariance `D` without `/3` or Bessel correction, and per-state recentering).

---

## 7. Final Decision

All mandatory authenticity, grounding, anonymity, anti-shortcut, fairness, discrimination, and Harbor 0.28.0 receipt checks pass with **0 defects** and score **96 / 100**. Approved as **`ready_for_luna`**.
