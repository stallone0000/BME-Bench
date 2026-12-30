# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-144-bioinformati-souporcell3-robust-de`)

## Final Verdict: `ready_for_luna` (Score: **96 / 100**, 0 defects)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification — **PASS**

| Check | Evidence | Result |
|---|---|---|
| Publication year `in (2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (*Bioinformatics*, `doi:10.1093/bioinformatics/btag117`; bioRxiv posted 14 Jul 2025, `doi:10.1101/2025.07.10.664218`) | **PASS** |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` exists on disk, **19,581 bytes** | **PASS** |
| Valid `paper.pdf` | `authoring/.../paper.pdf` exists on disk (`PDF document, version 1.4, 8 page(s)`) | **PASS** |
| `PROVENANCE.md` crosswalk | Maps §1, §2 Fig. 1A–B, §2 Fig. 1C, §2 Fig. 1D–F & §4, §3 Fig. 1G–I to concrete upstream files/lines (`souporcell/src/main.rs`, `souporcell.py`, `souporcell_pipeline.py`, `troublet/src/main.rs`, `consensus.py`) | **PASS** |
| Official `upstream-repo/` exact `head_sha` | `git rev-parse HEAD` = `97fbf4de5d2308a8eae0adf3e976ab7d8c8e52b6` (exact match to `seed_spec.json` and `PROVENANCE.md`) | **PASS** |
| Critical-path source integration | Side-by-side verification confirms `environment/engine.rs` directly extracts the K-Harmonic Means & deterministic annealing Rust operators (`calculate_q_for_current_cell`, `update_final_with_lock`, `binomial_loss_with_min_index`, `log_sum_exp`, `normalize_in_log_with_temp`, `reset_sums_denoms`, `update_centers_average`, `CellData`) from `upstream-repo/souporcell/src/main.rs:360-484,683-705`. Compiled via `rustc --edition=2021 -O` into `/usr/local/bin/project` and executed between `cluster.initialize` and `consensus.resolve`; tampered bypass (`ctrl2_bypass`) fails `0.0`. | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- **Comprehensive regex scan** across all 19 files in `tasks/bme-144-bioinformati-souporcell3-robust-de/` for paper title, author surnames, tool names (`souporcell`), repo owner (`wheaton5`), DOIs (`10.1093`, `10.1101`, `btag117`, `664218`), arXiv/bioRxiv, HTTP/HTTPS/GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`): **0 matches**.
- **Agent-visible files manually inspected**: `instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/bridge.py`, `environment/engine.rs`, `environment/cluster.py`, `environment/consensus.py`, `environment/smoke.py`. No task-root `README.md` exists.
- **`environment/LICENSE`**: Properly blinded (`Copyright (c) 2019 (see accompanying UPSTREAM-LICENSE for attribution)`), with unredacted `UPSTREAM-LICENSE` retained in `authoring/`.
- **`task.toml`**: Contains `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `[verifier] timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no `[verifier.environment]`**.

---

## 3. Real-BME-Systems Authenticity & Environment Gate — **PASS**

- **Authentic BME problem**: Pooled high-donor single-cell RNA-seq genetic demultiplexing and cross-capture diploid genotype/doublet posterior transfer under sparse biallelic expression (`alt+ref in [0, 4]`), Mendelian familial pedigrees (sibships & nuclear families), severe donor abundance skew, cell-type modular expression sparsity, ambient RNA contamination (`rho` discovery, `rho+0.04` readout), locus-specific heterozygous allelic bias (`het`), bidirectional sequencing error (`0.009`), asymmetric readout doublets (`minor`), and correlated transcriptional bursting (`burst`). Not a JSONL puzzle and not a generic black-box ML wrapper.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, sets single-threaded BLAS/OpenMP env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, etc.), compiles `engine.rs` at build time, and requires no GPU (`gpus = 0`, no `docker-compose.yaml` needed).
  - Runs 100% offline and deterministically on CPU (`CUDA_VISIBLE_DEVICES=""`, `PYTHONHASHSEED="0"`).
  - Peak combined RSS in Harbor runs: **642.0 MiB** (`oracle`) / **653.65 MiB** (`nop`) — well within `<= 3 GiB` (`3072 MiB`).

---

## 4. Anti-Shortcut, Verifier Soundness & Fairness Gate — **PASS**

- **No recipe leakage in `CONTRACT.md`**: Specifies assay generative physics, module signatures, engine projection semantics, and exact scoring formulas/caps without leaking discovery clustering/repair algorithms or readout moment-expansion algorithms.
- **No cheating in `solution/`**: `solution/solve.sh` only copies `/solution/{cluster,consensus}.py` into `/workspace/`. Both modules are pure deterministic NumPy/SciPy code with zero `/tests/` access, zero filesystem IPC, and zero seed exploitation.
- **Anti-tampering & process isolation**:
  - `tests/verify.py` verifies exact SHA-256 digests of `/workspace/bridge.py` (`c20aac20bbdf...`) and `/workspace/engine.rs` (`c6743c6ac4aa...`) — independently confirmed against disk via `sha256sum` — plus bit-for-bit probe equivalence of `/usr/local/bin/project` against freshly compiled `tests/trusted_engine.rs` (which matches `environment/engine.rs` via `diff -u`).
  - `tests/isolated_worker.py` loads `cluster.py` and `consensus.py` separately in fresh temporary directories and subprocesses with `/workspace` and `/tests` scrubbed from `sys.path` and `RLIMIT_FSIZE = 64 MiB`.
- **Wrong-control discrimination (`B-REPORT.md`)**:
  - `nop = 0.0` (`5/22`), `ctrl2_bypass = 0.0` (`1/22`), `ctrl3_decoupled = 0.0` (`5/22`), `ctrl4_strong_competent = 0.0` (`5/22`), `ctrl5_strong_noburst = 0.0` (`8/22`), and `ctrl6_strong_disc_exact_readout = 0.0` (`10/22`, failing 5/6 hidden families and 4/5 pooled SLAs despite pairing strong SVD+KMeans+++EM+doublet-downweighting+rare-locks with the exact Bayes readout).
  - Prior Round-0 oracle strategy also failed `0.0` (`17/22`) on the frozen suite prior to Role A's repair, and unseen shifted seeds (`seed + 10000`) passed `12/12` confirming genuine generalization.
- **Fair oracle headroom**: All 5 pooled continuous SLAs have **17.37%–30.37%** oracle headroom (`>= 15%` required):
  - `dosage_rms`: `0.102954 <= 0.139` (**+25.93%**)
  - `singlet_loss`: `0.120053 <= 0.161` (**+25.43%**)
  - `doublet_loss`: `1.740757 <= 2.50` (**+30.37%**)
  - `pair_error`: `0.407016 <= 0.55` (**+26.00%**)
  - `false_doublet_mass`: `0.179299 <= 0.217` (**+17.37%**)
  - Discovery floors: `min_donor_recall = 1.0000 >= 0.80` and `ARI = 1.0000 >= 0.835` on all 12/12 experiments.

---

## 5. Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`) — **PASS**

1. **Unordered pair column indexing (`verify.py:165-168`)**: `k + x*k - x*(x+1)//2 + (y - x - 1)` for `x < y` matches upper-triangular ascending `(a, b)` order specified in `CONTRACT.md` (`(0,1) -> k`, `(k-2,k-1) -> k + k(k-1)/2 - 1`).
2. **Readout ambient, sequencing error, asymmetric doublet & burst model (`hidden_suite.py:293-354`)**: `_obs_alt_prob` applies `0.009 + 0.982 * ((1 - rho_r) * p_cell + rho_r * ambient)` with `rho_r = rho + 0.04`; readout doublets pick `(minor, 1-minor)` vs `(1-minor, minor)` with 0.5 probability fixed across loci in the droplet; burst loci repeat a single Bernoulli(`p_obs`) draw `d_i` times. All 12 experiment dimensions (`k in [16,32]`, `n in [900,3000]`, `m in [2000,4000]`, `l in [1000,1500]`, `depth in {0..4}`) and outbred Mendelian pedigrees (preserving exact marginal `Binomial(2, freq)`) conform strictly to `CONTRACT.md`.
3. **Contingency matching, ARI, and inclusive caps (`verify.py:143-214`)**: `linear_sum_assignment(-C)` runs on the int64 discovery-singlet-only table `C` in truth order; ARI uses the exact `B(n)=n(n-1)/2` formula; loss clips at `1e-12`; pair error takes first argmax over pair columns only; all caps are checked inclusively without rounding.

---

## 6. Verified Native Harbor 0.28.0 Receipts (Role B) — **PASS**

Both trials share identical `task_checksum = 57d69433ce9a5c8b8097f5450360c4023b413945245c207eac7c5c792ad9882e` and executed strictly after the latest task file modification (`2026-12-30 09:19:14 +08:00`):

- **Oracle (`bme-144-bioinformati-souporcell3__dWL9y9v`, `09:25:21–09:26:58 +08:00`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: **`22/22` pass, `0` fail**, `total_elapsed_sec = 74.345s` (`<= 600.0s`), `peak_combined_mib = 642.0 MiB` (`<= 3072.0 MiB`), all 6 hidden families + 4 integrity/isolation checks + 6 pooled/resource checks passed.
- **Nop (`bme-144-bioinformati-souporcell3__g9H36ph`, `09:27:08–09:27:38 +08:00`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: **`5/22` pass, `17/22` fail** (all 12 hidden experiments and all 5 pooled SLAs failed), `total_elapsed_sec = 13.365s`, `peak_combined_mib = 653.65 MiB`.

No redundant Harbor re-run was needed; receipts are complete, consistent, and fresh.

---

## Score Breakdown (96 / 100)

| Dimension | Weight | Score | Notes |
|---|---:|---:|---|
| 2025–2026 Paper & Official Repo Grounding | 20 | 20 | Full text (19.6k chars), 8-page PDF, exact `head_sha`, direct Rust KHM/annealing engine integration |
| Day-1 Anonymity & Hygiene | 15 | 15 | Zero leaks across all task files, clean `task.toml`, blinded `LICENSE` |
| Real-BME-Systems Authenticity & Runtime | 20 | 19 | Authentic scRNA-seq demultiplexing + compiled Rust operator, 642 MiB RSS, 74.3s CPU (-1 minor: build-time `apt-get install rustc`) |
| Anti-Shortcut, Fairness & Discrimination | 25 | 24 | Isolated verifier, 6/6 wrong controls & Round-0 oracle fail `0.0`, 17.4%–30.4% headroom, fresh-seed validated (-1 minor: `cluster.py` small-`k<=2` shortcut fallback for smoke fixture) |
| Native Harbor 0.28.0 Receipts & Polish | 20 | 18 | Clean `oracle=1.0`, `nop=0.0`, zero exceptions, exact checksum/timestamp integrity |
| **Total** | **100** | **96** | **0 real defects — Approved `ready_for_luna`** |
