# Role C Final Gate Adjudication Report — `bme-245-pnas-stim1-transmembrane-helix-dim`

- **Verdict**: **`finalized`** (`sol62-medium-unsolved-0of1`, Round 1)
- **Score**: **95 / 100**
- **Subdomain / Stack**: `T05_CSB` / `compbio-gpu` (`gpu_required = false`, CPU offline container with `cpus = 2`, `memory_mb = 4096`)
- **Verified UTC**: `2026-12-31T09:20:49Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Inspection (`gpt-6.2-sol medium`, Round 1)

Inspected trial `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-245-pnas-stim1-trans-r1-a1-1798708238/bme-245-pnas-stim1-transmembrane__J3huFa7` (`result.json`, `trial.log`, `verifier/results.json`, `agent/codex.txt`):

- **Execution Validity**: **PASS**
  - `reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`, `task_checksum = 61e4bc2213f4d1c21d810d328af421fe5ccb97c081c49c5c346097e87c029ab6` (exact match to native Harbor oracle `1.0` and nop `0.0` receipts).
  - Agent ran 37 turns / 26 shell commands inside Docker (`647,536` input tokens, `16,270` output tokens, `5,951` reasoning tokens, `535.54 s` total; agent `374 s`, verifier `139.92 s` with `375.02 MiB` peak VmHWM vs `3072 MiB` budget and `600 s` timeout).
  - Zero Harbor, Docker, proxy, environment, or timeout errors.
- **Verification Breakdown (`74 / 87` passed, `13 / 87` failed)**:
  - Passed **100%** of `integrity` (`5/5`), `interface_probe` (`9/9`), `batch_execution` (`2/2`), `hard_constraints` (`6/6`), and all 13 group limits on `commitment`, `equilibrium`, `split_regret`, and `reactive_coverage` (`52/52`).
  - Failed **all 13 groups** on `neighbor_differences` (edge-increment committor accuracy):
    - `pooled`: `0.003495 > 0.00294` (`-18.89%`)
    - Acquisition regimes (`6/6` failed): `acq_pos_linear` `-26.45%`, `acq_pos_angular` `-19.59%`, `acq_pos_heavy_loss` `-10.22%`, `acq_neg_linear` `-30.62%`, `acq_neg_angular` `-28.29%`, `acq_neg_heavy_loss` `-4.61%`
    - Physical groups (`6/6` failed): `narrow_barrier` `-22.98%`, `competing_channels` `-24.69%`, `anisotropic_diffusion` `-40.80%`, `sparse_exposure` `-35.39%`, `off_center_shooting` `-25.79%`, `combined_stress` `-42.08%`
- **Root Cause — Genuine Modeling & Inference Complexity (Zero Task/Grader Bugs)**:
  - Inspection of `agent/codex.txt` shows `gpt-6.2-sol` implemented a full 1,289-parameter joint L-BFGS-B estimator (420 full-grid free energy parameters + 820 full-grid radial/lateral log-mobility parameters + 40 contact parameters + 9 acquisition parameters) using 2nd-difference smoothing (`1.8, 3.2` on energy; heavy `120, 170` on mobility) with `maxiter=185`.
  - Over-smoothing the mobility fields while leaving high-frequency energy modes under-regularized and collinear with the 4 restraint modes `U` distorted local edge conductances and committor gradients `e_a - e_b`, causing sharpest failures under `anisotropic_diffusion` (`-40.80%`), `sparse_exposure` (`-35.39%`), and `combined_stress` (`-42.08%`).
  - By contrast, the oracle uses a well-conditioned orthogonal Legendre-Fourier spectral basis with exchangeable contact features and coupled exact Fisher scoring over the sparse-LU harmonic committor PDE, passing **87 / 87** checks on Role B's independent blind verifier with `+18.6%` to `+24.1%` headroom on `neighbor_differences` across all 13 groups (`pooled = 0.00230 <= 0.00294`, `+21.8%` headroom) in `54.1 s`.

---

## 2. Final Gate — Full-Text 2025–2026 Paper + Official Repo + Day-1 Anonymity Audit

| Check | Verified Evidence | Status |
|---|---|---|
| Full-text paper (`paper.txt`, `paper.pdf`) | `paper.txt` = `82,286` bytes (`>= 14,000`), `paper.pdf` = `9,703,557` bytes (27 pp., bioRxiv `2025.03.09.638703` / PNAS 2025 `doi:10.1073/pnas.2506516122`) | PASS |
| Official `upstream-repo/` | Present (`https://github.com/bio-phys/aimmd`), `HEAD = c117fa88ae1ae2221c75987ff1dc81e100c1a99e`, verbatim critical-path integration into `core/rcmodel.py`, `core/selector.py`, `core/trainset.py` | PASS |
| `PROVENANCE.md` | Present (`4,985` bytes), documents exact 2025 PNAS/bioRxiv metadata and Paper Sections/Equations ↔ Upstream Repo file mapping | PASS |
| Zero provenance & anonymity leaks in `tasks/` | Independent regex audit across all 18 files in `tasks/bme-245-pnas-stim1-transmembrane-helix-dim/` confirmed **0 leaks** (only standard FSF GPLv3 notice URLs in `core/LICENSE` and GPL headers) | PASS |
| Native Harbor Oracle & NOP receipts | Oracle `1.0` (`87/87`, `54.1 s`, `369.7 MiB` VmHWM) and NOP `0.0` (`32/87`), matching task checksum | PASS |

---

## 3. Conclusion

Task `bme-245-pnas-stim1-transmembrane-helix-dim` is finalized as **`sol62-medium-unsolved-0of1`** with `C-FINAL-DGX.json` written and verified.
