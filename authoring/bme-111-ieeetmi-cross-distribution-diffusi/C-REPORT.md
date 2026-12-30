# Role C independent audit

**ready_for_luna · 96/100 · zero task defects**

Task `bme-111-ieeetmi-cross-distribution-diffusi` passes all gates. The evidence covers a CPU phantom benchmark. The score reflects the limited range of phantom anatomy and sampled memory measurements.

## 1. Paper and official implementation

- Seed year 2026 agrees with the repository citation and DOI 10.1109/TMI.2026.3687173. Both linked files resolve. PDF inspection confirmed a 17-page PDF 1.7 with matching title and authors. The text has 84,137 characters and includes Algorithm 1. The paper names Graeme-Lee/CDPIR, matching the Git origin. Clean checkout HEAD matches the seed exactly at `fdb1e51f4750281112ca4e833fde4c2a5f1c122b`.
- Checked PROVENANCE.md against II.A (1) and leapCT.py, II.B–D (2–10) and the model and transport path, and II.E Algorithm 1 and transport_folder/transport.py line 159. Reproducing the documented source transformations in memory gave byte-identical models.py and path.py.
- The verifier calls Sampler.advance after each update. Frozen conditional and null inference, guidance and ICPlan velocity-to-score conversion affect the next input and the final scored image. This is substantive reuse. The small synthetic prior, exact ray matrices, paired sections and detector calibration are disclosed adaptations.

## 2. Anonymity and environment

- All 13 public handoff digests, four test digests and six fixed runtime digests matched. Scanned instruction.md and environment including binary weights for citation, title, author, venue, identifiers and links. No matches. No root README exists. The entire task tree was clean for all listed private strings and mirrors. TOML credits BME-Bench and has no verifier.environment.
- Docker uses the seed-authorized bmebench-base-imaging-gpu:arm64. Verified arm64 and UID 0. The worker drops to UID 65534. The declared task uses two CPUs and zero GPUs, so GPU Compose is inapplicable. The 4096 MiB container allocation is distinct from the verifier's 3 GiB sampled RSS limit. Peak oracle RSS was 1,010,212,864 bytes with no VRAM. Sampling every 100 ms cannot certify instantaneous peaks.
- Local weights, seeded scans, single-threaded numerical libraries and deterministic Torch need no network. Controls ran with networking disabled. Native TOML does not enforce disconnection. The host launcher logged a failed optional pricing lookup and used its local fallback. No task code depends on it. All 12 oracle metric and probe records exactly matched the preceding calibrated run.

## 3. Engineering and discrimination

The engine reconstructs attenuation from fan-beam line integrals while estimating signed channel bias and view drift under impulse noise and missing data. The oracle uses a CG initialization, robust joint optimization and prior feedback. solve.sh installs only the two editable modules using solution sources. No test access, saved targets or scan-specific branches were found. The public contract specifies the physical problem and acceptance criteria while leaving the solver open. The coupled nonlinear inverse problem requires numerical recovery against hidden truth.

Checked final b-controls JSON and reward files. All four controls below produced metrics for all 12 acquisitions.

| Control | Reward | Failed cases of 19 | Failed acquisition families |
|---|---:|---:|---|
| standalone-bypass | 0.0 | 18 | All six |
| static | 0.0 | 18 | All six |
| strong | 0.0 | 11 | Wrap, view loss, impulses, focal change |
| winner | 0.0 | 13 | Those four plus channel excursions |

Strong jointly optimizes blurred material, drift and offsets using robust noise weighting, bounded L-BFGS-B, spatial and section TV and prior feedback with up to 1,100 iterations per stage. Winner is byte-identical to archived b-pre-independent-1798575826/b-controls/strong.py whose reward was 1.0. The constant bypass alone is weak evidence. Mandatory prior execution follows independently from the protected parent scoring path.

## 4. Native receipts

Inspected both specified synth/b-verify-jobs directories. Both lock files record Harbor 0.28.0. Each Docker job completed one trial with zero Harbor errors. Trial checksums match, both exception_info fields are null and both verifier rewards agree with reward.txt. No Harbor rerun.

| Trial suffix | Reward | Passed | Numerical pairs |
|---|---:|---:|---:|
| oracle gBiHczp | 1.0 | 19/19 | 12/12 |
| nop uusvfo5 | 0.0 | 0/19 | 0/12 |

Both results files account for 12 acquisitions, six pooled gates and execution. Only the oracle completed the numerical suite. The starter returns a flattened transpose, so worker.emit rejects its shape on the first scan. The parent receives EOF and marks remaining cases failed as designed. This is an expected invalid submission with complete failure accounting. The standalone and competent controls independently demonstrate full-suite negative runs.

## 5. Ground truth and fairness

1. Compared CONTRACT physical coordinates and probe rules with geometry.py, scans.response and grade.evaluate. Zero extension is per view and the transpose reverses neighbor weights before CSR transpose without masking. An independent offline Docker check on all 12 scans using explicit neighbor coefficients gave maximum inner-product discrepancy 1.28e-12. Oracle maximum probe error was 8.89e-15 or less against 1e-7.
2. Regenerated all scans offline. Ordinary coverage and sensitivity assertions passed. All four fully missing slice-views had exact encoder locks. The adapter and grader enforce documented shapes, real finite values, bounds, support and locks at every stage.
3. Verified full-rectangle edge differences, signed masked section differences and complete clean detector residuals including missing bins using the last prior output. All six definitions, inclusive individual and arithmetic-mean thresholds agree. Recomputed margins as 100 times one minus error divided by ceiling.

| RMSE | Mean margin | Worst individual margin |
|---|---:|---:|
| Attenuation | 34.45% | 36.93% |
| Edge | 33.79% | 41.66% |
| Change | 33.10% | 43.22% |
| Drift | 37.45% | 23.14% |
| Stripe | 38.69% | 53.70% |
| Projection | 30.25% | 23.80% |

Minimum headroom exceeds 15%. The 585 s cleanup guard sits inside the 600 s allowance with about 33.4 s native oracle verification. No host-speed metric affects reward.
