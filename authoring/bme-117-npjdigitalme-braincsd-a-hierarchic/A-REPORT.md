# Role A repair · spatial recruitment and dynamic connectivity

The six-row audit from B is the applicable failure. C reviewed an earlier design. Reusing the old draws and tightening the old limits could separate only two censored-error cells. The revised task instead makes recovery of a shared spatial state important to reconstructing individual measurements.

## System and controls

Three log echoes enter the original temporal and navigator expert routes, followed by the original six-network gain bank. The parent compares each masked result to its independent simulated readout before sending permission to reconstruct. The worker checks file hashes, module paths, inputs and ordered extraction, two temporal Pearson calls and refinement. The locked expert forwards match the pinned source by AST. The independent time-domain and adjoint checks in r3/physics.py ran in Docker on all 30 dev configurations, including transit at zero, one and the maximum. Maximum absolute readout discrepancy was 3.70e−14 or less. The largest adjoint dot-product discrepancy divided by max(1, absolute forward product) was below 1.13e−13. Both the source map and the limits of this synthetic fMRI experiment are in PROVENANCE.md. No checkpoint training, diffusion modality or patient inference is required.

The phantom now uses ten joint settings with three independent 200 × 160 scans per setting. It preserves fractional transit, slice interpolation, storage and downstream release, packet motion, spin attenuation, partial volume, nuisance, impulses and censoring. With only 1.5% parcel-specific innovation variance, the shared factors constrain what can occur during an outage. Half of the library has an additional coherent signed spatial mode. The two spectra make raw covariance matching sensitive to fluctuations in the few events of a block. Change measures squared edge changes before averaging by ordered network pair. That preserves opposing changes within a network. The former network-mean metric had unstable margins in preliminary cross-seed testing.

A preliminary uniform-spectrum design rejected B’s solver but the two-pass feedback control passed 98/98. This motivated the heterogeneous library. The preliminary receipt is in r3/uniform/feedback.

The solution fits the coupled nonlinear readout with robust, preconditioned linearized updates. It screens both orientations using regularized spatial projections and scores ordered pairs by Gaussian evidence with uncertainty. Selected precision matrices inform subsequent signal updates. Centered carry profiles propagate spatial covariances to repeat FC, and uncertainty adjusts subject Gram matrices. No hidden draws, script outputs or targets enter the solution.

## Docker receipts

The image uses the authorized ARM64 CPU base and inherited root. Each run uses two CPUs, a 3 GiB outer cap and no networking. The scorer samples anonymous plus shared memory every 0.2 s with RSS fallback. The 1.75 GiB inner cap is stricter than the Harbor allocation. Durations include the verifier and exclude solution installation and miniature smoke. These are direct Docker runs. Prior Harbor receipts do not certify the new task.

| Run | Reward | Pass | Fail | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 98 | 0 | 63.751 | 711593984 |
| dev2 | 1.0 | 98 | 0 | 39.694 | 707784704 |
| stress1 | 1.0 | 98 | 0 | 64.781 | 712720384 |
| stress2 | 1.0 | 98 | 0 | 39.692 | 714883072 |
| nop | 0.0 | 0 | 1 | 5.436 | 474066944 |
| standalone_bypass | 0.0 | 0 | 1 | 6.634 | 474869760 |
| decoupled_or_static | 0.0 | 11 | 66 | 8.259 | 514535424 |
| strong | 0.0 | 11 | 42 | 41.032 | 540938240 |
| feedback | 0.0 | 11 | 17 | 61.758 | 542941184 |

Nop and the standalone archive hit the original dictionary versus tensor mismatch. Static fits weighted parcel regressions and uses a fixed cohort mean. Strong is B’s unmodified 160-iteration bounded L-BFGS-B autodiff fit with Student residuals, motion and vascular priors, posterior second-moment matching, carry propagation and 6% shrinkage. The two Python files are byte-identical under b-controls/blind2/strong and a-controls/strong_competent_baseline. Feedback adds a second 160-iteration bounded fit using the inferred block precision matrices. The early-stop rule records only proven failures with unobserved scan errors set to zero. A blank failure list means no proven miss. Strong fails in all ten regimes, with multiple axes in seven. Feedback fails in five regimes, with multiple axes in four.

| Regime | Strong missed axes | Feedback missed axes |
|---|---|---|
| R01 | Censored | Retained, Censored, Run, Windows, Change |
| R02 | Retained, Censored, Run, Windows, Change |  |
| R03 | Retained, Censored, Run, Windows, Change |  |
| R04 | Censored |  |
| R05 | Censored |  |
| R06 | Retained, Censored, Run, Windows, Change | Retained, Censored, Windows |
| R07 | Retained, Censored, Run, Windows, Change |  |
| R08 | Censored, Run, Windows, Change | Retained, Censored, Windows, Change |
| R09 | Retained, Censored, Run, Windows, Change | Censored |
| R10 | Retained, Censored, Run, Windows, Change | Retained, Run, Windows, Change |

## Margin audit

The first freeze produced 14.81% on R06 Change on a separate stream, below the required margin. That entire stream joined calibration. Every ceiling now uses the mean of three calibration suite errors divided by 0.795 and rounded to six decimals. The independent stress seed was generated after the freeze. All draws are included. The recalculated calibration margins span 17.134% to 23.437%. The stress runs use the identical verifier with only the first random stream key replaced. Each number below is 100 × (1 − error / limit), computed before rounding. Both complete result case lists agree exactly between repetitions of the corresponding suite. An independent reduction of the scan vectors agrees within 1e−14.

| Suite and row | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| dev1 R01 | 20.411% | 18.482% | 19.015% | 19.277% | 19.721% | 20.928% |
| dev1 R02 | 20.831% | 20.444% | 18.672% | 20.469% | 20.547% | 19.920% |
| dev1 R03 | 20.410% | 20.786% | 20.398% | 20.498% | 19.366% | 20.070% |
| dev1 R04 | 21.132% | 20.937% | 20.276% | 19.788% | 19.478% | 20.854% |
| dev1 R05 | 20.226% | 19.267% | 18.830% | 18.057% | 18.146% | 20.641% |
| dev1 R06 | 21.363% | 20.249% | 22.161% | 22.589% | 23.437% | 20.337% |
| dev1 R07 | 20.616% | 21.069% | 20.394% | 19.564% | 20.119% | 21.865% |
| dev1 R08 | 20.053% | 19.382% | 19.494% | 20.075% | 20.137% | 21.084% |
| dev1 R09 | 20.477% | 20.134% | 21.671% | 21.229% | 21.851% | 20.907% |
| dev1 R10 | 20.138% | 22.247% | 21.078% | 20.640% | 21.240% | 21.220% |
| dev1 Pooled | 20.566% | 20.399% | 20.314% | 20.326% | 20.528% | 20.784% |
| stress1 R01 | 20.763% | 18.567% | 20.886% | 20.240% | 19.892% | 18.461% |
| stress1 R02 | 19.002% | 21.002% | 19.766% | 20.144% | 19.221% | 19.284% |
| stress1 R03 | 20.694% | 19.310% | 19.732% | 17.879% | 18.286% | 21.243% |
| stress1 R04 | 22.280% | 18.724% | 23.616% | 21.524% | 21.287% | 19.590% |
| stress1 R05 | 20.206% | 19.400% | 18.984% | 20.053% | 20.208% | 20.681% |
| stress1 R06 | 20.390% | 18.297% | 17.984% | 18.233% | 18.403% | 20.408% |
| stress1 R07 | 20.923% | 21.427% | 19.537% | 19.338% | 19.651% | 19.986% |
| stress1 R08 | 20.169% | 21.082% | 21.396% | 21.733% | 21.960% | 18.916% |
| stress1 R09 | 21.013% | 20.311% | 21.610% | 21.903% | 21.109% | 19.355% |
| stress1 R10 | 21.393% | 19.067% | 21.709% | 22.427% | 23.028% | 21.189% |
| stress1 Pooled | 20.683% | 19.787% | 20.462% | 20.331% | 20.317% | 19.910% |

All four runs pass 30 scan checks, exact replay, 66 ceilings and completion. Binary invariants require 100% success with zero permitted failures. Peak oracle memory leaves 61.96% of the inner budget. The slowest oracle leaves 8.80× inner and 9.26× outer time coverage. Resource limits are guards and have no ranking weight.

## Reproduction

Run audit_r3.py to regenerate the public handoff and r3-freeze.sha256. Build the environment under bmebench-a-bme-117-npjdigitalme-braincsd-a-hierarchic:dev. Run verify-r3.sh with kind oracle, stream dev or 2390607192, and a fresh result directory name. Substitute the appropriate a-controls directory name for a control. Final receipts are in r3/final. The three calibration runs in r3/balanced supply raw errors only. Earlier pilot records are superseded. Report generation checks both reductions, repeats, margins and all rewards. No public archive, external origin or private machine identifier is included in the task.
