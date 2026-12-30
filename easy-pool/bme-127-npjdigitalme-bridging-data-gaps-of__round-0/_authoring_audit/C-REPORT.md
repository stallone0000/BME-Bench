# Role C independent audit

**ready_for_luna · 96/100**  
`bme-127-npjdigitalme-bridging-data-gaps-of`

No outstanding defects. The previous import collision is resolved. Coverage is strongest for high source counts. All twelve cohorts use 16 sources within the public range of 2–16.

## 1. Repair verification

`tests/grade.py` now loads the sibling bank.py by resolved path under a private name. The worker starts in isolated mode and still permits workspace imports. All five files match b-controls/freeze and all eleven protected files match tests/locked. The original, clean and helper regression snapshots have identical SHA-256 digest `60c38648244f339e07dac72c4cbbb50fdea4f3bf6cc6aa4b42473fd0956920b0`. They cover 48 response matrices and the centroid results. The separate oracle using a workspace bank.py passed 12/12 with the same numerical scores as the refreshed native oracle.

## 2. Paper and real-system integration

- The seed year and [publisher record](https://www.nature.com/articles/s41746-025-02176-y) agree on 2026. The local full text contains 95,462 characters. The accompanying PDF parses as 23 pages with matching title and authors. Both are the July 2025 preprint. Its Code Availability link matches the checkout origin ignoring case. HEAD equals the seed pin `d81f4c80922233823e64125b2547646952e155bd`.
- PROVENANCE.md maps Algorithm 1 and equations 5–6 to graph selection, 7–8 to recurrent reconstruction and 9–12 to adversarial adaptation. The LSTM, decoder, discriminator, Tucker model, sampler and seed utility match the pinned Git blobs byte for byte. Configuration is a local subset.
- The hidden reference executes the original recurrent model over 24 ICU prefixes, decodes next-hour physiology and differentiates a conditional domain classifier through the embedding and mortality prediction. The candidate must preserve these updates while retaining four admissions per source. Stays, embeddings and initial model states are synthetic. Graph training and clinical efficacy are outside the score.
- The solution installer copies only the two extensions. Neither reads tests. The oracle searches discrete supports and refines bounded weights. Optimizing weights on a fixed support cannot certify the discrete choice. The public formulas define the objective without disclosing the search method.

## 3. Deployment and anonymity

- Docker inspection confirmed arm64 and the default root user for bmebench-base-neuro-signal:arm64. The task requests zero GPUs and needs no GPU compose file. Local data generation, fixed seeds, deterministic Torch and one numerical thread support offline execution. There are no latency scores.
- Harbor allocates 4096 MiB to the container. The supervisor samples worker-group RSS every 100 ms against 3 GiB and reserves 35 seconds of the 600-second verifier budget for overhead. Both measured peaks were below 1 GiB with zero VRAM. Sampling cannot exclude brief spikes.
- No listed local user, host, group, shared path or mirror appeared anywhere in the task tree. No paper title, author, venue, publication identifier or repository link appeared in the instruction or environment, including code and license. No task-root README exists. task.toml names BME-Bench and omits verifier.environment.

## 4. Saved native evidence

Checked both task-specific jobs under synth/b-verify-jobs. Both lock files identify Harbor 0.28.0. Each trial result.json has null exception_info and a valid reward consistent with verifier/reward.txt and verifier/results.json. Both include IDs 0–11 across six families. No Harbor rerun.

| Trial | Reward | Passed | Peak RSS bytes |
|---|---:|---:|---:|
| Oracle rQ7LZxt | 1.0 | 12/12 | 939257856 |
| Nop 4DYHiRr | 0.0 | 0/12 | 895901696 |

Nop recorded NotImplementedError in each case. Standalone bypass scored 0.0 at the inheritance check before numerical scoring. The centroid and ten-start same-stratum swap plus constrained SLSQP controls both reached numerical scoring and earned 0.0. The strong control failed both variants of perfusion, desaturation, renal, fever, sensor drift and monitor gaps. No prior winning strategy was recorded for this verifier repair.

Recomputed from the twelve case vectors. Headroom equals one minus observed divided by ceiling. All eight margins exceed 15%.

| Measure | Oracle RMS / limit | Oracle max / limit | RMS / max headroom | Strong RMS |
|---|---:|---:|---:|---:|
| Forecast | .008157 / .0220 | .013339 / .0375 | 62.92% / 64.43% | .048599 |
| Mortality | .014145 / .0440 | .021191 / .0630 | 67.85% / 66.36% | .093098 |
| Calibration | .007175 / .0245 | .009906 / .0418 | 70.72% / 76.30% | .027391 |
| Domain | .009341 / .0192 | .017626 / .0330 | 51.35% / 46.59% | .030959 |

## 5. Ground-truth checks against CONTRACT.md

1. Source identity in bank.py drops only the common positive target norm. Excluding the target and sorting stably preserves lower indices for exact ties.
2. Admission responses use standardized channels in input order. Forecast residual windows have lengths 8, 8 and 7. The six-channel MSE bias derivative scales each window mean by 2/6. Mortality uses prefixes 12 and 24. Three eight-hour offsets affect both critic inputs. Calibration takes the negative CE derivative and the first critic bias takes the positive derivative. The float64 comparison uses the stated absolute and relative tolerances.
3. Distribution and scoring in grade.py enforce one death and three survivors per source, the 1e-9 boundary allowance and 1e-8 stratum mass tolerance. The grader sums weighted independent response vectors before taking norms and uses sample variance, the finite-population correction and the 1e-24 floor. All individual and pooled ceilings are inclusive and match the contract.
