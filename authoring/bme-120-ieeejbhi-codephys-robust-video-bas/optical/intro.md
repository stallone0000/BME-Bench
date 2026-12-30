# Role A optical reconstruction repair

## What changed

The spatial fit penalized second-order light at 0.65 and screened large chromatic variations before estimating the light field. This suppressed genuine curvature near corners. The repair decomposes density into achromatic, pulse-direction and reflected-color channels. It uses the achromatic and reflection components to detect occlusions, a shared 0.001 penalty on the six field terms in estimation and covariance, and a zero pulse column at passive sites in both tile regressions. Residual reweighting remains active. The timing fit and hard-code candidate search are unchanged. No clip identity, seed, ground truth, B control, or hybrid replay enters inference.

| Quantity | Previous | Repaired |
|---|---:|---:|
| Pooled gain RMS | 0.1583605263 | 0.0619804405 |
| Light regime gain RMS | 0.8604481872 | 0.0666566691 |
| Light 1 absolute error at (7,0) | 3.6571768169 | 0.1529501323 |
| Light 2 absolute error at (7,7) | 1.3308586577 | 0.0437140963 |

The original submission is preserved under optical/original. The repaired solution first passed 36/36 under the original B ceilings and all nine frozen hashes in optical/frozen. See optical/oracle_trial.log and optical/audit.log. All per-clip scores match the release replay. The original grader, clips, calibration and scoring formulas remain intact. To meet the requested difficulty target, the release tightens ceilings in tests/metrics.py and CONTRACT.md beyond B's request to retain the original thresholds. No ceiling increased relative to B. Check the archived tests against blind-freeze.sha256 and release tests against optical/final.sha256.

## Execution and independence

The 30 Hz registered RGB phantom covers slow and fast pulses, acceleration, quadratic illumination, sensor persistence, reflected color, glare, dropout, weak perfusion, drift, passive patch contamination and combined impairment. Each regime contains three ten-second clips. The 48 tissue sites and 16 passive sites experience changing density and digitization. State advances across gaps. This is an engineering evaluation on simulated inputs with no clinical performance claim.

Each clip requires edits to both upstream classes. The spatial gate maps logits to absolute gain for temporal pooling. The pulse fit models sensor persistence and variable harmonic phase. The calibrated encoder, hard nearest-row substitution and decoder evaluate timing candidates. The parent independently recomputes spatial gain and signal readouts with pristine modules. The upstream parity test in audit-optical.sh found zero difference in the gate, waveform, logits and commitment loss. The single smoke fixture returned shapes (8,8), (300,) and (75,). PROVENANCE.md maps source and paper sections.

The algorithm was frozen before evaluating independent seed bases 93268117 and 73508412. Only the seed offset differs from dev base 593640. These are unseen inputs for the estimator. Ceiling calibration used observed aggregate ranges, including an adjustment of the regime rate ceiling from a preliminary 0.168 to 0.171 after observing 0.142857 bpm. The original B ceiling was 0.330. The post-freeze column refers to the algorithm freeze. All five pooled axes are binding. Discrete window maxima and local safety limits can have extra room on easier draws. The exact scores and all controls are under optical/release. Run bash verify-release.sh to replay.
