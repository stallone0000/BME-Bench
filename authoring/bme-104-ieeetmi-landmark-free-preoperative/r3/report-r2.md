# Role A verification for Round 2

**Ready for Role B.** The unmodified previous winner scored 1.0 on its original verifier and 0.0 on this release. The watchdog stopped it after 64 valid commitments. Its first four already exhausted the full material and bed budgets. The upgraded heuristic failed in all six regimes. The reference passed all 278 checks twice on each of two seeds with identical case records within each pair. The 36 binding margins span 17.20% to 22.27%. The minimum runtime headroom is 4.08×.

## What changed

Each synthetic patient now has three exposed probes and four retraction acquisitions. Every acquisition interleaves two row fields. Camera rotation, translation, depth gain and spatial bias differ between fields. Three broad displacement rates change the tissue during readout. The registration target is the midpoint between the exposures. The same rates affect the nonlinear response to pressure and traction both immediately and through a separate delayed state. The bed also depends on visible deformation and the committed relaxation of six hidden modes. A rank bound on the three probe drives and separate metric observability bounds on both fields prevent unconstrained hidden motion.

The runner sends one raw frame at a time to an unprivileged worker. An independent process replays the 1,630 returned numbers, checks the signed volume of every centroid tetrahedron, commits the response and then sends the next frame. Four Bernstein coefficients bound the complete linear transition between successive object-space meshes. A private test constructs a half turn with equal signed endpoint volumes and a collapsed midpoint. The new barrier rejects it. The other hard checks include normal direction, edges, finite output, pose support and conditioning, renderability and depth. The accuracy locks cover 126 epochs pooled, six means of 21 epochs and 18 means of seven epochs. All 150 accuracy checks, 126 frame checks and both execution checks must pass.

The original camera lift, descriptor confidence, determinant-corrected rigid fit, Euler correction, attention and gated pyramid remain grounded in the pinned checkout. Re-extraction reproduced the operator bytes exactly. See PROVENANCE.md and r2/integrity.log. The sensor and tissue laws extend the registration problem on synthetic meshes. These are benchmark engineering limits without clinical validation. The public smoke check only exercises wiring. The full Round 1 B report was reviewed before editing. The prior reports and independent verdicts apply only to their original releases.

## Recovery and competing implementations

The Harbor trial retained the edit commands. From the benchmark root, `python3 -B authoring/bme-104-ieeetmi-landmark-free-preoperative/r2/recover.py` extracts the persistent edits, applies them to the archived stubs and verifies all six files under a-controls/r1_winner. An offline replay of the recovered source on the archived task exactly reproduced the 242 original records, including unrounded scores and family totals. See r2/edits.sh, r2/recovery.log and r2/recovered.json. The active adapter and packet format are byte-compatible. No source patch or compatibility wrapper intervenes. The prior winner models one acquisition pose and a fixed two-load response. The 480 s watchdog expired after 64 commits. Each error is nonnegative. Even crediting the 62 missing frames with perfect predictions, the pooled material score would be at least 3.47608 mm against 0.111 mm. The first four frames alone breach the full material and bed budgets. All six pooled ceilings are provably missed by frame 50. The verifier leaves aggregate cases unscored on timeout. The separate certificate in r2/prefix.py and prefix.log uses only the graded frame scores and the full denominator. This proves an accuracy failure independent of speed.

The reference bootstraps the two views from descriptor mixtures, balances the rigid nominations and fits a shared motion field with view-specific poses, calibration and first-hit constraints. It models the residual wave in the observations. It tracks both histories and calibrates the nonlinear pressure response on the three exposed epochs. The upgraded baseline retains the two poses, calibrated ranges, dense triangle Jacobians, descriptor terms, rate history and full response law. It treats the small unresolved tissue field as model noise with a robust variance floor. It completes every geometry check. The static control uses robust similarity consensus with zero mode commands. The standalone registration replaces the fixed adapter and fails the digest check. The untouched starter exits on its missing method.

The extra instantaneous control uses the same joint estimator and the current rate but omits delayed rate accumulation. Its scores for all three probes per patient match the reference exactly. At first occlusion mean bed error rises from 0.068754 to 0.138466 mm. This isolates dependence on earlier intra-acquisition motion even when the entire committed coefficient history is available.

## Docker evidence

The release used the offline ARM64 imaging base, two CPUs and 4 GiB per container. No GPU was reserved. Data were generated privately under the verifier. All runs used disposable containers. Times include installation and verification inside each container. Unreached cases count as failures. A dash denotes an unavailable statistic.

| Run | Reward | Passes of 278 | Frames | Failed regime means | Worker s | Total s | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 278 | 126 | 0 | 107.767 | 114.890 | 799.9 |
| repeat | 1.0 | 278 | 126 | 0 | 117.283 | 123.190 | 799.2 |
| validation | 1.0 | 278 | 126 | 0 | 116.095 | 122.039 | 795.3 |
| validation-repeat | 1.0 | 278 | 126 | 0 | 117.528 | 125.015 | 806.7 |
| r1_winner | 0.0 | 65 | 64 | — | 480.273 | 487.228 | 852.6 |
| strong_competent_baseline | 0.0 | 188 | 126 | 6 | 153.646 | 160.089 | 797.1 |
| decoupled_or_static | 0.0 | 128 | 126 | 6 | 39.537 | 42.506 | 723.6 |
| standalone_bypass | 0.0 | 0 | 0 | — | — | 1.170 | 0.0 |
| nop | 0.0 | 1 | 0 | — | 4.201 | 10.833 | 636.0 |
| instantaneous | 0.0 | 221 | 126 | 6 | 127.437 | 133.291 | 798.9 |

The 480 s worker watchdog has 4.08× headroom. The 600 s outer verifier has 4.80× headroom. The longest intervals are from the four release runs. An earlier development implementation took 140.4 worker seconds under contention. Fusing the dense mode derivatives and shortening the refinement schedule reduced the cost without changing the budgets. Pre-freeze records are separate in r2/history/pilots.

## Calibration and fresh validation

Development seed 947263 set the ceilings. The release manifest was written before the fresh random seed 731868539 was drawn. Validation changes only the private seed constant. Patient generation rejects invalid geometry or acquisitions using truth and measurement conditions only. Neither the solver nor its scores participate in generation. r2/audit.log records 504 exposure checks across both seeds with at least 170 reliable spike-free samples, 2,597 positive depths, 8.17 mm dilation distance and 0.0142 minimum augmented singular value. Independent checks include depth reprojection, material support, pressure response, motion rates, histories, closed edges, transition volumes, exact-truth scores and invalid packets.

Each value below is the pooled mean or the largest mean at the indicated scope. Margin is 100 × (1 − value / limit). The raw cases record every individual group. r2/rescore.py independently aggregates all locks from frame scores and verifies the contract table. No score offsets or floors are added.

| Scope | Axis | Limit | Dev | Dev margin | Validation | Validation margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | initial | 1.59 | 1.27834237 | 19.60% | 1.26060635 | 20.72% |
| Pooled | material | 0.111 | 0.08916831 | 19.67% | 0.08931613 | 19.54% |
| Pooled | bed | 0.0845 | 0.06792181 | 19.62% | 0.06810538 | 19.40% |
| Pooled | lift | 0.0825 | 0.06664233 | 19.22% | 0.06630208 | 19.63% |
| Pooled | strain | 0.355 | 0.28580565 | 19.49% | 0.28667839 | 19.25% |
| Pooled | increment | 0.109 | 0.08987060 | 17.55% | 0.08911175 | 18.25% |
| Worst regime | initial | 1.657 | 1.31639462 | 20.56% | 1.28797487 | 22.27% |
| Worst regime | material | 0.113 | 0.09048240 | 19.93% | 0.09097982 | 19.49% |
| Worst regime | bed | 0.086 | 0.06877142 | 20.03% | 0.06901712 | 19.75% |
| Worst regime | lift | 0.084 | 0.06704813 | 20.18% | 0.06674849 | 20.54% |
| Worst regime | strain | 0.359 | 0.28806516 | 19.76% | 0.29303420 | 18.37% |
| Worst regime | increment | 0.117 | 0.09248382 | 20.95% | 0.09687173 | 17.20% |
| Worst patient | initial | 1.71 | 1.33586765 | 21.88% | 1.32969798 | 22.24% |
| Worst patient | material | 0.116 | 0.09114909 | 21.42% | 0.09144213 | 21.17% |
| Worst patient | bed | 0.088 | 0.06951391 | 21.01% | 0.07000954 | 20.44% |
| Worst patient | lift | 0.0855 | 0.06858252 | 19.79% | 0.06766800 | 20.86% |
| Worst patient | strain | 0.365 | 0.29274105 | 19.80% | 0.29575332 | 18.97% |
| Worst patient | increment | 0.128 | 0.10344640 | 19.18% | 0.10277090 | 19.71% |

| Regime | Reference material mm | Winner material lower bound mm | Strong material mm | Strong missed axes |
|---|---:|---:|---:|---|
| roll | 0.088319 | 7.925936 | 0.319870 | material, bed, strain, increment |
| range | 0.088613 | 6.690307 | 0.250165 | material, bed, increment |
| instrument | 0.089594 | 5.849434 | 0.295227 | material, bed, increment |
| clipping | 0.088802 | 0.390825 | 0.273662 | material, bed, strain, increment |
| reversal | 0.089200 | — | 0.286522 | material, bed, strain, increment |
| combined | 0.090482 | — | 0.335166 | material, bed, strain, increment |

The previous winner completed the first three regimes and one frame of clipping. Its clipping bound divides that one error by the full 21 frames.

## Reproduction

Run `bash authoring/bme-104-ieeetmi-landmark-free-preoperative/r2/reproduce.sh` at the benchmark root. It verifies manifests, rebuilds the designated image, audits both seeds, replays both reference pairs and all six controls, compares scores and removes the image. Evidence for the release lives under r2 in paired log and JSON files. PUBLIC-HANDOFF.md contains only public hashes and scope. Independent Round 2 verification remains with Role B.
