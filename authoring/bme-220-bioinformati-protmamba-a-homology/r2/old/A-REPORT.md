# Round 1 engineering and verification

**Ready for Role B.** The archived winner earned 1.0 on the old task and 0.0 on this release. The strong 512-path two-step baseline failed every scored family. All eight controls scored zero in ARM64 Docker. The reference passed 40/40 twice on development and twice on a fresh blind draw. Across the final four runs it reproduced all 24 archive digests and the unrounded measurements. Verification took at most 86.729 seconds, giving 6.69× headroom against the inner 580-second limit and 6.92× against the 600-second timeout. Peak process RSS was 746.64 MiB.

## What changed

The source mapping and the pinned checkout are in PROVENANCE.md. The vendored tokenizer, span batcher, positional front end, calibration, entry points and 19-byte wire format are unchanged from the archive. All scored records still traverse those routines. The verifier now checks the actual raw tokens and row bounds, snapshots calibration before handing it to the codec and checks mutation on scored examples. The new measurements assess numerical errors on synthetic homologs. They have no clinical or biological activity interpretation.

* The same signed nibbles drive a preview scan and, with up to four half steps per lane per 32 tokens, a full scan. Each refinement injects a signed state discrepancy that decays over three horizons. Later integer choices alone cannot cancel this discrepancy. The switch error observes the union of tile and row endpoints.
* Each adjacent lane pair feeds one additional persistent downstream channel from the two full readouts. A change in one lane affects both shifted observations. Each pair carries 13 state components. No marker, tile or row clears them. The handoff observation covers the last four tokens within each row with extra weight on the final token.
* All six distortions have a pooled limit and a limit on the worst family within each of four regimes. A separate peak bound applies throughout. The rate, padding, integrality, episode boundaries and storage layout are exact constraints. The compressor is offline. The decoder is causal. No future-blind encoder claim is made.
* The public workspace retains a single shape and byte-count smoke check. The task contains no private experiment logs or control sources. PUBLIC-HANDOFF.md lists the ten public files. The private freeze manifest covers all fourteen files.

The installer compiles a CPU kernel. The kernel propagates a 13-dimensional cost matrix backward through the downstream sum and two scans and eliminates continuous relaxations of integer and enhancement corrections with separate regularizers. The forward search keeps 512 joint paths per pair, enforces separate lane budgets and prices unspent capacity. It replays the actual paths, adjusts all six loss weights and chooses among the 64 combinations of two complete trajectories for each of six independent pairs. No path is spliced in time. Two workers run independent pairs. No seed, record ID or cached answer is consulted.

## Validation design

The four regimes cover frequent handoffs, long-context drift, clustered relocation across tiles and nonstationary repeated or mixed-length families. Rows, spans and calibration keys are drawn afresh. Two preliminary validation draws (1585201741934325267 and 7925697486367610463) and development all passed with a 0.00315 family switch cap. The largest preliminary regime margin was 24.94%. The final cap is 0.00310. No other gate or solver changed in that adjustment. These earlier draws are calibration evidence only. Their results are in r1/calibration. A subsequent blind run (seed 8595179587154393063) passed but had only 13.58% worst switch margin. I kept the task and verifier fixed and changed only the reference pricing. The encoder now accounts for handoff frequency in the checkpoint price and responds more strongly to excess switch error. The first pricing script and its receipts are retained in r1/first-freeze. The revised reference scored 40/40 on that draw in r1/recheck.

After freezing the revised files, the first generated draw (seed 1001215842840548647) produced a family with moved fraction 0.1516, outside the published domain. The generator stopped before any scored compression. That failed fixture assertion is retained in r1/invalid. I advanced the seed by one to the first valid draw and used it unchanged for both runs. No draw was rejected on solver performance. The shipped grader fixes a validated seed. When generating new suites, check the input bounds before grading. The final unseen verifier differs by only the generator seed. This is a fresh draw from the same four profiles. Role B can supply independent profiles.

| Suite | Seed | N range | Moved fraction min / mean / max | Verify seconds | Rewards |
|---|---:|---:|---|---|---|
| revised | 731670113 | 7421–16384 | 0.0721 / 0.1102 / 0.1483 | 86.729 / 73.926 | 1.0 / 1.0 |
| unseen | 1001215842840548648 | 7445–16384 | 0.0725 / 0.1098 / 0.1443 | 84.421 / 74.207 | 1.0 / 1.0 |

## Numerical locks

Headroom is 100 × (1 − observed / ceiling). Binding pooled, worst-family and excursion margins range from 16.69% to 19.71%. The individual regime maxima range from 16.69% to 23.47% headroom. All gates use unrounded scores. Individual easier records have no separate target margin.

| Measurement | Limit | Dev value (margin) | Blind value (margin) |
|---|---:|---:|---:|
| pooled switch | 0.00295 | 0.00242290 (17.87%) | 0.00245639 (16.73%) |
| pooled preview | 0.06750 | 0.05488616 (18.69%) | 0.05495309 (18.59%) |
| pooled full | 0.05330 | 0.04308460 (19.17%) | 0.04313730 (19.07%) |
| pooled shared | 0.03750 | 0.03029297 (19.22%) | 0.03023358 (19.38%) |
| pooled moved | 0.03500 | 0.02836899 (18.95%) | 0.02851642 (18.52%) |
| pooled handoff | 0.03960 | 0.03202133 (19.14%) | 0.03224390 (18.58%) |
| worst switch | 0.00310 | 0.00256212 (17.35%) | 0.00255052 (17.73%) |
| worst preview | 0.06950 | 0.05612814 (19.24%) | 0.05647282 (18.74%) |
| worst full | 0.05460 | 0.04401122 (19.39%) | 0.04383573 (19.71%) |
| worst shared | 0.03850 | 0.03136379 (18.54%) | 0.03151009 (18.16%) |
| worst moved | 0.03600 | 0.02957719 (17.84%) | 0.02998991 (16.69%) |
| worst handoff | 0.04180 | 0.03418856 (18.21%) | 0.03439557 (17.71%) |
| peak max | 1.56000 | 1.27003747 (18.59%) | 1.25714216 (19.41%) |

## Control receipts

All rows use the development suite. A dash indicates an entry point or integration failure before complete scoring. Per-family violations and unrounded scores are in each results.json.

| Control | Checks passed | Reward | Switch | Preview | Full | Shared | Moved | Handoff | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 12/40 | 0.0 | 0.4135716 | 0.4293666 | 0.02964987 | 0.7090623 | 0.2914383 | 0.2710844 | 5.037784 |
| strong_competent_baseline | 27/40 | 0.0 | 0.003911721 | 0.05649568 | 0.04047333 | 0.03446765 | 0.02774321 | 0.03595434 | 1.256147 |
| decoupled_or_static | 11/40 | 0.0 | 0.3842435 | 0.9491786 | 0.5703522 | 31.72165 | 15.25602 | 3.298726 | 49.03507 |
| standalone_bypass | 11/40 | 0.0 | — | — | — | — | — | — | — |
| nop | 7/40 | 0.0 | — | — | — | — | — | — | — |
| integer_only | 26/40 | 0.0 | 0 | 0.0524577 | 0.0524577 | 0.03828655 | 0.04370704 | 0.03450899 | 1.296958 |
| adaptive_two | 27/40 | 0.0 | 0.003605481 | 0.05609606 | 0.04205888 | 0.02998775 | 0.02901968 | 0.03456333 | 1.267693 |
| horizon_two | 28/40 | 0.0 | 0.003407567 | 0.05614932 | 0.04222042 | 0.03040062 | 0.02965471 | 0.0349422 | 1.260523 |

The recovered archive.cpp hashes to 923627c6015ec56c17955fc000cbafe9aca56fad94bd8549036a6e5cf9cdd275. Its directory contains all four implementation files, both frozen support files, checksums and the installer. The trial manifest had no source snapshot. I reconstructed the final files from the logged workspace edits and matched the compiler input checksum. The old grader replay in r1/r0-replay matches the original 12 per-family results exactly after removing elapsed time. The unchanged solver still supplies valid bytes on all 12 new families and has low full-state error. Independent lane optimization loses preview continuity and downstream fidelity. Its integration-probe failures are excursions.

The strong baseline uses a full forward search over paired paths, all six costs, the same 512-path width, separate refinement counters and two upcoming steps of relaxed quadratic cost. It assigns a high price to checkpoint discrepancy. The adaptive two-step control adds reweighting and whole-pair selection with the first reference price schedule. The additional horizon_two control changes only the backward horizon in the revised reference. All three two-step controls fail despite satisfying the five other pooled ceilings. Per-regime maximum switch errors follow.

| Regime | Full suffix | Strong baseline | Adaptive two-step | Final two-step | Limit |
|---|---:|---:|---:|---:|---:|
| regime_bimodal_nonstationary_repeats | 0.00256212 | 0.00462070 | 0.00429095 | 0.00401344 | 0.00310 |
| regime_clustered_dense_fim_blocks | 0.00245407 | 0.00396259 | 0.00391692 | 0.00363663 | 0.00310 |
| regime_long_homolog_slow_drift | 0.00244624 | 0.00359047 | 0.00333711 | 0.00331309 | 0.00310 |
| regime_short_multi_chain_handoff | 0.00240947 | 0.00428704 | 0.00383400 | 0.00358370 | 0.00310 |

The integer-only control runs the paired optimization without enhancements and achieves exact switch continuity at a cost in moved observations. The static codec uses nearest integers and the best available local half steps. The standalone packer returns correct arrays and passes smoke with the reference compressor, then fails the real batch trace and apply-output perturbation. Nop leaves both stubs untouched.

## Reproduction

From this authoring directory, build with `bash build.sh`. Run `bash r1check.sh 1` and `bash r1check.sh 2` for the two complete oracle passes. The development receipt prefix is revised and the blind prefix is unseen. For each control name in the table, use `bash run.sh NAME NAME`. To reproduce the separate recheck use `bash run.sh oracle recheck "$PWD/r1/tests-blind"`. The script mounts the control directory as the solution, runs the same tests with networking disabled and saves the reward, JSON and log under r1/NAME. The archived comparison uses `bash run.sh r0_winner r0-replay "$(realpath ../../easy-pool/${PWD##*/}__round-0/tests)"`. Remove the dedicated tag with `docker rmi -f "bmebench-a-${PWD##*/}:r1" || true` when finished.

`bash checkscalar.sh` checks smoke plus 27 independent scalar replay comparisons over negative refinements, full and partial tiles, short rows and coinciding boundaries. `python3 r1proof.py` validates the final task manifest, control receipts, horizon discrimination, seed-only validation changes, all scored archive digests, headroom and runtime. The runner limits each container to two CPUs, all four thread settings to two and memory to 4 GiB. It uses --rm and a named-container cleanup trap. A private runner edit initially caused a shell error after several Docker jobs had returned their results. I repeated those jobs with the stable runner. The receipts in r1/pre-wrapper are excluded. The recorded runs are Docker tests. Earlier B and C reports describe Round 0. A new independent grader and a fresh frontier solver attempt remain outside this Role A result.
