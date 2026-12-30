# Role C independent audit · 2026-12-30

**ready_for_luna · 96/100 · no open defects**

Task `bme-123-ieeetmc-radarode-an-ode-embedded-d` passes the repaired round-zero audit. The replacement nop trial resolves the previous early exit. I inspected the native receipts without rerunning Harbor. All ten files in the frozen verifier manifest matched.

## 1. Full text and official source — 20/20

- All three prefetched links resolve. The seed and official README identify the 2025 IEEE TMC paper. The 17-page PDF parses with pdfinfo. The 85,189-character text identifies the matching title, authors and May 2025 v2 preprint. The README links that paper and the clean checkout is at seed HEAD `7ac6a7f73031aed8ff2b0cb1773563f241e02bc8`.
- PROVENANCE.md maps III.B (10–13) to the chest signals and MMECG_to_SST.m, distinguishes Algorithm 1 from the benchmark timing estimator, and maps III.C.2 (19–20) to Projects/radarODE_plus/nets/ODE_solver.py and utils/ODE/{equations,ode_params}.py. The current phantom supersedes the archived calibrations.
- I ran equivalence.py offline on ARM64 against the pinned upstream function bodies and current tests/nets. All 81 × 200 trajectory samples matched bitwise, maximum difference zero. Public and trusted nets trees are identical.

## 2. Biomedical execution and resources — 18/20

- The seeded 50-channel, 200 Hz phantom combines two calibrated vibrations, posture changes, correlated motion, receiver bursts and delayed returns. The oracle estimates spatial noise, tracks paired packets, refines fractional delays and jointly estimates orientation and shape. solve.sh installs only the two inference suffixes. Neither suffix reads tests or uses hidden answers.
- The worker calls both PyTorch heads. The trusted grader converts both sets of controls into PQRST parameters, integrates the upstream oscillator and assembles interval-dependent ECGs. T timing, cycle peaks and both voltage errors depend on those dynamics. This is simulated biomedical signal recovery with an upstream physiological readout. No training wrapper, external answer file or clinical validation is involved.
- Docker inspection confirmed the local bmebench-base-neuro-signal:arm64 image and inherited root. No GPU or compose file is needed. Network is disabled. Seeds and single-thread math are fixed. My offline 3 GiB Docker check reproduced the 108-record audit digest `6e6dac707c9ec8b3dc74b02bc052a0b390f9bca5f7c17e3c278c2174a0b81ab5`.
- Resource evidence has a scope limit. Harbor allocates 4096 MiB. The verifier enforces 3 GiB per inference child and reports 423,720 KiB peak for the oracle, with zero VRAM. Earlier Role A whole-container runs under a 3 GiB cap peaked around 735 MiB. The current Harbor receipt does not measure whole-container peak. The 580 s watchdog sits inside the 600 s budget, with no speed score.

## 3. Anonymity — 15/15

- Reviewed instruction.md and environment including NOTICE, smoke code and vendored modules. No task-root README exists. No paper title, authors, venue, identifiers, repository links or attribution clues from the prohibited list appeared. The task-wide scan found none of the listed usernames, host, group, shared path or mirror strings.
- task.toml names BME-Bench and has no verifier.environment section.

## 4. Fairness and ground truth — 24/25

The instruction and contract specify the edit boundary, immutable sources, module calls, array layout, units, bounds, ordering, calibration, readout and binary acceptance. The public forward model leaves the noisy inverse problem open. There is no exact-output puzzle, convex certificate or prescribed recovery algorithm.

1. In phantom.py, tap 32 aligns to the packet center. Fractional centers split across adjacent integer placements with weights 1−f and f. The second lag is 56+12d−5s samples from the first. The independent input audit passed dimensions, ranges, finite values and margins on every recording.
2. In readout.py the span averages adjacent intervals with endpoint duplication. The first cycle maximum aligns to r. The first maximum from index 120 through 199 gives T using span/200. Interpolation adds zero beyond each cycle. This matches Electrical readout.
3. In grade.py RR uses 5 times the mean absolute successive difference of ordinal R errors within each recording. Voltage RMSEs are taken before averaging recordings. I recomputed all 65 oracle means from the saved rows to within 1e-12 and checked both columns of inclusive limits. The smallest margin was pooled RR at 0.876181 of 1.15 ms, or 23.81%. Worst R error was 4.031669 of 5.25 ms, minimum spacing 522.2574 against 450 ms, and peak ratios 0.966808–1.043197 inside 0.935–1.065. All margins exceed 15% using the spacing floor and allowed peak deviation as denominators.

## 5. Receipts and discrimination — 19/20

Both job locks under synth/b-verify-jobs with the task ID and indicated suffix specify Harbor 0.28.0. Both trial result.json files have null exception_info and agree with verifier/reward.txt. I checked distinct recording IDs and the aggregate entries in verifier/results.json.

| Job | Trial suffix | Reward | Passed | Failed | Coverage |
|---|---|---:|---:|---:|---|
| oracle | MPeQDTM | 1.0 | 174 | 0 | Integrity, 108 recordings, 65 numeric aggregates |
| nop | 57vM5dJ | 0.0 | 1 | 173 | Integrity, 108 missing-head errors, 65 failed aggregates |

Nop attempted every recording. Its aggregate values are null with zero valid records, as required for unavailable predictions. The verifier never scores a partial average.

The standalone-bypass control installed a compiled predictor and separate artifact. It earned 0.0 with 173 failures. The strong control uses quiet covariance whitening, constrained tracking, fractional fits, iterative echo removal and smoothed orientation. It earned 0.0 despite passing all 65 averages and 171/174 checks. Discrimination rests on three individual recordings, each violating both R timing and peak ratio. These are zero-based IDs from the raw control receipt.

| Regime | Recording | Worst R error (ms) | Violating peak ratio |
|---|---:|---:|---:|
| alternans | 5 | 5.73149 | 1.07466 |
| motion_surge | 5 | 6.54849 | 1.07868 |
| receiver_bursts | 1 | 6.05634 | 0.93484 |

Role B identifies evolution round zero. No prior evolution winner is due for replay. The repaired coverage, oracle margins and three independent regime failures meet the release gate.
