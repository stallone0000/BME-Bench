# Role C independent audit · bme-113-cell-perturb-multimodal-a-platform

**ready_for_luna · 94/100 · zero blocking defects**

## 1. Full text and upstream integration

- The seed lists Cell, 2025, DOI 10.1016/j.cell.2025.05.022. The local links resolve to 177,763 characters and a valid 77-page PDF. Both are the November 2024 preprint. I applied the year test to the publication and independently checked the [2025 full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12324982/pdf/). Its 209-gene imaging panel, Data Processing Pipeline and code availability statement corroborate the preprint. The dated distinction matters when using the private line references.
- Local paper lines 839–842 and the published paper identify [the same official repository](https://github.com/weallen/InVivoMultimodalPerturbation). Origin matches and the clean checkout HEAD equals seed eaa0fd169ecbeb0fb98e01ccbb2c0eff4dded84b.
- PROVENANCE.md maps Fig S5A and Methods 2033–2061 to pipeline/pftools/pipeline/processing. I compared registration.py 12–18, spot_decoding.py 393–417 and molecules.py 203–225 with the packaged code. The trusted grader calls phase correlation before residual fitting, resamples every plane, then uses normalized trace decoding, magnitude and distance rejection, and cell counting to score the output. Exact tie handling and raster membership are documented adaptations. The standalone control confirms the module requirement. Source inspection establishes the upstream dependency.

## 2. Authenticity, runtime and anonymity

- The seeded simulator generates displaced fiducials and multichannel 3D Gaussian emissions with dropout, debris, gain, mixing, Poisson and read noise. The oracle fits bead centres and affine motion, separates colours, fits and subtracts overlapping sources and refines their positions and brightness. solve.sh installs only the two module implementations. No test reads, seed lookup or stored answers. The contract specifies measurement laws and evaluation while leaving reconstruction open.
- Docker inspection confirmed arm64 and inherited root for bmebench-base-compbio-gpu:arm64. CPU only, two CPUs, zero GPUs, no compose needed. No network or installation step. Fixed seeds and single-thread library settings support repeatability. The container allocation is 4096 MB. The verifier enforces the separate 3 GiB combined RSS budget by 80 ms sampling, which can miss short spikes. Oracle peak was 320,602,112 bytes, with no VRAM. The 580 s deadline inside 600 s leaves ample time without timing-based scoring.
- All ten public handoff hashes and seven frozen verifier hashes matched. Fixed package copies match byte for byte. Reviewed instruction and entire environment, with no root README present. No identifying title, author, journal citation, paper identifier or repository URL. Cell references describe biological cells. Full task scan found none of the listed private names, host, group, paths or mirrors. No symlinks in task. Metadata names BME-Bench and contains no verifier.environment table.

## 3. Native receipts and discrimination

I inspected both job and trial artifacts under synth/b-verify-jobs with the task ID and suffixes below. Both locks specify Harbor 0.28.0 and Docker. Each job completed one trial with zero errors. Both trial result files have null exception_info and valid rewards matching verifier/reward.txt. No Harbor rerun.

| Suffix | Trial ending | Reward | Evidence in verifier/results.json |
|---|---|---:|---|
| -oracle | cWLPJg8 | 1.0 | All 12 fields plus mean scored and passed |
| -nop | a35hWDm | 0.0 | 0/13 passed. First field exited, remaining 12 entries incomplete |

The nop stdout shows the starter registration stub raising NotImplementedError. This is the expected fail-closed path. Only the oracle completed the numerical suite among these two trials.

I checked B-REPORT.md against b-controls/independent scripts and raw results. Standalone bypass and static each earned 0.0. The competent baseline fits affine correspondences, corrects mixing and gains, fits Gaussian peaks and groups them by code. It scored all fields and earned 0.0, failing miss and profile in all 12 including dim, crowded and bleed. Mean miss was 0.16021 and profile 0.17250. Progress history shows initial authoring and repairs with no prior evaluation winner.

## 4. Fairness and ground truth

Compared instruction and CONTRACT.md with fields.py, worker.py, grade.py and fixed processing files. Source collection, shapes, floating types, geometry, acquisition ranges, validity checks, all six error definitions and both inclusive limit vectors agree. The fixed stages are protected by byte comparisons and run in the parent. The unprivileged worker receives read-only arrays.

1. In a direct offline Docker probe on a 101-row grid, a vertical slope of −5 gave determinant 0.90 and passed. −5.01 failed, as required by the normalized reference-to-detector convention.
2. A second probe placed a trace at (0.5,0.5,0.5) with only voxel (1,1,1) positive. An active/blank tie counted once for row zero. Increasing the blank-only component by one float64 step caused rejection.
3. grade.py pairs by label in original order, doubles axial differences before squaring, admits equality at 1.25 and uses cost 1,000,000 before discarding forbidden assignments. This exceeds any possible sum of valid costs. Profile counts include unmatched predictions, while brightness log errors use matched pairs only.

I recomputed all six unweighted means from the 12 oracle records and compared all 78 values with public limits. Margins below are percentages of the applicable limit remaining.

| Axis | Mean margin | Worst field margin |
|---|---:|---:|
| Registration | 78.82 | 80.64 |
| Miss | 29.51 | 29.99 |
| False discovery | 28.95 | 38.91 |
| Localization | 29.03 | 23.67 |
| Photometry | 25.03 | 21.54 |
| Profile | 29.84 | 27.99 |

The minimum margin exceeds 15%. The score reflects the local preprint version, sampled memory accounting and synthetic scope. All required gates pass.
