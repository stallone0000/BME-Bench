# Role A · Round 2 · bme-136-ieeeacmtcbb-gpupairhmm-high-speed

**Ready for independent verification.** The oracle earned 1.0 in all five graded runs. All six controls earned 0.0. The prior winner and the two-observation baseline cleared the independent reference, then failed 12 and 12 regimes respectively. Across every pooled and individual service ceiling, measured oracle headroom was 16.24–23.17%. The slowest full oracle run had 4.49× time margin.

## What changed

The fixed pileup and evolving candidate haplotypes remain one variant-calling task. The source record in `PROVENANCE.md` maps the pinned Apache-2.0 implementation to the retained four-warp scheduling, coalesced PSSM, multi-tile shuffles, sequence conversion and reduction. The new code makes a persistent boundary a valid initial condition for a later and longer directional PairHMM sweep. The workloads and service targets are synthetic systems tests.

* **Irreversible decisions.** Only an actual prior join fragment may enter the cache. A planner can spend additional work on a current cut to make that boundary available to multiple future candidates. Shorter ancestors cannot be recovered later from their descendants. When a subclade disappears, retaining its state competes with the active panel. Streams run ten epochs, with staggered or abrupt replacement, occasional re-entry, shared inner sequence, recurrent alleles, sparse private branches and recombinant candidates. The read, quality, gap and repeat regimes include tile boundaries, ambiguous letters and underflow.
* **Execution.** Full-key exact hits remain free. In resume mode the driver finds the longest eligible same-side ancestor, removes those bases from the sequence before upload and sorts the physical jobs by remaining length. The warp sees a read-specific device pointer. Its initialization must preserve all rows and accepted totals, including the first left diagonal from the preceding lane or tile. The backward boundary excludes initial insertions and stops at the cut. All joins and cache compaction stay on the GPU.
* **Resource tradeoffs.** Six integer ratios constrain left and right residual cell counts, full boundary records, full-candidate skew, fill/drain plus within-block waiting, and admissions. Every regime and the pool are tested separately. Extra checkpoint cuts compete with sharing and skew. Smaller residuals can increase block imbalance. The driver executes each epoch before reading its successor. The old winner chooses the legal default mode.
* **Oracle.** Directional tries accumulate per-node support, cached depths and distinct live descendant demand. The planner ranks connected sets of shared cuts, updates marginal costs and selects nonoverlapping restart ancestors. Moving a current seam can materialize a selected ancestor. The planner prices both sides of the changed join and retains useful inactive entries if capacity remains. It sees neither future panels nor generator state.

## Mechanical exclusion of exact-hit-only plans

The job had no final workspace snapshot. `recover-r1.py` replayed the recorded source edits against the archived starter. The recovered files and byte-preserving injector are in `a-controls/r1_winner/`. `r1-identity.py` reproduced all 78 archived numerators and denominators exactly. The current fixed driver accepted all three unchanged editable regions. The original control passed the build, numerical and causal checks.

There is also a bound independent of the winning policy. Within each stream let f(k) count all candidate occurrences over all epochs for which full directional key k is an admissible fragment. Charge an occurrence using k the amount floor(10⁶ |k| / f(k)) / 10⁶. All occurrences using k together pay at most |k|. Without partial restarts the first use must execute at least that length, even with unlimited cache and hindsight. For each occurrence, independently minimize the two charges summed over a single legal cut. Weight these minima by the stream's total read length and divide their sum by N. This lower-bounds L + R for every exact-hit-only plan.

`r2-bound.sh` computes the bound using integer arithmetic. The three pooled lower bounds are 0.2467782, 0.2468184, 0.2469257 against a combined 0.1860 ceiling. Every individual regime exceeds its combined 0.1890 ceiling as well, with a minimum bound of 0.2380114. See `r2-verify/bound.log`. Thus exact caching alone cannot satisfy the work budgets even if the admissions ceiling is dropped.

## Container evidence

Offline arm64 Docker on NVIDIA GB10 SM 12.1, two CPUs, 3 GiB memory with swap disabled, one GPU available on this host. All containers used `--rm` and the requested `bmebench-a-bme-136-ieeeacmtcbb-gpupairhmm-high-speed:r2` tag. The two image builds differ only in public documentation and Compose comments. The source and verifier digests are recorded in the run logs. Fresh runs replace only the generator seed in a private copy. During calibration an earlier shorter-flank panel allowed the two-observation policy to pass a host-side cost simulation. Increasing the conserved sequence relative to the variable arms made the cost of delayed admission measurable. Final ceilings and generator were frozen before the two held-out seeds.

| Run | Seed | Cases | Reward | Build s | Engine s | Verifier s | Sampled MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev2` | 705832 | 19/19 | **1.0** | 10.53 | 12.69 | 99.28 | 292.5 | 840.8 |
| `dev3` | 705832 | 19/19 | **1.0** | 15.92 | 13.91 | 133.58 | 289.5 | 840.5 |
| `fresh1` | 583761944 | 19/19 | **1.0** | 9.59 | 14.36 | 113.93 | 289.5 | 847.8 |
| `fresh2` | 583761944 | 19/19 | **1.0** | 11.85 | 12.14 | 129.57 | 289.5 | 838.9 |
| `fresh3` | 420096137 | 19/19 | **1.0** | 7.20 | 9.73 | 109.97 | 289.5 | 835.6 |
| `r1_winner` | 705832 | 6/19 | **0.0** | 10.67 | 12.11 | 102.56 | 304.9 | 762.5 |
| `r1_with_resume` | 705832 | 6/19 | **0.0** | 10.46 | 20.85 | 136.85 | 299.2 | 768.0 |
| `strong_competent_baseline` | 705832 | 6/19 | **0.0** | 9.87 | 12.77 | 114.58 | 289.6 | 849.2 |
| `decoupled_or_static` | 705832 | 6/19 | **0.0** | 14.92 | 13.82 | 131.02 | 289.3 | 778.4 |
| `standalone_bypass` | 705832 | 3/6 | **0.0** | 7.74 | 5.98 | 21.03 | 325.0 | 2192.3 |
| `nop` | 705832 | 3/6 | **0.0** | 4.14 | 4.59 | 14.58 | 305.9 | 2188.1 |

Timing margins are limit divided by slowest oracle time. Build 15.07×, pooled invocation 8.35× and total verification 4.49×. The standalone replacement is built and smoke-tested before the verification timer starts. The auxiliary edge suite includes 1–256 base reads, 2–512 base haplotypes, 1–96 slots, resumed and exact boundaries and a minimum observed exponent of -1371. The independent C++ checker recomputes full boundaries and unsplit answers. The causality probes compare the mode, cuts and retained keys in order under future mutation and stream permutation.

| Seed | Checked boundaries | Checked answers | Resumed read-jobs | Saved DP cells | Min exponent |
|---:|---:|---:|---:|---:|---:|
| 705832 | 21,542 | 33,412 | 14,844 | 282,172,412 | -1223 |
| 583761944 | 21,568 | 33,398 | 14,868 | 282,608,782 | -1229 |
| 420096137 | 21,570 | 33,394 | 14,876 | 282,662,711 | -1217 |

The seed repeats agreed on every metric fraction and numerical summary. Additionally `r2-repeat.sh` compared full binary output hashes for two independent engine executions on each of the three seeds. See `r2-verify/repeat.log`. Both starter and installed oracle passed `make smoke`.

## Service margins and controls

Headroom is 100 × (1 − measured fraction / ceiling). These ranges use the unrounded integer ratios over all five runs, including every individual regime. `r2-report.py` asserts every fraction falls within 15–24% headroom and checks that the individual raw sums exactly reproduce the pooled data.

| Axis | Pool cap | Regime cap | Pool headroom | Regime headroom |
|---|---:|---:|---:|---:|
| L | 0.0930 | 0.0945 | 18.40–18.75% | 16.68–22.02% |
| R | 0.0930 | 0.0945 | 18.11–18.36% | 17.07–21.56% |
| M | 0.3980 | 0.4050 | 18.85–19.00% | 18.83–22.82% |
| S | 0.0504 | 0.0512 | 17.97–18.68% | 16.72–22.30% |
| W | 0.0930 | 0.0946 | 19.56–19.75% | 16.24–23.17% |
| C | 0.0153 | 0.0156 | 18.58–18.62% | 19.24–22.12% |

| Implementation | Failed regimes | Resumed read-jobs | Pooled L / R / M / S / W / C |
|---|---:|---:|---|
| `dev2` | 0/12 | 14,844 | 0.075726 / 0.075923 / 0.322369 / 0.041037 / 0.074746 / 0.012451 |
| `fresh1` | 0/12 | 14,868 | 0.075566 / 0.076162 / 0.322894 / 0.040985 / 0.074806 / 0.012456 |
| `fresh3` | 0/12 | 14,876 | 0.075891 / 0.076054 / 0.322962 / 0.041345 / 0.074630 / 0.012457 |
| `r1_winner` | 12/12 | 0 | 0.142809 / 0.142658 / 0.285347 / 0.035431 / 0.050310 / 0.055459 |
| `r1_with_resume` | 12/12 | 50 | 0.142506 / 0.142306 / 0.285347 / 0.035431 / 0.050754 / 0.055459 |
| `strong_competent_baseline` | 12/12 | 11,342 | 0.096618 / 0.095148 / 0.322339 / 0.041361 / 0.072108 / 0.012151 |
| `decoupled_or_static` | 12/12 | 64 | 0.148658 / 0.147571 / 0.297528 / 0.038276 / 0.053652 / 0.068329 |

* `r1_with_resume` gives the original cut and admission policy the full working restart-aware CUDA code, with restarts enabled.
* `strong_competent_baseline` uses the oracle's component search, residual costs, strategic recutting, GPU kernels and cache ranking. It requires two observations of a branch before spending admission bandwidth. This protects against short-lived branches but loses the second epoch of savings on new lineages.
* `decoupled_or_static` optimizes current cuts first, then ranks produced keys by length, multiplicity and decayed value. It can resume jobs, without moving cuts to create ancestors.
* `standalone_bypass` builds a working full oracle outside the workspace and installs only its executable. It passes the public smoke interface. The clean source rebuild ignores that executable. This and the untouched `nop` fail numerical checks before the SLA stage.

## Handoff

`PUBLIC-HANDOFF.md` contains 14 public digests. The public workspace has only the fixed source, minimal interface check, license, contract and build files. No hidden workloads or control code are copied into it. The full package was checked for identifying metadata, external locations and symlinks. Private logs are in `r2-verify/<run>/results.json`, `reward.txt` and sibling run logs. Reproduce with `bash r2-verify/replay.sh` from this directory. The Role B report in this directory describes the previous round. Round 2 validation here is Role A's Docker evidence, with independent review still pending.
