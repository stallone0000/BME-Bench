# Role B independent verification · Round 1

**Return to Role A.** The projected gradient baseline earns 1.0 on all twelve courses with a single-fraction planner. It uses only public information. This violates the discrimination requirement. Keep the frozen measurements for comparison.

## Blind design and audit

The nine public hashes match the handoff. The public files contain no identifying source or host details. The Apache license contains its standard license URLs. The image inherits root from the authorized ARM64 physics and robotics base. The task describes offline work and contains no explicit allow_internet setting in task.toml. Manual controls ran without networking. The contract specifies the formulas and inclusive boundaries. No clinical use is intended.

The earlier tests were set aside unread. The independent suite was hashed in `b-controls/r1/frozen.sha256` before opening the solution. Subsequent upstream inspection confirmed the randomized SVD split and lifted CVXPY objective and constraints. The trusted verifier uses both framework prefixes from the public files. It checks submitted prefixes and package initializer, runs split, constructs the lifted problem and assigns registered fluence and latent variables. The helper remains optional for candidates.

The six families use two variants each. Seed 78211 + 197 times family index + variant fixes all draws. Primary coefficients use field projections with truncated Gaussian spread. Dense scatter combines positive factors with unresolved texture. The variants mirror anatomy, reverse a smooth response gradient and vary volumes and organ parameters. Each fraction changes field output and redistributes intensity within its own field. Commissioned sweep windows rotate the most restricted field.

| Family | Grid | Fractions | Rank | Stress |
|---|---|---:|---:|---|
| short | 4×5×6 | 2 | 4 | limited recovery and 3.8 Gy fractions |
| drift | 5×6×6 | 6 | 6 | progressive output decline |
| reversal | 6×5×7 | 5 | 7 | alternating lateral offsets |
| asymmetric | 4×7×8 | 4 | 5 | sustained superior offset |
| output | 7×6×6 | 7 | 8 | rotating 0.71 and 1.17 gains |
| long | 8×5×8 | 8 | 10 | 320 beamlets and long accumulated history |

Each family contributes two of twelve equally weighted courses. Only Python source is snapshotted. Separate unprivileged workers receive private input copies and return fixed-size float64 data. Planning receives current telemetry and prior ledgers only. Each command is committed before advancing the transfer generator. The scorer checks cap, sweep, both dose paths, fraction peaks, organ means and split-volume biological hot tails, target counts and every individual field contribution. It rejects malformed or nonfinite outputs. Visible RSS is sampled at 100 ms with a 3 GiB ceiling. TERM at 548 s precedes KILL by 2 s. Workers have 15 s to exit. The verifier does not claim to sandbox arbitrary malicious code or detect every covert channel.

## Native Harbor 0.28.0

| Agent | Reward | Verify seconds | Exceptions | Peak sampled bytes |
|---|---:|---:|---:|---:|
| oracle | 0.0 | 73.731173 | 0 | 585519104 |
| nop | 0.0 | 3.992740 | 0 | 241311744 |

The 600 s outer timeout provides 8.138× oracle verification time. The required minimum is 4×. The initial CLI attempt failed its Docker availability check before starting a trial. The table uses the completed retry. Native receipts are in `synth/b-verify-jobs/bme-132-medicalphysi-compressed-radiothera-oracle/bme-132-medicalphysi-compressed__4Giz9dn/verifier` and `synth/b-verify-jobs/bme-132-medicalphysi-compressed-radiothera-nop/bme-132-medicalphysi-compressed__JQq6wq2/verifier`.

The native oracle passes eight individual courses before failing the exact cap in output variant 0. The runtime ratio only covers this partial evaluation. Full-suite timing remains unverified. Native nop returns an all-zero vector and fails the first course. Both rewards are 0.0.

For diagnosis only, `diagnose.sh` runs the unchanged oracle and logs cap violations while continuing with the original commands. It uses the frozen scoring formulas and cloned arguments in a single process. The maximum absolute discrepancy across the first 48 native measurements is 0.0. All oracle measurements below are diagnostic, with no valid native pooled score. The complete replay is in `diagnostic.jsonl`.

## Discrimination

| Candidate | Pass | Fail | Reward | Observation |
|---|---:|---:|---:|---|
| nop | 0 | 12 | 0.0 | Zero fluence |
| standalone-bypass | 0 | 12 | 0.0 | Compiles and replaces framework |
| static | 0 | 12 | 0.0 | Fixed 0.9 nominal command |
| archived | 0 | 12 | 0.0 | Archived Round 0 weighted completion and nominal optimization |
| strong | 0 | 12 | 0.0 | Matrix completion with feedback QP |
| weighted | 12 | 0 | 1.0 | Same QP with projected sparse refit |
| crash | 0 | 12 | 0.0 | Planner exception |
| shape | 0 | 12 | 0.0 | Two-dimensional command |
| nan | 0 | 12 | 0.0 | Nonfinite command |

An early rejection counts all unfinished cases as failures. A pooled failure invalidates every case. The plain completion controller fails individual Delivery in these families — asymmetric, drift, long, output, reversal, short. The stronger control performs 40 low-rank completion iterations and 55 nonnegative projected gradient steps on the original support. Its residual gradient is 0.01 E + E P Pᵀ + G Gᵀ E with step 0.54. Each fraction it solves a convex quadratic program using the current transfer, remaining target deficit, organ and smoothness penalties, exact sweep constraints and conservative residual dose bounds. It does no future transfer forecasting or multi-fraction optimization.

Round 0 fails pooled Delivery at 0.0033569887572632746 against 0.00268 and Target at 0.02249125332671365 against 0.0182.

## Ceiling comparison

Headroom is 100 times (ceiling − oracle) / ceiling. The table uses unrounded measurements for comparisons.

| Axis | Aggregation | Oracle | Strong refit | Plain completion | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|
| Kernel | mean | 0.019553894116840866 | 0.019808700501017892 | 0.01776689456654142 | 0.0352 | 44.449% |
| Kernel | maximum | 0.02249272387398676 | 0.02251173123835964 | 0.020976100773216245 | 0.0376 | 40.179% |
| Fields | mean | 0.002020872637294687 | 0.0018747286449107422 | 0.00400452263345966 | 0.00461 | 56.163% |
| Fields | maximum | 0.0025495873592046464 | 0.0024678325856044058 | 0.004431292720197582 | 0.00502 | 49.211% |
| Sensitivity | mean | 0.0006737511266114721 | 0.0015373199273669067 | 0.001958565351149944 | 0.00213 | 68.368% |
| Sensitivity | maximum | 0.0009569232232926688 | 0.0018669984263354016 | 0.0024857873903620558 | 0.0025 | 61.723% |
| Delivery | mean | 0.0008464578522012232 | 0.00210496423900566 | 0.0035032919769745724 | 0.00268 | 68.416% |
| Delivery | maximum | 0.0011786797237688018 | 0.002298072225027713 | 0.003862358786566712 | 0.00308 | 61.731% |
| Target | mean | 0.013217279588056066 | 0.013792415023576548 | 0.013792303820267629 | 0.0182 | 27.378% |
| Target | maximum | 0.013819564604418445 | 0.014170827460602966 | 0.014176108648412762 | 0.0247 | 44.050% |
| Burden | mean | 0.4279535873302102 | 0.4186281161865655 | 0.41863648587311336 | 0.537 | 20.307% |
| Burden | maximum | 0.4351807862337031 | 0.42259241912165496 | 0.42257048377103396 | 0.553 | 21.305% |

### Physical violations in diagnostic replay

- Course 8 (zero based) — step 5 min 3.1876016605407897e-05 max 3.795 cap 3.7949999999999995, step 6 min 1.989299870321775e-06 max 3.795 cap 3.7949999999999995
- Course 9 (zero based) — step 3 min 0.7851684945970426 max 3.795 cap 3.7949999999999995

## Reproduction and repair

Run from the repository root on the ARM64 host.

```bash
id=bme-132-medicalphysi-compressed-radiothera
b=authoring/$id/b-controls/r1
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/manual.sh" nop standalone-bypass static archived strong weighted crash shape nan
bash "$b/native.sh"
bash "$b/diagnose.sh"
docker rmi -f bmebench-b-$id:verify || true
```

Fix the exact cap independently of the benchmark difficulty. In the output family, F = 7, R = 7 × 2.3 and cap = 1.65 × 2.3 = 3.7949999999999995. The normalized cap multiplied back into machine units yields 3.795, one float64 step too high. Clip the final command in machine units as the last operation. Keep the no-tolerance comparison.

The counterexample is `weighted.inc` paired with `optimization.inc`. The complete per-course receipts are beside the scripts. The key weakness is that the field profiles also approximate the delivered commands well. A fixed sparse correction suffices even with no anticipation. Test a revised commissioning distribution with more localized nonuniform fluence, moving organ tradeoffs and later restricted windows, then check that a causal solution has feasible reserves and at least 15% margin. Benchmark the full remaining-course solver on the long courses when setting the workload. Preserve the public measurement definitions or publish any changed constraints before regrading.
