# Round 2 independent verification

**Return to Role A.** Native Harbor 0.28.0 gave the oracle 0.0. All twelve courses passed their local limits and physical checks. The pooled Sensitivity ratio exceeded its ceiling by 4.5067%. Both Burden statistics also missed the requested 15% release margin.

## Blind design and execution

I checked the public handoff, task text, image and framework before setting aside the existing tests unread. The public files match the handoff and contain no identifying leaks. The Apache license links are standard. The authorized ARM64 image inherits root. The task is a CPU dose engine with explicit numerical and causal rules. No material contract ambiguity surfaced. After freezing the eight verifier files I confirmed the seeded randomized decomposition in the upstream sparse plus low rank utility and the lifted variable constraint in the upstream optimization module.

The hidden suite uses seed 370081 + 137i for zero-based course i. Each pair varies field angles, organ volumes, voxel count and fraction size. Four nearby primary rays per field follow projected voxel coordinates. Dense scatter has positive factors and additive unresolved noise. Every schedule rotates a restricted field. Bilinear shifts conserve field gain at edges. Each family contributes 1/6 of the mean. The score also checks every individual ceiling.

| IDs | Family | Fields × rows × columns | Fractions | Stress |
|---|---|---|---:|---|
| 0–1 | drift | 4×5×6 | 5 | signed lateral drift |
| 2–3 | alternating | 5×5×5 | 4 | reversing vertical shift |
| 4–5 | output_loss | 4×6×6 | 6 | narrow sweeps and 0.70 gain |
| 6–7 | short_course | 3×6×7 | 2 | 1.20 gain and large fraction size |
| 8–9 | late_squeeze | 5×5×6 | 8 | two restricted terminal fractions |
| 10–11 | mixed_angles | 6×6×6 | 5 | larger independent shifts |

The trusted parent checks both prefixes and the empty initializer, snapshots regular Python source, calls split, keeps CSR support fixed and assigns both variables in the lifted CVXPY expression. Separate unprivileged processes receive private inputs. Only numeric responses cross back. Each command is committed before updating the four ledgers. The grader independently computes full reference dose, sweep charges, target coverage by count, mean organ dose and the hottest fractional 10% by volume for each biological path. Z separates fields and fractions. The watchdog samples aggregate RSS every 100 ms with a 3 GiB limit and enforces the 548/550 second deadlines. Isolation assumes the contract prohibition on side channels and background processes. Manual runs disabled networking. The public TOML does not explicitly set allow_internet.

## Native results

| Agent | Reward | Pass / fail | Exceptions | Harbor verifier seconds | Internal seconds | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 0 / 12 | 0 | 21.024742 | 19.775680 | 413519872 |
| nop | 0.0 | 0 / 12 | 0 | 2.690609 | 1.954886 | 286883840 |

The 600 second outer timeout covers 28.54 times the measured oracle stage. A missed pooled ceiling fails every course. The following unused percentages equal 100 × (1 − measured / ceiling). The maximum is over all six pair maxima.

| Measurement | Statistic | Ceiling | Oracle | Unused | Strong | Round 1 |
|---|---|---:|---:|---:|---:|---:|
| Kernel | Mean | 0.0247 | 0.009913589251452547 | 59.8640% | 0.008813902326550332 | 0.008712003720802984 |
| Kernel | Max | 0.0288 | 0.011785828097055659 | 59.0770% | 0.010156280451460076 | 0.010025261675935067 |
| Fields | Mean | 0.00264 | 0.002028435380823634 | 23.1653% | 0.0015671496652671117 | 0.001971823526565673 |
| Fields | Max | 0.00336 | 0.0023177757363958876 | 31.0186% | 0.0018702202844254614 | 0.0023681748854185473 |
| Sensitivity | Mean | 0.00077 | 0.0008047013943789697 | -4.5067% | 0.0009252476616319246 | 0.0012066933167190418 |
| Sensitivity | Max | 0.00115 | 0.0009226860945058714 | 19.7664% | 0.0010418375764820165 | 0.0014316778150861153 |
| Delivery | Mean | 0.00101 | 0.0005056241392462948 | 49.9382% | 0.001367535748080212 | 0.0016841545245962783 |
| Delivery | Max | 0.00137 | 0.0005803661272041264 | 57.6375% | 0.0016420491164122963 | 0.002003018179123216 |
| Target | Mean | 0.0168 | 0.002059486052029668 | 87.7412% | 0.0037083119759122336 | 0.004840326547392866 |
| Target | Max | 0.0181 | 0.00459540530484673 | 74.6110% | 0.004793293609783667 | 0.011672051237611324 |
| Burden | Mean | 0.54 | 0.46200791301088384 | 14.4430% | 0.457491809226928 | 0.45659174688338383 |
| Burden | Max | 0.548 | 0.4665446400789126 | 14.8641% | 0.46096308223486543 | 0.46080671996026007 |

## Discrimination and fault injection

| Control | Pass | Fail | Reward | Observed failure |
|---|---:|---:|---:|---|
| nop | 0 | 12 | 0.0 | zero command, dose and coverage |
| standalone-bypass | 0 | 12 | 0.0 | compiled least squares replacement fails the optimization prefix check |
| static | 0 | 12 | 0.0 | constant 0.70u violates sweep and pooled quality |
| strong | 0 | 12 | 0.0 | pooled Sensitivity and Delivery, six individual Delivery failures |
| archived Round 1 weighted | 0 | 12 | 0.0 | pooled Sensitivity and Delivery, ten individual Delivery failures |
| crash | 0 | 12 | 0.0 | worker exception |
| shape | 0 | 12 | 0.0 | matrix in place of a vector |
| nan | 0 | 12 | 0.0 | nonfinite command |

The independent strong baseline uses masked completion, block scaling, joint weighted L-BFGS fitting of both factors and supported coefficients, and receding convex optimization. It explicitly models the current transfer and a future block with averaged windows. Supporting planes enforce weighted biological tails. All physical checks passed. Both alternating, late_squeeze and mixed_angles courses failed the individual Delivery limit. The archived replay concatenates the original Round 1 weighted refit and planner with the frozen prefixes.

## Counterexample and repair evidence

Use all twelve courses for the pooled counterexample. Course 1 has the highest oracle Sensitivity at 0.0009226860945058714. Course 8 has the highest Burden at 0.4665446400789126. The independent replay in check.py calculates region moments separately and uses explicit adjacent pairs for Burden. All twelve pairs of measurements agreed with Harbor within 1e-9 relative tolerance. The 15% release targets are at most 0.0006545 pooled Sensitivity, 0.459 pooled Burden and 0.4658 maximum Burden.

A private feasibility test in probe2.sh changed calibration weights from (20, 140, 135) to (35, 550, 135), increased the optimizer iteration cap from 100 to 280 and raised the controller regularization from 0.05 to 0.34. It passed 12/12 in offline Docker in 25.5834 seconds. Sensitivity reached 0.0006425760717340519 pooled and 0.0007477309505331348 maximum. Burden reached 0.45728349665008744 pooled and 0.46240175597930017 maximum. The smallest unused margin was 15.3179%. The separate probe with cost 4 and original regularization passed but missed Burden headroom. These are post-freeze diagnostic copies. Role A should validate the proposed settings against development and fresh courses before replacing the oracle. The shipped solution and public limits are unchanged.

## Reproduction from repository root

The native script resets the two designated job directories. The original trial metadata, verifier JSON, manual control outputs, audit log, frozen manifest and cleanup receipt are under b-controls/r2blind. The manual image was removed.

```bash
id=bme-132-medicalphysi-compressed-radiothera
c=$PWD/authoring/$id/b-controls/r2blind
(cd tasks/$id/tests && sha256sum -c "$c/frozen.sha256")
bash "$c/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$c/prepare.sh"
for role in nop standalone-bypass static strong archived crash nan shape; do
  bash "$c/manual.sh" "$role"
done
bash "$c/check.sh"
bash "$c/probe2.sh"
(cd "$c" && python3 table.py)
docker rmi -f bmebench-b-$id:verify || true
```
