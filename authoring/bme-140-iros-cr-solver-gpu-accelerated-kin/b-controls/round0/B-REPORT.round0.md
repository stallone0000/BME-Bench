# Independent verification, round 0

**Return for repair.** The reference planner fails six feasible scans and the pooled test. The independent standard solver passes every test. Changing just the ceilings cannot fix that ordering.

## Public review and freeze

All ten hashes matched PUBLIC-HANDOFF.md. No identifying paper, author, venue, source link, local path, host, username or mirror was found in the task material. The Apache license contains its organizational copyright notice and license URLs. The approved physics-robotics arm64 image inherits root. This is CPU-only per task.toml and the contract. The two class interfaces, chained constant-curvature geometry and routed tendon model form a real package task. I found no scoring ambiguity. The public input domain specifies no two-band obstacle layout or small-excursion prior.

I set aside the pre-existing tests unread in b-controls/original. I froze the new five files in b-controls/frozen.sha256 before opening the solution. No thresholds or workloads were changed after freeze.

## Workload and grading

Each family has two mandatory scans, one forward and one reversed with different phases. The pooled test is mandatory. The binary reward gives no partial credit. Each scan contributes 1/12 of each pooled power mean. Seeds are 93021 + 137 i. The 33-knot commands combine three rotating cumulative-bend modes and linear drift. Targets add nonstationary translation and rotation perturbations. Six to ten moving spheres track local shaft normals. Alternating azimuth forces closest approach between knots. The final family applies this motion to every exclusion. The other families cover straight endpoint limits, proximal reversal, distal bending, lag near both bounds and cross-axis gain variation.

The grader checks fixed source hashes, stages only Python modules, invokes both package classes as an unprivileged worker and reads fixed-size numeric results. It independently computes the calibrated mixture, stable exponential transforms, cumulative cable projections, simultaneous swept closest approaches for disks and spheres and all eligible self-pairs, individual limits and pooled power means. It checks the ramp and plan, shape, finite values, dtype and endpoints. It permits equivalent internal algorithms as the contract requires. No GPU is requested. The single worker has 2500 MiB address space, 510 s and capped binary output. Manual solver replays used 3 GiB containers. A NaN-return probe failed closed with 0/13. No malformed case dictionaries were passed to the planner.

## Native Harbor 0.28.0

| Agent | Trial | Pass | Fail | Reward | Verify seconds | Timeout ratio | Exceptions |
|---|---|---:|---:|---:|---:|---:|---:|
| oracle | bme-140-iros-cr-solver-gpu-accel__pDkZCtf | 6 | 7 | 0.0 | 11.904496 | 50.40× | 0 |
| nop | bme-140-iros-cr-solver-gpu-accel__2PZB9fb | 0 | 13 | 0.0 | 4.301287 | 139.49× | 0 |

## Discrimination

| Control | Pass | Fail | Reward | Method |
|---|---:|---:|---:|---|
| nop | 0 | 13 | 0.0 | Starter |
| standalone-bypass | 0 | 13 | 0.0 | Compiled and ran standalone response and saved answer outside arm |
| static | 0 | 13 | 0.0 | Correct response with open-loop endpoint ramp |
| strong-competent-baseline | 13 | 0 | 1.0 | Full-batch damped Gauss–Newton with line search |

The strong solver starts from the public ramp. It uses finite-difference pose derivatives, exact current and predecessor response Jacobians, analytic motor differences, three-scenario pose residuals, bend and motor penalties and swept exclusion penalties with increasing weights. It has no fixture access or special initialization. Self-clearance is independently checked in replay. Only three of four controls were rejected. There is no prior winner in round 0.

## Numeric comparison

Worst scan value or pooled value as labeled. Headroom is 100 × (limit − value) / limit for ceilings, reversed for floors. Negative values fail. Full precision is in the trial and control JSON files.

| Metric | Limit | Oracle | Strong | Feasible witness | Oracle headroom |
|---|---:|---:|---:|---:|---:|
| peak command | ≤ 1.86 | 1.90642485436 | 1.38716959095 | 1.38716959095 | -2.496% |
| peak realized | ≤ 1.86 | 1.82782940627 | 1.41408685077 | 1.41223548232 | 1.730% |
| peak speed | ≤ 3.9 | 10.2030584076 | 2.18661916789 | 2.01099809855 | -161.617% |
| peak accel | ≤ 13.7 | 58.6190775522 | 6.57371104008 | 5.34660590902 | -327.876% |
| peak position | ≤ 2.26 | 14.5081478798 | 1.15110718419 | 1.25233238328 | -541.953% |
| peak rotation | ≤ 1.59 | 11.0322511587 | 0.939410990633 | 1.07282284473 | -593.852% |
| peak obstacle | ≥ 0.54 | -4.94092356777 | 0.688168777858 | 0.790000039972 | -1014.986% |
| peak selfgap | ≥ 0.54 | 4.44836868619 | 4.55896089683 | 4.55868758681 | 723.772% |
| scan P | ≤ 1.28 | 7.49905408916 | 0.691919654379 | 0.735351730255 | -485.864% |
| scan R | ≤ 0.88 | 5.84479998239 | 0.553545337085 | 0.62902646571 | -564.182% |
| scan V | ≤ 1.39 | 2.6134913838 | 0.924850341986 | 0.938046022329 | -88.021% |
| scan A | ≤ 4.68 | 15.0941743866 | 2.22057144708 | 2.30830118865 | -222.525% |
| scan J | ≤ 24.4 | 152.304657181 | 9.77784611393 | 7.86708923303 | -524.199% |
| pooled P | ≤ 0.9 | 5.28986596457 | 0.609562683836 | 0.674159609377 | -487.763% |
| pooled R | ≤ 0.725 | 4.10353794071 | 0.459378909104 | 0.567999950291 | -466.005% |
| pooled V | ≤ 1.13 | 1.53100740421 | 0.88858220263 | 0.938046022329 | -35.487% |
| pooled A | ≤ 3.32 | 7.31711566163 | 2.13467877702 | 2.27827117129 | -120.395% |
| pooled J | ≤ 15 | 71.3571027675 | 8.94012687172 | 7.68941752422 | -375.714% |

## Counterexamples

| Index | Regime | Oracle failures | Strong failures |
|---:|---|---|---|
| 0 | straight departure | position, rotation, P, R, J | none |
| 1 | straight departure | speed, accel, position, rotation, P, R, V, A, J, obstacle | none |
| 2 | proximal reversal | none | none |
| 3 | proximal reversal | none | none |
| 4 | distal sweep | none | none |
| 5 | distal sweep | command, speed, accel, position, rotation, P, R, V, A, J, obstacle | none |
| 6 | lag transition | speed, accel, position, rotation, P, R, V, A, J, obstacle | none |
| 7 | lag transition | speed, accel, position, rotation, P, R, V, A, J, obstacle | none |
| 8 | gain shear | speed, accel, position, rotation, P, R, V, A, J, obstacle | none |
| 9 | gain shear | none | none |
| 10 | crossing exclusions | none | none |
| 11 | crossing exclusions | none | none |
| 12 | pooled | P, R, V, A, J | none |

Scan 8 uses seed 94117. Its gain shear and ten moving spheres violate no input bounds. The reference planner reaches −4.940924 mm separation where +0.54 mm is required. The independent solver remains above +0.68 mm. For a separate sweep check, scan 10's witness has a 2.986894 mm knot minimum and only approximately 0.79 mm swept clearance.

The oracle's passages() always partitions the exclusions into two groups at the largest projected gap and estimates two passage centers by circle fitting. The public contract allows exclusions spread over multiple disks. This initialization is a plausible failure mechanism. Compare a pose-first ramp start with a guided start and retain the better independently replayed trajectory. If two moving passage bands are essential to the intended problem, specify their geometric bounds publicly. Rework the competing constraints and test this strong solver again before release. Require at least two independent baseline failures and 15% oracle headroom on all continuous axes.

## Reproduction from repository root

Both the oracle and strong solver reproduced byte-identical results.json files in separate Docker replays. The witness script checks each generated command against the public geometry and cable APIs and the independent scorer. It is never staged in the candidate package. Native logs are under synth/b-verify-jobs in the task ID directories suffixed -oracle and -nop.

```bash
id=bme-140-iros-cr-solver-gpu-accelerated-kin
t=$PWD/tasks/$id
b=$PWD/authoring/$id/b-controls
img=bmebench-b-$id:verify
sha256sum -c "$b/frozen.sha256"
docker build -t "$img" "$t/environment"
bash "$b/run.sh" nop standalone-bypass static strong-competent-baseline
docker run --rm --network=none -v "$t/tests:/tests:ro" -v "$b/witness.py:/witness.py:ro" -e PYTHONPATH=/tests:/workspace "$img" python3 /witness.py
docker run --rm --network=none --memory=3g --cpus=2 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$b/oracle-replay:/logs/verifier" "$img" bash -c 'bash /solution/solve.sh && bash /tests/test.sh'
docker rmi -f "$img" || true
```

