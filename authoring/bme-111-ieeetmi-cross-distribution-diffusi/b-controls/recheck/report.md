# Independent paired CT verification

**Return to Role A.** Harbor accepted both trials, with zero exceptions. The oracle earned zero. A second fresh Docker run reproduced all 17 non-resource records exactly. The frozen thresholds and scans have not been adjusted to the outcome.

## Scope and execution

I read the public handoff and environment, saved the pre-existing tests unopened, and wrote the workload, interpreter protocol, scoring and monitor before opening the solution. The original hashes are in b-controls/frozen.sha256. The final b-controls/recheck/frozen.sha256 records a bookkeeping change that places progress in a new temporary directory and sets log permissions. All reported runs use this final version.

All 13 public hashes matched. No identifying paper, host, local path, account or mirror strings were found. The ARM64 imaging base defaults to root. The public contract and TOML specify CPU execution with two cores and zero GPUs. The local upstream checkout resolves to fdb1e51f4750281112ca4e833fde4c2a5f1c122b. The adapted transformer and ICPlan perform conditional and null velocity inference and score conversion in the protected sampler after all 96 updates. The worker cannot replace the scored prior with an identity map. I found no scoring ambiguity.

The root controller checks six fixed digests, copies only the two editable files and fixed dependencies, and runs the adapter as UID 65534. The controller supplies the next epoch only after all four updates and eight probes, then carries the committed reference, offsets and replayed panel state forward. Both histories include locked pulses. Full rectangular normal probes exercise the linear map and its transpose, including unsupported pixels and invalid bins. Finite output, shape, range, mask, lock and probe checks apply each stage. The oracle's largest probe error was 0 against 1e-7. A separate process samples container RSS at 100 ms and enforces 3 GiB and 585 seconds. Shorter peaks can escape sampling. No network is needed.

Each complete run has 12 examination records, five pooled checks and one execution record. An examination combines stage checks with all five maximum ceilings. These impose the same maximum in each regime. Malformed worker responses stop early. The input domain does not require handling malformed scans.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verifier seconds | Peak RSS bytes |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 15 | 3 | 0 | 47.964391 | 1710198784 |
| nop | 0.0 | 1 | 17 | 0 | 15.558071 | 968732672 |

The 600 s timeout allows 12.51 times the oracle verification duration. The 4× timing requirement passes.

## Offline Docker controls

| Control | Pass | Fail | Failed examinations | Failed pooled axes | Reward |
|---|---:|---:|---:|---:|---:|
| nop | 1 | 17 | 12 | 5 | 0.0 |
| standalone-bypass | 1 | 17 | 12 | 5 | 0.0 |
| static | 1 | 17 | 12 | 5 | 0.0 |
| strong | 2 | 16 | 12 | 4 | 0.0 |
| r0_winner | 1 | 17 | 12 | 5 | 0.0 |
| prior_winner | 1 | 17 | 12 | 5 | 0.0 |
| previous_oracle | 3 | 15 | 12 | 3 | 0.0 |
| malformed | 0 | 2 | aborted | aborted | 0.0 |
| repeat | 15 | 3 | 1 | 2 | 0.0 |

The existing private B controls were copied into b-controls/recheck and rerun. Nop leaves the starter untouched. Standalone returns a constant mask and zero operators. Static uses normalized iterative backprojection with fixed encoder drift. Strong fits latent tissue, drift and offsets jointly with bounded L-BFGS-B, spectral response, causal filtering and its transpose, robust residuals, spatial and section TV, previous epoch regularization and prior feedback. It completed every stage and passed pooled projection while failing the other four pooled axes. Malformed emits NaN guidance. Repeat is the current oracle.

The identifiable archived competition winner is Round 0. I also replayed the earlier private blind directory's winner.py and the previous oracle from r2/original. No separate Round 1 competition winner was labeled in the task archive or easy-pool, so a Round 1 identity remains unverified.

## Error comparison

Headroom is 100 × (1 − error / ceiling). The maximum row takes the largest value across the four regime maxima. The following table uses full precision measurements for decisions.

| Axis | Scope | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| attenuation | mean | 0.0008674942603950181 | 0.0024995340439731236 | 0.001 | 13.251% |
| attenuation | maximum | 0.002046297140774173 | 0.0031279931898917754 | 0.00109 | -87.734% |
| attenuation | pulse alternation | 0.002046297140774173 | 0.002854024651876795 | 0.00109 | -87.734% |
| temporal | mean | 0.0003135569982472106 | 0.0007287343185919432 | 0.00031 | -1.147% |
| temporal | maximum | 0.0013980217879780766 | 0.0010347415780441191 | 0.000347 | -302.888% |
| temporal | pulse alternation | 0.0013980217879780766 | 0.0006562075283975581 | 0.000347 | -302.888% |
| section | mean | 0.000716728341315733 | 0.002066571737985881 | 0.000729 | 1.683% |
| section | maximum | 0.0028022959056930334 | 0.0027588576239356544 | 0.0008 | -250.287% |
| section | pulse alternation | 0.0028022959056930334 | 0.0027588576239356544 | 0.0008 | -250.287% |
| calibration | mean | 0.0018959493116303796 | 0.007841361747201342 | 0.00141 | -34.464% |
| calibration | maximum | 0.010481576424214484 | 0.01013262062573899 | 0.001795 | -483.932% |
| calibration | pulse alternation | 0.010481576424214484 | 0.01013262062573899 | 0.001795 | -483.932% |
| projection | mean | 0.005736514108165248 | 0.006890347907623839 | 0.00814 | 29.527% |
| projection | maximum | 0.006802527060030339 | 0.008327050867529742 | 0.0088 | 22.699% |
| projection | pulse alternation | 0.005695959925602395 | 0.00625784421996264 | 0.0088 | 35.273% |

## Independent conditions and oracle errors

| Seed | Regime | Examination | Attenuation | Temporal | Section | Calibration | Projection |
|---:|---|---|---:|---:|---:|---:|---:|
| 811732 | spectral | focal uptake | 0.0007525335474 | 0.0002079574334 | 0.0004748754315 | 0.0009243247561 | 0.005716536229 |
| 811733 | spectral | paired washout | 0.0007361162652 | 0.0002114097868 | 0.0005075967469 | 0.001049279156 | 0.005431335652 |
| 811734 | spectral | thin rim | 0.0008114968298 | 0.0002299246775 | 0.0005729293146 | 0.001143189339 | 0.005844354187 |
| 811735 | persistence | slow tail | 0.0007845989576 | 0.0001946386806 | 0.0005753664968 | 0.001231440602 | 0.00680252706 |
| 811736 | persistence | pulse alternation | 0.002046297141 | 0.001398021788 | 0.002802295906 | 0.01048157642 | 0.005695959926 |
| 811737 | persistence | locked transition | 0.00073918513 | 0.0002212381321 | 0.0005736272373 | 0.001335071135 | 0.004813656996 |
| 811738 | sparse | angular jitter | 0.0007845211941 | 0.0002045859765 | 0.0004894679881 | 0.0009491288575 | 0.006357837086 |
| 811739 | sparse | section dropout | 0.000779703867 | 0.0002050357946 | 0.0004610107078 | 0.001109038977 | 0.005734798306 |
| 811740 | sparse | clustered defects | 0.0007328503881 | 0.0002207782501 | 0.0005786011514 | 0.001140524799 | 0.005047438226 |
| 811741 | drift | clipping | 0.0007355046078 | 0.0002099329737 | 0.0004856516865 | 0.001144827872 | 0.005640289869 |
| 811742 | drift | reversals | 0.0007558906596 | 0.0002282956431 | 0.0005253186929 | 0.001184781256 | 0.006640838787 |
| 811743 | drift | mixed response | 0.0007512325375 | 0.0002308648425 | 0.0005539987364 | 0.001058208564 | 0.005112596973 |

## Reproduction and repair

Use scans.exam(4), seed 811736. Both epochs have 48×48 sections, 101 channels, spread 0.19 and alternating section fluence 0.65 and 1.35. The baseline has 40 views and follow-up has 35. Reservoir weights are 0.11 and 0.14 with retention 0 and 0.84. The final baseline pulse pair contains a locked section 0 exposure. The first follow-up pair also locks section 0. Every generated scan passed ordinary coverage and sensitivity assertions. The independent scalar-order replay and the solution matrix detector at truth agree to within 5e-14 over all 24 rotations. The separate adjoint dot tests passed at 1e-9 absolute tolerance.

Stage diagnostics for this examination follow. Columns give epoch, stage, masked image RMSE, drift RMSE, offset RMSE, largest absolute drift error location, estimated drift and true drift.

```text
0 0 0.11464860650254956 0.059095060558935035 0.6404323103603771 (0, 0) 0.006156952899223016 0.1755858698731228
0 1 0.06750565184192689 0.032869615558953125 0.4348087960074603 (0, 9) -0.2932804420654687 -0.2012677834097819
0 2 0.02225882963677754 0.02441325460780892 0.0924020472787674 (0, 10) -0.16303855127737346 -0.10166035749185648
0 3 0.002276377223137584 0.005554580143299298 0.002514248198402476 (0, 9) -0.21417861067017982 -0.2012677834097819
1 0 0.026904211879784968 0.0054445255176277 0.0025792450390940357 (1, 15) 0.010126942510117374 0.02013009175316638
1 1 0.014471377831508245 0.004117037409490373 0.002409511094195175 (0, 19) -0.06788380376755182 -0.0769272567999448
1 2 0.006988675078571438 0.0045587968352461756 0.002364007576857271 (0, 21) -0.0379204505188151 -0.04791408217524365
1 3 0.001786832592791371 0.004507146741506875 0.002404554906684283 (0, 21) -0.037918183969509515 -0.04791408217524365
```

Investigate convergence before stage 2 freezes tissue support and narrows the robust loss. Baseline calibration is already inaccurate before the second scan. Test initialization that accounts for alternating dose and panel memory, and check drift and offset convergence before committing. Projection alone passes despite the four large errors. Retain the original ceilings and verify all pooled and worst-case margins after repair.

From the benchmark root, the following commands replay the archived measurements. The native script replaces the two designated jobs. The diagnostic uses the saved oracle snapshot. Native Harbor picks up the current task solution.

```bash
id=bme-111-ieeetmi-cross-distribution-diffusi
b=authoring/$id/b-controls/recheck
(cd tasks/$id/tests && sha256sum -c ../../../$b/frozen.sha256)
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/diagnose.sh"
for c in nop standalone-bypass static strong r0_winner prior_winner previous_oracle malformed repeat; do
  bash "$b/run.sh" "$c"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
```

