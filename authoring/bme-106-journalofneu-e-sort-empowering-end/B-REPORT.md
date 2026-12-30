# Role B verification after repair

**Ready for C.** Native Harbor 0.28.0 ran both trials in Docker on arm64 using the shared main container. The submitted oracle passed all 12 sessions and the pooled case. No prior winning round was present. The archived earlier oracle was a failed repair attempt.

## B1 receipt repair

The prior nop raised an exception on its first calibration call. Its failure rows contained no measurements. I replaced only the two editable exception stubs with float32 zero templates and constant −30 logits. The untouched starter passes the offline smoke test. All ten public hashes were checked after updating the two module entries. The original five verifier hashes still match. No scoring thresholds, protected prefixes, fixtures or failure handling changed.

I archived the previous named jobs under `b-controls/pre-B1.*` and ran both native jobs from fresh directories. Oracle trial `ypWfwAH` and nop trial `ZTU7uri` each produced 12 measured sessions and one pooled row. Both runs covered 4,440 true events and 1,211 overlap members. Nop produced zero detections, matches and timing distance. Its pooled squared error and reference energy both equal 8,221,724.402396564. Every session and the pool failed all six gates with waveform, miss, false discovery, overlap miss, timing and event-set errors of 1, 1, 1, 1, 7 and 1. Nop peak was 1,484,538 KiB.

Run `python3 b-controls/check_receipts.py` from this report's directory to check the native receipts. It requires populated measurements, checks count sums exactly and allows relative rounding of 1e-15 when independently adding floating-point energies. It also recomputes all errors, checks oracle margins and compares every native nop row with the separate Docker control. All checks passed. The four controls and both failure probes were rerun. Only the failure probes use execution-failure rows.

## Public review and independence

The ten public files matched the supplied manifest at intake. Review found no source-paper, repository or machine identifiers and no unresolved scoring or tie ambiguity. The GPL text retains its standard license links. The approved neuro-signal image defaults to root. The supplied configuration omitted network policy. I added `allow_internet = false` and refreshed the public hash. Harbor resolves it to no-network. A host-side price lookup used a local fallback, with no effect on verification.

I reviewed the previous Role B tests and repair status before freezing this revision. I retained the previous synthetic voltage generator, process harness and controls for regression continuity, added independent seeded unit and support permutations, and rewrote scoring using sorted interval searches. I froze the five files in `b-controls/freeze.sha256` before oracle execution or solution inspection. The prior suite is in `b-controls/prior`. The earlier job directories were moved into private storage so the named runs started fresh.

## Workloads and enforcement

Each family contributes 360 and 380 true events across two sessions. Pooled rates weight actual denominators, with all individual and pooled gates mandatory. The 112000 and 128000 sample traces use correlated noise, sub-sample delays, amplitude variation and contaminated reference sets. Generator seeds are 927541 + 179i for traces and 892365 + i for order. Boundary probes include the acquisition chunk transition, exact 32-sample spacing, simultaneous firing and 12-sample overlaps.

| Family | Stress | Strong passes |
|---|---|---|
| Sparse reference | 5 or 6 clips per neuron | 1/2 |
| Common motion | 14 or 16 µm coherent displacement | 0/2 |
| Differential motion | 11 or 13 µm with unit-specific direction and frequency | 1/2 |
| Collisions | 72 or 80 forced pairs | 2/2 |
| Transients | 170 or 190 pulses of either polarity, localized or shared | 2/2 |
| Noise shift | Noise multiplier ramps from 0.78 to 1.32 | 2/2 |

The protected model retains the upstream temporal filters, spatial layer and classifier. The scorer checks hashes, loads the fixed source weights and runs acquisition over every trace. It checks centers and voltage slices, then runs the upstream triangular peak decoder on the submitted logits with maximum fusion and inclusive ties. Feature use by the readout is optional under the contract. The only submitted code loaded comes from the two checked modules in separate persistent unprivileged workers. Inputs are read-only, outputs must have exact shapes and float32 dtype, and the parent rejects nonfinite values. Fresh instances receive each session. Workspace event files are ignored.

The scorer checks spacing before matching within ±6 samples by unit. It counts distinct participants in overlaps and pools raw counts and float64 energies. Internal checks cover 31 versus 32 samples, ±6 versus 7, 12 versus 13, triple overlaps and empty predictions. A timeout or worker failure leaves a zero reward and structured results. The 3 GiB guard samples process memory every 150 ms using PSS with RSS fallback, so it can miss shorter spikes. GPU access is disabled.

## Discrimination

| Control | Pass | Fail | Reward |
|---|---|---|---|
| Untouched starter | 0 | 13 | 0.0 |
| Standalone event file and dummy outputs | 0 | 13 | 0.0 |
| Static median and single-unit correlation | 0 | 13 | 0.0 |
| Strong classical sorter | 8 | 5 | 0.0 |

The strong sorter uses residual-weighted calibration, temporal smoothing, covariance whitening, five spatial shifts, iterative subtraction and global refractory suppression. It failed sessions 1, 2, 3 and 5 on overlap misses, session 1 also on waveform error, and pooling on misses, overlap misses and event set error. Separate malformed-output and NaN probes each failed 13/13. Scripts, logs and raw measurements are under `b-controls/`.

## Native results

| Agent | Reward | Passed | Exceptions | Verifier seconds |
|---|---|---|---|---|
| Oracle | 1.0 | 13/13 | 0 | 7.556787 |
| Nop | 0.0 | 0/13 | 0 | 6.808514 |

The 600 s outer limit is 79.40 times oracle verification time. The inner limit is 550 s. Oracle sampled peak was 1651405 KiB. It matched 4421 of 4440 spikes and 1196 of 1211 overlap members, with 4470 detections. Native evidence is in `synth/b-verify-jobs/bme-106-journalofneu-e-sort-empowering-end-{oracle,nop}`.

Headroom is the unused fraction of each upper limit. Comparisons use unrounded values. The tightest case was false discovery in session 8.

| Error | Strong pooled | Oracle pooled | Limit | Margin | Oracle worst session | Limit | Margin |
|---|---|---|---|---|---|---|---|
| waveform | 0.12575301 | 0.05295650 | 0.13 | 59.26% | 0.07344869 | 0.17 | 56.79% |
| miss | 0.06576577 | 0.00427928 | 0.0595 | 92.81% | 0.00833333 | 0.124 | 93.28% |
| false_discovery | 0.01073217 | 0.01096197 | 0.0165 | 33.56% | 0.03243243 | 0.04 | 18.92% |
| overlap_miss | 0.15194055 | 0.01238646 | 0.093 | 86.68% | 0.02469136 | 0.188 | 86.87% |
| time | 0.15670203 | 0.12983488 | 0.54 | 75.96% | 0.17877095 | 0.65 | 72.50% |
| event_set | 0.07513935 | 0.01514814 | 0.0745 | 79.67% | 0.03763441 | 0.133 | 71.70% |
