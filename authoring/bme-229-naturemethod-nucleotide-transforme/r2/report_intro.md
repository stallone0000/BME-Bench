# Role A verification, Round 2

This is one offline numerical systems task on the ARM64 compbio-gpu base image. The operator, tokenizer and masked vocabulary head remain the source adaptations documented in PROVENANCE.md. Only the History data class changed in the three modules. All sequences, model parameters, annotations and hardware policies are synthetic. The test measures encoder fidelity and makes no biological performance claim.

## What changed

A previous plan could reprogram every log coefficient. A post-fill admission now consumes the bank's single address write port, stalls updates to all its retained coefficients on the next call and permanently pins the new position's six coefficients while it remains resident. Eviction is irreversible. An admission can affect both later transitions, including a remasked position whose KV row has just refreshed. Early spending leaves substantially fewer free variables to match later moments. The hardware state is derived by the verifier and sent back with the current request only.

First-block attention to each interval is now itself a committed per-view measurement. When a second-block key reuses an embedding, it reuses that embedding's original interval trace through eviction of other keys, address shifts and mask changes elsewhere. Rollout composes that trace and original coordinate membership with current second-block probabilities. The first direct and final rollout masses enter the 60 hard moment equations along with intact and masked embedding means. Both direct maps and rollout enter Occupancy. Together with State, Response, Readout, Cache and Drift this gives six fidelity axes. Each has a pooled limit and a limit on every regime mean.

The oracle ranks constrained exchanges from a stale-aware quadratic approximation. It usually makes one early exchange per transition, can spend more to restore mask coverage, and uses the remaining write capacity at close. It differentiates the two-block replay including fresh traces and retained rows, removes frozen directions from optimization and projects the moment residual on the available degrees of freedom. Failed supports can trigger deterministic retries. The numerical fit uses all vocabulary columns via their Gram matrix. It has no access to workload generation, future requests or hidden scores.

## Verification design

I read the previous B report before editing. Its independent verifier was the starting point. The worker now owns the new flags, trace and coefficient tables, checks exact equality by position, and recomputes the rollout and all errors. The child copies and checks the additional state. The three interleaved probes cover initial, intermediate and terminal calls. The private probe script compares the worker against an independently expanded rollout, including the dense attention product, across both seed suites. Source and workspace checks and process separation complement the contract's restrictions on file access and evaluator inspection. They are not a general sandbox.

The reconstructed winner in ../a-controls/r1_winner (relative to r2/) replays trajectory steps 10, 20, 32, 39, 43 and 48. Its entire file is installed unmodified in both containers. The archived verifier awarded 1.0 and compare.py reproduced every pooled, worst, per-regime and maximum moment value in the original trial exactly. See old/ and comparison.log.
