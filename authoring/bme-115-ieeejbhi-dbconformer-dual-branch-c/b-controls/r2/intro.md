# Round 2 blind verification

**Needs Role A repair.** The oracle exceeds 5 of 52 fidelity limits. Another 6 pass with less than 15% headroom. All 48 confident classifications preserve sign. The weighted baseline fails 39 limits across all 12 sessions, and the archived Round 1 winner fails 48. The controls discriminate successfully.

The most direct counterexample is session index 4, seed 815731. Three 90-sample losses each affect eight contacts. The oracle gives 0.07907092237433352 erased error against 0.062 and 0.000023739687937044377 weight error against 0.0000198. Eye weight error, combined erased error and pooled weight error also exceed their limits. Additional headroom shortfalls affect bridges erased, banks field, dense erased, combined field and weights, and pooled erased.

Role A should test the bank losses with changing high-noise contacts and verify that the source prior generalizes to colored activity with narrow lateral rhythms. Check downstream weight fidelity during eye pickup even when field recovery passes. To retain the present limits, bank erased error must reach 0.0527 or below and pooled weight error must reach 0.00001445 or below for 15% headroom. If changing limits, validate against fresh subjects and both optimizers. The full table gives each required ceiling for the present oracle indirectly by dividing the oracle value by 0.85. No limit was changed in this review.

The public task omits an explicit network restriction. The observed native Docker network had Internal=false. The verifier needs no network, and the manual controls used Docker network none. For enforced isolation set the Harbor environment network policy to no network and refresh the public hash.

## Reproduction

Run from the benchmark root. The Harbor script moves prior job directories aside before launching the two trials. For a single generator counterexample use all six packets from `bench.session(4)` in order with a fresh stream. The full run is required for pooled values.

```bash
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=authoring/$id/b-controls/r2
docker build -t bmebench-b-$id:verify tasks/$id/environment
docker run --rm --network none -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b:/ctrl:ro" bmebench-b-$id:verify python3 /ctrl/audit.py
bash "$b/corrected/run.sh" standalone-bypass malformed static strong weighted
docker rmi -f bmebench-b-$id:verify || true
bash "$b/harbor.sh"
```

