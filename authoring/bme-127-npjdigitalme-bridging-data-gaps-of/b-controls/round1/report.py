import json
from pathlib import Path
from datetime import datetime
p=Path(__file__).resolve().parent
names=['oracle','nop','bypass','static','strong','winner']
runs={c:json.loads((p/'logs'/c/'results.json').read_text()) for c in names}
assert all(runs[c].get('rms') for c in ['oracle','static','strong','winner'])
def fmt(v):return ' | '.join(f'{x:.10f}' for x in v)
print("""# Round 1 independent verification

**Needs Role A repair.** Native Harbor scored both the supplied oracle and the untouched starter 0.0. The oracle met the exact interface, checkpoint, response and distribution checks in 12/12 cases. It missed all four pooled limits and all four individual limits on the second hypoxemia cohort. The other 11 cohorts individually passed. These results concern the supplied search on this frozen draw. They do not establish infeasibility.

## Blind design and audit

I verified all public handoff hashes before writing the suite. No identifying publication, machine, account, mirror or private path appeared in the public task files. The authorized neuro-signal ARM64 image inherits root. The contract specifies the source tie break, update ordering, optimizer carryover, fractions, bounds and inclusive scoring. The supplied LSTM, forecast decoder, conditional discriminator and sampler are part of the tested system. This CPU exercise evaluates training updates on synthetic admissions.

The prior tests were moved aside unread. The five new test files were hashed in b-controls/round1/freeze.sha256 before inspecting the submitted solution. The hidden suite uses two cohorts per family and equal case weights. The six families cover transient perfusion loss, desaturation with faster breathing, rising creatinine, fever with tachycardia, monitor drift with spikes and held or center-filled measurements. Each cohort shuffles admissions across 15 or 16 sources. Checks include a 15% mortality stratum, 48-stay sources, tied vectors, negative similarity, widths 2 and 32 and a small-scale embedding. The interface has no specified behavior for malformed patient inputs. Malformed responses and plans fail closed.

The worker verifies locked file hashes via its supervisor, direct inheritance and signatures, ranking, all four response matrices, module state and inputs, identical support, positive bounds and source-outcome masses. It runs the supplied recurrent embedding separately at each prefix, differentiates raw critic loss through both paths and computes the full-bank Adam trajectory on separate networks. Every case carries momentum and accumulated error across four epochs. A failed pooled gate invalidates the suite, so the JSON counts include that global failure. Per-case individual flags preserve local outcomes. CPU process-group RSS is sampled at 100 ms under a 3 GiB limit. Short peaks may escape sampling. The shared worker is not an adversarial security sandbox.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Harbor verifier seconds | Worker supervisor seconds | Peak MiB | 600 s / verifier |
|---|---:|---:|---:|---:|---:|---:|""")
for c in names[:2]:
    r=runs[c]
    tr=json.loads((p/'logs'/c/'trial.json').read_text())
    assert tr['exception_info'] is None
    v=tr['verifier']
    seconds=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    print(f"| {c} | {tr['verifier_result']['rewards']['reward']} | 0 | {seconds:.6f} | {r['seconds']:.4f} | {r['peak_group_bytes']/2**20:.2f} | {600/seconds:.2f}× |")
print("""
## Discrimination

| Run | Passed | Failed | Individually passing | Failed families incl. pooled gate | Reward |
|---|---:|---:|---:|---:|---:|""")
for c,r in runs.items():
    n=sum(all(x.get('individual',[False])) for x in r['cases'])
    print(f"| {c} | {r['counts']['pass']} | {r['counts']['fail']} | {n} | {sum(f['fail']>0 for f in r['families'].values())} | {(p/'logs'/c/'reward.txt').read_text().strip()} |")
print("""
The starter raises at source selection. The standalone NumPy sampler passes its own smoke and fails the direct base check. Static uses genuine response gradients and retains the closest stays to stratum means with equal within-outcome weights. Strong simulates the full teacher and minimizes a ceiling-scaled sum of four squared history errors. It runs eight seeded starts with 14 exchange sweeps each, exact fixed-weight replacement costs and box-constrained pairwise weight minimization across epochs. The last sweep includes 35 weight passes. Winner uses the archived Round 0 source files, both verified against their SHA-256 manifest. Static, strong and winner all produced valid plans.

## Continuous limits

Headroom equals 100 × (1 − oracle / ceiling). The last column gives the largest score meeting 15% headroom at the current ceiling.

| Measure | Oracle | Strong | Ceiling | Headroom | 85% target |
|---|---:|---:|---:|---:|---:|""")
blocks=['Forecast','Mortality','Calibration','Domain']
for key,limits in [('rms',[.0807,.141,.0792,.1093]),('maximum',[.1055,.189,.1055,.1458])]:
    for j,limit in enumerate(limits):
        o=runs['oracle'][key][j]
        s=runs['strong'][key][j]
        print(f'| {blocks[j]} {key} | {o:.10f} | {s:.10f} | {limit} | {100*(1-o/limit):.3f}% | {limit*.85:.8f} |')
print("""
## Reproducible counterexample

Zero-based case 7 uses admissions seed 982458632 and checkpoint seed 27904. It has 15 sources. Its errors are shown in block order.

| Strategy | Forecast | Mortality | Calibration | Domain |
|---|---:|---:|---:|---:|""")
for c in ['oracle','strong','static','winner']:
    print('|',c,'|',fmt(runs[c]['cases'][7]['E']),'|')
print('| Individual ceiling | 0.1055 | 0.189 | 0.1055 | 0.1458 |')
print("""
The 635-stay counterexample reproduced using the oracle's own optimized trajectory and a separate scorer with stratum centering and explicit triangular momentum and accumulation matrices. Across 48 comparisons the maximum absolute discrepancy was 1.33e-11. See b-controls/round1/cross.log.

From the repository root, reproduce the native runs and private controls with the following commands. The Harbor script clears only the two named job directories before rerunning. The cross-check compares against the saved original native results.

```bash
id=bme-127-npjdigitalme-bridging-data-gaps-of
b=authoring/$id/b-controls/round1
(cd tasks/$id/tests && sha256sum -c ../../../$b/freeze.sha256)
bash "$b/harbor.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" nop bypass static strong winner
bash "$b/check.sh"
docker rmi -f bmebench-b-$id:verify
```

Raw trial records and per-case results are in b-controls/round1/logs. Native jobs are under synth/b-verify-jobs with the task ID and agent suffix. For repair, increase search effort for difficult shared supports and validate all eight targets on independent draws including uneven 15-source mixes. The measured time leaves room for additional search. If revising the ceilings, recalibrate against the wrong controls and fresh cases. Keep this failed suite as regression evidence.
""")
