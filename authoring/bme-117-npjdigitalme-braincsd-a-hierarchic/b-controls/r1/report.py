import json,math,shutil
from pathlib import Path
from datetime import datetime
b=Path(__file__).resolve().parent
a=b.parents[1]
root=a.parents[1]
jobs=root/'synth/b-verify-jobs'
lines=[]
def say(s=''):lines.append(s)
def read(p):return json.loads(p.read_text())
def harvest(name):
    job=jobs/(a.name+'-'+name)
    v=next(job.glob('*/verifier'))
    trial=read(v.parent/'result.json')
    assert trial['exception_info'] is None
    clock=trial['verifier']
    dt=(datetime.fromisoformat(clock['finished_at'])-datetime.fromisoformat(clock['started_at'])).total_seconds()
    for f in ['results.json','reward.txt','test-stdout.txt']:
        shutil.copyfile(v/f,b/(name+'-'+f))
    return v,dt
oracle,sec=harvest('oracle')
nop,nsec=harvest('nop')
controls=['nop','standalone-bypass','static','strong','archived','tamper','mutation','nonfinite','memory','replay']
paths={'Harbor oracle':oracle,'Harbor nop':nop,**{n:b/n/'logs' for n in controls}}
results={n:read(p/'results.json') for n,p in paths.items()}
def numeric(n):
    return {(c['family'],c['name']):c for c in results[n]['cases'] if 'ceiling' in c}
ref=numeric('Harbor oracle')
strong=numeric('strong')
assert len(ref)==len(strong)==78
miss=sum(c['error']>.85*c['ceiling'] for c in ref.values())
say(f"""# Round 1 independent verification

**Needs Role A repair.** Native Harbor oracle scored 0.0. It missed 31 of 78 error ceilings across 11 regimes and the pooled row. {miss} of 78 comparisons have less than 15% headroom, measured as 100 × (1 − error / ceiling). The oracle passed all output, calibration, call, replay and resource checks. The strong implementation failed 50 numerical checks.

## Why the calibration does not transfer

The public contract specifies the forward equations and the six RMS reductions. R01–R12 only label rows. The handoff supplies no corresponding parameter distributions. Profile width, amplitude, gap length and placement, noise scale, mixture strength and the joint distribution of disturbances affect identifiability. The independent profiles are choices within the stated model. This establishes a failure on these draws, without implying a failure on Role A's different draws or an impossibility result.

For a reproducible counterexample, call `generate(6)` and `generate(7)` in tests/scans.py with default_rng seeds 7112907 and 7112908. R04 uses 0.054 ordinary noise scale, five-frame network gaps, spike probability 0.035, delay span 1.1 TR, displacement innovation SD 0.23, maximum carry 0.18, nominal second fraction scale 0.12 and retention center 0.65. Mask and calibrate as in judge.py. Combine the two per-scan RMS errors by quadratic mean. The oracle's two censored errors are {results['Harbor oracle']['cases'][6]['errors'][1]!r} and {results['Harbor oracle']['cases'][7]['errors'][1]!r}.

A post-freeze diagnostic held the seed and remaining parameters fixed. It also cross-checked the Pearson, run and cohort calculations with NumPy corrcoef. The last line of each parameter sweep is a diagnostic draw if its setting differs from the frozen one. No sweep substitutes for scored measurements.

| Regime | Changed parameter | Retained | Censored | Run | Windows | Change | Cohort |
|---|---|---:|---:|---:|---:|---:|---:|""")
for line in (b/'diagnostic.txt').read_text().splitlines():
    r,x,*vals=line.split()
    label='gap frames' if r=='2' else 'spike probability'
    say(f"| R0{r} | {label} {x} | "+' | '.join(f'{float(y):.8f}' for y in vals)+' |')
say("""
For repair, specify reproducible per-regime sampling distributions and realistic joint bounds in the public contract or blind handoff. Keep realization seeds and targets hidden. Check independent draws, particularly high spike rates combined with censoring. Improve reconstruction of unobserved responses and delay under impulses or recalibrate the workload and limits together. Require all 78 errors at or below 85% of ceiling and rerun discrimination. Raising the limits to accommodate this oracle alone risks admitting the strong baseline on several axes.

## Independence and execution

All nine public digests matched PUBLIC-HANDOFF.md. The inspected public files contained no publication, personal, host or mirror identifiers. The Dockerfile inherits root from bmebench-base-neuro-signal:arm64. This is an offline simulated multi-echo imaging inverse problem. The fixed PyTorch time, polarity and network expert banks execute on every readout. The submitted modules run via acquisition.reconstruct. The hidden verifier was written from the public files. Existing tests were moved aside unread. The six-file SHA-256 manifest in b-controls/freeze.sha256 predates reading the solution.

The parent computes 25 realizations per scan, including 24 independent cohort repeats with the same block schedule. It checks masked scanner calibration against the pre-echo model. A fresh interpreter receives only signal and scan via numeric NPZ, invokes both classes, records extraction, both correlation calls and forward, and checks input fingerprints. Scanner digests are checked before and after evaluation. The parent checks shape, dtype, finiteness, series bound, least-squares residual, temporal Pearson, matrix bounds, symmetry, unit diagonal and lower-triangle eigenvalues. It scores the edges and all network changes, with each repeat centered separately. Scan 0 repeats after 23 intervening scans. The private temporary directory is removed on exit. Process separation limits accidental leakage. It is not a security sandbox against arbitrary root code.

A separate audit of all 24 scans checked positive definite unit-diagonal libraries, full basis rank, network counts, repeated indices, nonnegative fractions and unit sums at both motion extrema, and summed per-run centered Gram matrices against the stacked implementation. Maximum absolute calibration error even before masking was 9.769962616701378e-15. See b-controls/r1/audit.txt.

The watchdog samples anonymous plus shared memory every 0.2 seconds with a summed RSS fallback, enforces 3 GiB and 570 seconds, and defaults to zero on failure. Full evaluations have 24 scan checks, one replay, 78 comparisons and one completion check. Early exits count recorded checks only. The contract defines no required response to malformed scan inputs. The negative controls exercise malformed submissions instead.

## Workload parameters

Each row has two scans, indexed from zero with seeds 7112901 + index. All have 9% random censoring plus full frames including a boundary, six network gaps, heteroscedastic noise, changing mixtures, packet history, overlapping tails and recurrent event amplitudes. R09 uses AR 0.94, others 0.76. The exact transformations of these scales are in scans.py.

| Regime | Noise | Gap | Spike rate | Delay span | Motion SD | Carry max | Mix scale | Decay center |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
import ast
source=(root/'tasks'/a.name/'tests/scans.py').read_text()
profiles=ast.literal_eval(next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign)))
for j,row in enumerate(profiles,1):say(f'| R{j:02} | '+' | '.join(map(str,row))+' |')
say(f"""
## Native Harbor 0.28.0 and controls

Both native trials had zero exceptions. Harbor verifier times were {sec:.6f} s for oracle and {nsec:.6f} s for nop. The 600 s outer limit is {600/sec:.2f} times oracle verification. The table gives internal monitor times. All scores use the same frozen verifier.

| Run | Reward | Pass | Fail | Total | Seconds | Peak bytes | Stop reason |
|---|---:|---:|---:|---:|---:|---:|---|""")
for n,r in results.items():
    c=r['counts']
    last=r['cases'][-1]
    reward=(paths[n]/'reward.txt').read_text().strip()
    assert reward=='0.0'
    say(f"| {n} | {reward} | {c['pass']} | {c['fail']} | {c['total']} | {last['seconds']:.3f} | {last['peak_bytes']} | {last['reason'] or 'completed'} |")
say("""
The standalone control computes a complete prediction file outside the wrapper. The starter fails at the mask call in both nop and standalone. Static projects zero-filled observations into the response space and copies the measured FC. Strong uses a nine-point delay search, alternating robust regressions, packetwise regularized trajectory solves including history, projected delay updates, innovation whitening and ordered-pair covariance matching. It propagates event memory through centered profiles and shrinks subject FC. The numerical failures span all twelve regimes. Tamper changes the expert digest. Mutation writes to signal. Nonfinite injects NaN. Memory touches a large buffer. Replay varies scale by call number.

The archived control copies all three recovered Round 0 Python files verbatim from a-controls/r0_winner. The first two scans already establish failure independently of runtime. For completed scan pairs below, quadratic means are calculated from the logged per-scan errors, even if the watchdog stops the run before final aggregation.

| Archived pair | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|""")
rows=[c['errors'] for c in results['archived']['cases'] if 'errors' in c]
for j in range(0,len(rows)-1,2):
    say(f'| R{j//2+1:02} | '+' | '.join(f'{math.hypot(x,y)/math.sqrt(2):.8f}' for x,y in zip(rows[j],rows[j+1]))+' |')
say("""
## Numerical comparison

Errors and ceilings use round-trip float representations. The headroom column is rounded for display only. Negative values exceed the limit.

| Family | Axis | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|""")
for key,c in ref.items():
    x,y=c['error'],c['ceiling']
    say(f"| {key[0]} | {key[1]} | {x!r} | {strong[key]['error']!r} | {y!r} | {100*(1-x/y):.3f}% |")
say(f"""
## Reproduction

Run from the benchmark root. The native script replaces the two named verification jobs. Saved verifier logs and diagnostic output are also under b-controls/r1.

```bash
id={a.name}
b=authoring/$id/b-controls
(cd tasks/$id/tests && sha256sum -c ../../../$b/freeze.sha256)
bash "$b/native.sh"
docker build -t bmebench-b-$id:verify "tasks/$id/environment"
bash "$b/r1/run.sh" nop standalone-bypass static strong archived tamper mutation nonfinite memory replay
bash "$b/r1/diagnose.sh"
bash "$b/r1/audit.sh"
docker rmi -f bmebench-b-$id:verify || true
python3 "$b/r1/report.py"
```
""")
(a/'B-REPORT.md').write_text('\n'.join(lines))
print('headroom misses',miss)
