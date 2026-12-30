import json,datetime,sys
from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
root=a.parents[1]
job=root/'synth/b-verify-jobs'
def read(path):
    return json.loads(path.read_text())
runs={}
runtime={}
for who in ('oracle','nop'):
    trial=next((job/(a.name+'-'+who)).glob('*/verifier')).parent
    info=read(trial/'result.json')
    assert info['exception_info'] is None
    timing=info['verifier']
    runtime[who]=(datetime.datetime.fromisoformat(timing['finished_at'])-datetime.datetime.fromisoformat(timing['started_at'])).total_seconds()
    runs['native '+who]=trial/'verifier'
for who in ['replay','nop','standalone','static','strong','round-1','round-0','nonfinite','tamper']:
    runs[who]=d/who
def results(key):
    return read(runs[key]/'results.json')
oracle=results('native oracle')
rows=[x for x in oracle['cases'] if 'limit' in x]
def m(x): return 100*(1-x['value']/x['limit'])
def key(x): return x['family'],x['name']
if 'preview' in sys.argv:
    print(runtime,len([x for x in rows if m(x)<15]))
    for x in rows:
        if m(x)<15:print(key(x),m(x))
    sys.exit()
assert results('replay')==oracle
lines=[]
add=lines.append
add(f'''# Independent fMRI archive verification

**Return to Role A.** The native oracle scored 0.0. It passed the physical and interface checks on all twelve records but exceeded four numerical limits. The high-gap run failed Short and Change. The slow run failed System, and pooled System also failed. Across the 78 comparisons, {sum(m(x)<15 for x in rows)} have less than 15% oracle headroom, including the four failures. The lowest margin is {min(map(m,rows)):.4f}%.

## Execution and controls

Harbor 0.28.0 ran one Docker trial per agent with zero exceptions. Oracle verification took {runtime['oracle']:.6f} s and nop took {runtime['nop']:.6f} s. The 600 s timeout covers {600/runtime['oracle']:.3f} times oracle verification. The separate 3 GiB offline oracle replay reproduced every result and score. The native jobs are in `synth/b-verify-jobs/{a.name}-{{oracle,nop}}`. Private evidence is in `{d.name}/`.

| Trial | Reward | Passed | Failed | Failed individual limits | Failed pooled limits | Peak bytes where recorded |
|---|---:|---:|---:|---:|---:|---:|''')
for k,v in runs.items():
    obj=results(k)
    counts=obj['counts']
    reward=(v/'reward.txt').read_text().strip()
    assert reward=='0.0'
    failed=[x for x in obj['cases'] if x.get('value') is not None and not x['ok']]
    measured=any(x.get('value') is not None for x in obj['cases'])
    n=sum(x['family']=='pooled' for x in failed)
    peak=(v/'peak').read_text().strip() if (v/'peak').exists() else '—'
    add(f"| {k} | {reward} | {counts['pass']} | {counts['fail']} | {len(failed)-n if measured else '—'} | {n if measured else '—'} | {peak} |")
def index(who):
    return {key(x):x['value'] for x in results(who)['cases'] if 'limit' in x}
strong=index('strong')
prior=index('round-1')
assert len(strong)==len(prior)==78 and all(v is not None for v in [*strong.values(),*prior.values()])
def failed_families(scores):
    return ', '.join(dict.fromkeys(x['family'] for x in rows if x['family']!='pooled' and scores[key(x)]>x['limit']))
add(f'''
Each full trial has one source check, twelve interface and physics checks, 72 individual limits and six pooled limits. Missing scores count as failed checks. A dash means no measurement. Source tampering stops evaluation at the first check.

* Standalone computes local sample correlations from neighboring means and returns constant motion. Static estimates packet directions from pilots with constant motion. Both ignore encoder measurements.
* Round-0 uses conditional Gaussian estimation and bounded optimization without polarity recovery. Round-1 reproduces the previous winning solver byte for byte, including its window function. Its sign search assumes half power before fitting the latent traces and motion. It fails on {failed_families(prior)}.
* Strong extends the previous fit with a dictionary of 128 orientations at six motion levels through both nonlinear stages. It estimates temporal interference, checks proposed changes against the full scan, performs two sweeps of pair flips, then fits normalized QR contrasts and bounded powers with two L-BFGS-B passes. It fails on {failed_families(strong)}.
* Nonfinite and tamper exercise malformed output and source authentication. The contract defines valid record inputs only.

## Construction and checks

All nine public digests matched. Inspection found no paper, account, host, private path or mirror disclosures. The authorized ARM64 neuro-signal image retains root. The hidden tests were written from public files and frozen in `{d.name}/frozen.sha256` before solution review. The previous tests are preserved separately. The vendored patch convolution, component partition, reverse, roll and rotary operations correspond to the local upstream checkout at f228c5b1ed92466d2a6ddc8c78f9a354dba9364c. The CPU scan is a frozen specialization. The verifier runs the authenticated instrument for both oriented acquisition and canonical scoring. The contract permits alternative inverse algorithms. It does not require a candidate-side forward call. Fork isolation and fixed-length numerical output protect the reference calculation from ordinary candidate bugs. Shared root execution still relies on the ban on inspecting grader files.

The generator in `tests/runs.py` uses NumPy seed 624179 + 101 times the zero-based regime index. It draws irregularly sampled Gaussian traces, mixes system and component sources, computes direct Pearson truth, adds calibrated leakage and motion, and applies pair signs before chronological encoding. Runs in order cover an early burst, late burst, fast oscillation, frequent gaps, high leakage, changing coupling, sparse retention, a broad strong burst, maximum activation noise, weak loading, slow coherent activity and a rapid coupling reversal. Row erasure and two-window retention dips are explicit in the table of parameters in the generator.

Each record uses a fresh process and encoder. Checks cover input preservation, CPU float64, shape, finite values, power, PSD, diagonal, symmetry, range, rank and centered scatter pooling at both widths. A 570 s guard and 50 ms cgroup memory sampling enforce resource bounds. Sampling can miss brief peaks. A separate cross-check (`crosscheck.py` and log) reconstructed all truths from normalized sample vectors and evaluated the ten system means by direct double-sided summation. Maximum error on perfect outputs was below 4e-16. The six error measures use equal regime weights and inclusive limits.

## Reproduction and repair

From the benchmark root run `bash authoring/{a.name}/{d.name}/native.sh` to replace the two native jobs. For offline replay build the environment with tag `bmebench-b-{a.name}:verify`, run `{d.name}/replay.sh` via bash from the root using its authoring path, then run `bash authoring/{a.name}/b-controls/run.sh strong round-1`. Remove the manual image afterward. The shortest counterexamples are indices 3 and 10, seeds 624482 and 625189. For index 3, L=6 and W=5 give F=1. For index 10, L=W=6 and System is unscaled.

Recheck the oracle's within-packet estimates on long packets with censoring and strong shared activity. Retest the full suite after changes. The table gives the smallest ceiling consistent with 15% headroom for the measured oracle on each row, using error divided by 0.85. For shared Short and Change coefficients divide those local values by F before taking the maximum. These are diagnostic values. Preserve discrimination against both strong and archived strategies when recalibrating.

## Diagnostic calibration

For each shared coefficient the calculated floor below is the maximum oracle error divided by 0.85 and by the applicable scale. Each diagnostic ceiling is the larger of this floor and the current coefficient. Counts show how many comparisons would still reject the strong control at those ceilings. On this draw the strong solver would still fail late Short and Archive, slow System and pooled Short, Change and System. Re-evaluate on fresh seeds before adopting any changes.

| Axis | Current local coefficient | Local floor | Current pooled | Pooled floor | Strong local misses | Strong pooled miss |
|---|---:|---:|---:|---:|---:|---:|''')
import ast
table=ast.literal_eval(next(n.value for n in ast.parse((root/'tasks'/a.name/'tests/runs.py').read_text()).body if isinstance(n,ast.Assign)))
factor={r[0]:6*r[3]/(5*r[2]) for r in table}
for y in rows:
    if y['family']!='pooled':continue
    name=y['name']
    group=[x for x in rows if x['name']==name and x['family']!='pooled']
    def scale(x):
        return factor[x['family']] if name in ('Short','Change') else 1
    base=group[0]['limit']/scale(group[0])
    floor=max(x['value']/scale(x) for x in group)/.85
    misses=sum(strong[key(x)]>max(floor,base)*scale(x) for x in group)
    pooled_floor=y['value']/.85
    add(f"| {name} | {base:.8g} | {floor:.10g} | {y['limit']} | {pooled_floor:.10g} | {misses} | {int(strong[key(y)]>max(pooled_floor,y['limit']))} |")
add('''
## All numerical comparisons

Margin equals 100 times (1 − oracle error / ceiling). Values use round-trip float precision. A negative margin fails the contract.

| Run | Metric | Oracle | Strong | Round-1 | Ceiling | Margin % | Ceiling for 15% |
|---|---|---:|---:|---:|---:|---:|---:|''')
for x in sorted(rows,key=lambda x:(x['family']!='pooled',)):
    f,n=key(x)
    add(f"| {f} | {n} | {x['value']} | {strong[f,n]} | {prior[f,n]} | {x['limit']} | {m(x):.4f} | {x['value']/.85} |")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
