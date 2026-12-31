"""Regenerate the Role A report from container evidence for this repair."""
from pathlib import Path
import json,re,hashlib

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
base=a/'logs/repair/release'
seed=json.loads((a/'seed_spec.json').read_text())
oracle=['dev1','dev2','hold1','hold2','extra1','extra2','previous1']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def evidence(name):
    return base/'serial' if name in oracle else base
runs={name:json.loads((evidence(name)/(name+'.json')).read_text()) for name in oracle+controls}
def peak(name):
    return int(re.search(r'^bytes=(\d+)',(evidence(name)/(name+'.log')).read_text(),re.M)[1])/2**20
def cases(data,group):
    return [c for c in data['cases'] if c['family'].startswith('group_%02d_'%group)]
def misses(data,g):
    return sum(not c['pass'] for c in cases(data,g))
def groups(data):
    if not data['pooled_summary']: return '—'
    return sum(misses(data,g)>=2 for g in range(12))
def detail(data,name):
    return next(c['detail'] for c in data['cases'] if c['name']==name)
for name,data in runs.items():
    assert data['counts']['total']==81
    assert peak(name)<3072 and data['peak_rss_mib']<3072
    if name in oracle:
        assert data['reward']==1 and data['elapsed_sec']<=120
    else:
        assert data['reward']==0
for x,y in [('dev1','dev2'),('hold1','hold2'),('extra1','extra2')]:
    assert runs[x]['prediction_sha256']==runs[y]['prediction_sha256']
    assert runs[x]['pooled_summary']==runs[y]['pooled_summary']
dev,hold,extra,strong=(runs[n] for n in ('dev1','hold1','extra1',controls[-1]))
assert len({runs[n]['prediction_sha256'] for n in oracle})==4
assert all(hashlib.sha256((t/f).read_bytes()).hexdigest()==h for h,f in re.findall(r'^([a-f0-9]{64})  ((?:environment|solution|tests)/.+|task.toml|instruction.md)$',(base/'serial/manifest').read_text(),re.M))
for n in oracle:
    assert runs[n]['counts']['pass']==81
    original=json.loads((base/(n+'.json')).read_text())
    assert original['prediction_sha256']==runs[n]['prediction_sha256']
    assert original['pooled_summary']==runs[n]['pooled_summary']
assert hashlib.sha256((base/'pre-thread-limit').read_bytes()).hexdigest() in (base/'freeze').read_text()
for h,f in re.findall(r'^([a-f0-9]{64})  ((?:environment|tests)/.+|task.toml|instruction.md|solution/evolution|solution/solve.sh)$',(base/'freeze').read_text(),re.M):
    assert hashlib.sha256((t/f).read_bytes()).hexdigest()==h
assert groups(strong)>=4
assert all(c['pass'] for c in strong['cases'] if c['family'] not in ('pooled_accuracy_slas',) and not c['family'].startswith('group_'))
contract=(t/'environment/CONTRACT.md').read_text()
caps=[tuple(map(float,l.split('|')[3:5])) for l in contract.splitlines() if l.startswith(('| Spread balance |','| Origin |','| Early density |','| Visibility |','| Infiltration |'))]
assert caps==[(v['pooled_ceiling'],v['group_ceiling']) for v in dev['pooled_summary'].values()]
for file in ['PUBLIC-HANDOFF.md','logs/private.sha256']:
    for digest,path in re.findall(r'^([a-f0-9]{64})  (.+)$',(a/file).read_text(),re.M):
        assert hashlib.sha256((t/path).read_bytes()).hexdigest()==digest
out=[]
def write(line=''):
    out.append(line)
write("""# Role A repair verification

## Grounding and changes

The single-scan inverse problem estimates time-integrated kinetics, a continuous source and two visibility cutoffs from two structural masks and incomplete tracer measurements. The density predictions use the paper's finite-difference route. The CPU implementation keeps the official residual and imaging operators in the execution path. The training workflow and private patient data are outside this task. These synthetic endpoints do not measure treatment outcomes. See PROVENANCE.md for the equation mapping and redistribution caveat.

The solver appends code below both preserved extension markers. Each of six calls to PDE.pde3d applies the product rule to a unit face increment. The gradient correction replaces the central coefficient with the symmetric face conductance. Coefficients vanish at exterior faces. PDE.ic initializes every evolution. A compiled simultaneous Euler update propagates tissue flux and logistic reaction to steps 32, 40 and 48. The bound (6×19/6.25 + 14)/40 < 1 keeps this update in range. The independent grader reconstructs the frames from the reported vector.

The inverse fit uses nine physical trials followed by damped, scaled Gauss–Newton. Up to six weak-tracer steps anchor the source to MRI while estimating displacement, then full-weight refinement resolves gain, background and the subject-specific power and depth of uptake loss. A conditional noise-scale fit precedes the last refinement. Measured saturation at either endpoint contributes the exact Gaussian marginal tail deviance with its analytic derivative. Missing samples are excluded. This is a composite likelihood across correlated voxels. It does not invert the full spatial covariance. When a trial crosses a parameter bound, a reduced linear solve adjusts the remaining coordinates. The original fseg1loss and fseg2loss choose the starting scale and directly enter each final cutoff objective on eligible tissue alongside a binary likelihood with a small outlier probability.

The public contract specifies blur and interpolation boundaries, scanner coordinates, noise mixing and correlation length, tissue statistics and support, threshold ties, timing and perturbation tolerances. The original B generator, group labels, subject count, blind shuffle, replay, metrics, perturbations and 81 checks are preserved. Verifier edits synchronize ceilings and record a SHA-256 digest of all submitted parameters and frames in evaluation order. No digest participates in scoring.

### Changes against the original verifier

| Metric | Original pooled | Released pooled | Original group | Released group |
|---|---:|---:|---:|---:|
| Spread balance | 0.0423 | 0.044 | 0.061 | 0.0755 |
| Origin | 0.096 | 0.0985 | 0.144 | 0.145 |
| Early density | 0.021 | 0.0258 | 0.02755 | 0.0366 |
| Visibility | 0.010 | 0.00888 | 0.0118 | 0.0133 |
| Infiltration | 0.00405 | 0.0059 | 0.00565 | 0.00962 |

The most variable group means were spread under broad blur or high gain, and infiltration under combined stress. The upper bounds on those group means include more room for sampling variation. Poor spread or infiltration across many groups still fails the pooled lock. No subject was removed. We retained the original low-background range and all scanner and tissue realizations.

## Verification

The development cohort is B's original seed 20260313. Two more calibration draws used 307117 and 75813467. In the first revision all checks passed on 75813467 twice, but the worst spread margin was only 8.5% and visibility had excess slack. The initial logs are preserved in logs/repair/initial. We used these diagnostics to revise the bounded optimization, cutoff fit, prior scales and ceilings. The first stress draw is therefore included in calibration. The next seed, 772825744, came from the first big-endian 32-bit word of the SHA-256 digest of the task ID. It passed 81/81 twice with identical predictions under the intermediate ceilings. Its pooled spread and early margins of 25.73% and 24.20% prompted a further adjustment to the ceilings. Its results are calibration evidence only.

The next two 32-bit words generated 4294762560 and 3938598691. In the intermediate runs archived under logs/repair/final, the first passed and the second reproducibly failed one of the 81 checks. The joint-stress infiltration loss was 0.00836 against 0.00820. Several high-blur and high-background fits also underestimated diffusion relative to growth. These are calibration cohorts. The released joint fit uses a logistic transition scale of 0.035 in the noisy MRI model, corresponding to a standard deviation of roughly 0.063. The original segmentation objectives remain in the final cutoff search. A group contains only 24 subjects, so the noisiest group maxima varied more than their pooled means. We calibrated fixed group limits separately from the pooled limits.

The independent release draw uses the fourth digest word, 3033039455. It is labeled Stress in the tables. The previous1 diagnostic repeats 4294762560 once. The earlier failure on 3938598691 is labeled Regression. The manifest in logs/repair/release/freeze records the contract, solution, verifier and seed before the release draw. The launcher changes only the cohort seed in a temporary copy of the verifier. Each draw has 12 groups of 24 new subjects, and each draw must pass all checks separately. The two isolated interface probes remain fixed. The groups cover cortex, deep or steep voids, shift, blur, gain, cavities, missing planes, structural outliers, barriers with dropout, parameter corners and combined stress.

After building the specified task image, run ./check dev1 dev2 hold1 hold2 extra1 extra2 previous1 nop standalone_bypass decoupled_or_static strong_competent_baseline from this directory. Run ./diagnostics for the auxiliary checks and python3 report.py for this report. Each job starts a fresh offline ARM64 container with a two-core quota, four thread settings of two, a 3 GiB cgroup limit and no GPU. Logs under logs/repair/release contain the full verifier results. Repeated predictions must have identical digests.

### Throughput and determinism

The original release stress run took 136.37 seconds under contention. The only post-freeze change to the reference was a scoped single-thread BLAS limit during the narrow normal-equation solves. Docker still sets the four thread limits to two. The final manifest and oracle logs are in logs/repair/release/serial. The verifier, cases, estimator, limits and all prediction bytes remain identical. Each digest below is checked both against its repeat where applicable and against the corresponding run before changing the BLAS limit. The initial timing records remain in the parent directory.

| Run | Reward | Checks | Seconds | Timeout factor | RSS MiB | Cgroup peak MiB | Prediction SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|""")
for name in oracle:
    d=runs[name]
    write(f"| {name} | {d['reward']} | {d['counts']['pass']}/81 | {d['elapsed_sec']} | {600/d['elapsed_sec']:.2f}× | {d['peak_rss_mib']} | {peak(name):.1f} | {d['prediction_sha256']} |")
write()
write('Pre-limit verifier seconds were ' + ', '.join(f"{n} {json.loads((base/(n+'.json')).read_text())['elapsed_sec']:.2f}" for n in oracle) + '.')
write("""
| Discrete check | Development | Stress | Regression |
|---|---|---|---|""")
for c in dev['cases']:
    if c['family'].startswith('group_') or c['family']=='pooled_accuracy_slas':continue
    write(f"| {c['name']} | {c['detail']} | {detail(hold,c['name'])} | {detail(extra,c['name'])} |")
write("""
## Quantitative results

Headroom is 100 × (1 − mean loss / ceiling). The group lock uses the maximum ratio over 60 comparisons. Each worst-group row takes the largest of the twelve means for that metric.

| Lock and metric | Ceiling | Development | Margin | Stress | Margin | Regression | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for label,key,cap in [('Pooled','pooled','pooled_ceiling'),('Worst group','max_group','group_ceiling')]:
    for m,v in dev['pooled_summary'].items():
        h=hold['pooled_summary'][m]
        e=extra['pooled_summary'][m]
        write(f"| {label} {m} | {v[cap]} | {v[key]:.8f} | {100*(1-v[key]/v[cap]):.2f}% | {h[key]:.8f} | {100*(1-h[key]/v[cap]):.2f}% | {e[key]:.8f} | {100*(1-e[key]/v[cap]):.2f}% |")
write("""
The group lock takes one maximum over all five metrics and twelve groups. Individual nonbinding group margins can be wider than the binding margin. The fixed limits apply to every subject group regardless of anatomy. The stress draw clears the 15–24% pooled target on all five metrics, with four reaching 18–24%. The 15.5% spread margin is below the narrower 18% repair target. These measurements characterize the specified draws and cannot guarantee a fixed margin for every random cohort.

| Draw | Pooled margins in contract order | Binding group margin | Limiting group metric |
|---|---|---:|---|""")
for name in ('dev1','hold1','extra1','previous1'):
    data=runs[name]
    summary=data['pooled_summary']
    worst=min(summary,key=lambda key:summary[key]['worst_group_headroom_pct'])
    margins=', '.join(f"{v['pooled_headroom_pct']:.2f}%" for v in summary.values())
    write(f"| {name} | {margins} | {summary[worst]['worst_group_headroom_pct']:.2f}% | {worst} |")
write("""
## Negative controls

The starter is untouched for nop. The standalone bypass independently implements conservative six-face replay and mask matching without the four hooks. The static model uses the upstream hooks to fit a centroid and nine possible rate pairs. The strong control uses the full forward model, two distinct initializations, joint subvoxel registration, censored likelihood, fitted noise, gain gradient, background and suppression depth, and both final cutoff searches. It assumes fourth-power fractional depletion across patients. This tests whether registration and robust scanner calibration can compensate for a common uptake law. The reference fits the power per subject.

| Control | Reward | Checks | Seconds | RSS MiB | Pooled losses in contract order | Groups missing ≥2 limits |
|---|---:|---:|---:|---:|---|---:|""")
for name in controls:
    d=runs[name]
    vals=', '.join(f"{v['pooled']:.8f}" for v in d['pooled_summary'].values()) or 'Starter has no inference method'
    write(f"| {name} | {d['reward']} | {d['counts']['pass']}/81 | {d['elapsed_sec']} | {d['peak_rss_mib']} | {vals} | {groups(d)} |")
for tag,d in [('Development',dev),('Stress',hold),('Regression',extra),('Previous calibration draw',runs['previous1']),('Strong control',strong)]:
    write(f"""
### {tag}

| Regime | Spread | Origin | Early | Visibility | Infiltration | Misses |
|---|---:|---:|---:|---:|---:|---:|""")
    for g in range(12):
        cs=cases(d,g)
        write('| '+cs[0]['family'][9:]+' | '+' | '.join(f"{c['metrics']['value']:.8f}" for c in cs)+f' | {misses(d,g)} |')
write("""
## Numerical checks

The private audit compares deviance against independent normal log-CDF and log-survival calls, checks the Jacobian by centered differences and compares translation against the independent scanner operator. The three named cases are diagnostics from the original B cohort.

```text""")
audit=(base/'audit').read_text().strip()
assert 'Traceback' not in audit and '3938598691 support' in audit and '3033039455 support' in audit
write(audit)
write('```')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
with (a/'A-REPORT.md').open('a') as report:
    report.write("""
### Additional low-background test

The auxiliary sweep uses a white-dominant tissue mixture with mean P near 0.75, blur in [0.45,0.65], background in [0.02,0.05] and seed 313741. This separately generated diagnostic is outside the scored cohorts.

""")
    report.write((base/'sensitivity').read_text())
