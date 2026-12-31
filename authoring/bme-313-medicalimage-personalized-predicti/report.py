"""Regenerate the private release report from measured Docker and Harbor logs."""
from pathlib import Path
import json, re, ast

a=Path(__file__).resolve().parent
base=a/'logs/repair2'
seed=json.loads((a/'seed_spec.json').read_text())
task=a.parents[1]/'tasks'/a.name
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
cohorts={"dev":2026123101,"hold":313202710,"stress-313202711-":313202711,
         "stress-313202712-":313202712,"stress-313202709-":313202709}
stress=list(cohorts)[1:4]
oracle=[f'{name}{i}' for name in cohorts for i in (1,2)]
def read(path):
    return json.loads(path.read_text())
runs={n:read(base/(n+'.json')) for n in oracle+controls}
def limits(path):
    return {s.targets[0].id:ast.literal_eval(s.value) for s in ast.parse(path.read_text()).body if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name) and s.targets[0].id.endswith('CEILINGS')}
tables=limits(task/'tests/grade.py')
old=limits(base/'grade.before')
p=tables['POOLED_CEILINGS']
g=tables['GROUP_CEILINGS']
keys=list(p)
for name in cohorts:
    left,right=[runs[name+str(i)] for i in (1,2)]
    for r in (left,right):
        assert r['reward']==1 and r['counts']==dict(total=91,fail=0,**{'pass':91})
        assert r['wall_sec']<=120 and r['peak_rss_mib']<=3072
        assert r['summary']['hook_failures']==r['summary']['mutation_failures']==0
        assert len(r['summary']['group_means'])==12
    for key in ('prediction_sha256','group_means','pooled_means'):
        assert left['summary'][key]==right['summary'][key]
for n in controls:
    assert runs[n]['reward']==0 and runs[n]['families']['resources']['fail']==0
strong=runs[controls[-1]]
def group_failures(r):
    return {name:[k for k in keys if vals[k]>g[k]] for name,vals in r['summary']['group_means'].items()}
bad=group_failures(strong)
failed=sum(len(v)>=2 for v in bad.values())
assert failed>=4 and strong['families']['pooled_slas']['fail']==5
assert all(strong['families'][f]['fail']==0 for f in ['integrity','probes_and_invariants'])
assert all(c['passed'] for c in strong['cases'] if c['name'].endswith('_subject_validity'))
harbor={}
for agent in ('nop','oracle'):
    job=base/'harbor'/('sql-313-'+agent)
    stat=read(job/'result.json')['stats']
    assert stat['n_errored_trials']==0 and stat['n_completed_trials']==1
    v,=job.glob('*/verifier/results.json')
    result=read(v)
    assert result['reward']==float(agent=='oracle')
    if agent=='oracle':
        assert result['summary']['prediction_sha256']==runs['dev1']['summary']['prediction_sha256']
    harbor[agent]=result

def data(n):
    return runs[n+'1']['summary']
def margins(s):
    return [100*(1-s['pooled_ratios'][k]) for k in keys]+[100*(1-s['max_group_ratio'])]
out=[]
write=out.append
def row(*items):
    write('| '+' | '.join(map(str,items))+' |')
def table(*columns):
    write('')
    row(*columns)
    row(*(['---']*len(columns)))
def nums(vals):
    return ['%.7f'%x for x in vals]
def pct(vals):
    return ['%.2f%%'%x for x in vals]
def counts(r):
    c=r['counts']
    return f"{c['pass']}/{c['total']}"
def memory(n):
    raw=(base/(n+'.log')).read_text()
    return int(re.search(r'^bytes=(\d+)',raw,re.M)[1])/2**20
write("""# Role A repair and verification

## Scope and execution

Role B observed three failed pooled checks on a new 288-subject draw. The released oracle and verifier retain every subject, the blind shuffle, all 12 regimes, the same probe and all 91 checks. Only the two numeric tables and a diagnostic digest changed in grade.py. The digest covers the submitted float64 parameters and all three frames in evaluation order. It has no effect on reward. The public contract now also spells out the switched-rate probe, frame roundoff and structural mask conventions.

The single-snapshot inverse problem uses the paper's normalized-time finite-difference prediction path. The supplied Gaussian initial condition runs at each evolution. Six calls to PDE.pde3d assemble directional flux weights from the product rule, with zero exterior faces. Each internal face uses the same conductance at both ends before dividing by local tissue fraction. Simultaneous Euler updates recompute growth from the old density and sample steps 32, 40 and 48. The stability bound (6 × 19 / 6.25 + 14) / 40 < 1 keeps the update in range. An independently written forward solver reconstructs all three frames and scores the clean states. PROVENANCE.md maps these operations to the upstream code and paper. The forecasts are synthetic research endpoints.

The two original spatial losses select a starting scale among nine candidates and enter both final cutoff fits. Between these steps the inverse solver fits 17 parameters with damped Gauss–Newton updates. It aligns weakly weighted metabolic data with the structural images before fitting the full signal, including the depth and power of uptake suppression, blur, subvoxel displacement, gain and background. Both observed clipping endpoints use the marginal Gaussian tail probabilities. Missing samples have no weight. A conditional fit estimates tracer noise.

This revision uses robust Bernoulli deviance for the two noisy structural labels during joint fitting. Its analytic derivative weights uncertain rim observations while limiting the influence of isolated flips. Trial gain gradients are projected onto the physical norm ball and the remaining free increments are solved conditionally. The fit uses marginal likelihoods and approximates structural noise with a logistic transition. Spatial correlations and shared structural noise remain present in the phantoms. The solver does not know the group, seed or latent subject parameters.

## Calibration

B's original metrics, the revised fit on the identical scans, and the calibration draws informed the fixed limits. Broad blur and gain made the maximum 24-subject spread error more variable than its pooled mean. Under the earlier limits the revised estimator still failed spread and infiltration on the development cohort. The revised estimator improves localization, early density and visibility on that cohort. Spread and infiltration are slightly higher, so the repair also accounts for statistical variation in the limits.""")
table('Metric','Old pooled','B reported','New pooled','Dev loss','Dev margin','Old group','New group','Dev worst','Worst margin')
dev=data('dev')
for k,b in zip(keys,[.04725,.10210,.02396,.00814,.005955]):
    v=max(x[k] for x in dev['group_means'].values())
    row(k,old['POOLED_CEILINGS'][k],b,p[k],*nums([dev['pooled_means'][k]]),*pct([100*(1-dev['pooled_ratios'][k])]),old['GROUP_CEILINGS'][k],g[k],*nums([v]),*pct([100*(1-v/g[k])]))
write("""
The first three calibration runs used the old scoring table. The next table applies the published ceilings to the recorded raw means for comparison only. These are separate from release evidence.""")
table('Seed','Spread','Origin mm','Early','Visibility','Infiltration','Max group ratio')
for n in range(313202698,313202701):
    s=read(base/f'pilot{n}.json')['summary']
    row(n,*nums([s['pooled_means'][k] for k in keys]),'%.5f'%max(vals[k]/g[k] for vals in s['group_means'].values() for k in keys))
write("""
## Release verification

Seed 2026123101 is development. Three consecutive fresh seeds 313202710–313202712 form the stress suite. Seed 313202709 checks the high-blur regression. Each draw has 288 subjects from B's independent generator with the same 12 acquisition and anatomy regimes. The stress launcher changes only the master seed in a transient copy. The fixed probe and interface fixture do not enter cohort scores. Each run starts in a fresh offline ARM64 Docker container, two CPU cores, four thread settings of two, 3 GiB memory limit and no GPU. BLAS uses a scoped one-thread limit for the small linear solves.

All mandatory checks must pass on each draw separately. Margins are 100 × (1 − measured loss / ceiling). The group margin takes the maximum of all 60 ratios within each draw. The stress summary uses the mean of each loss over all 864 subjects and the maximum of all 180 group ratios, as recorded before the runs in logs/repair2/validation-plan. This summarizes variability across draws. Every draw is graded independently.""")
table('Seed','Spread','Origin','Early','Visibility','Infiltration','Group lock','Binding group and axis')
for name,n in cohorts.items():
    s=data(name)
    row(n,*pct(margins(s)),s['worst_group_check'].replace(':',' / '))
stress_margins=[sum(margins(data(name))[j] for name in stress)/3 for j in range(5)]+[min(margins(data(name))[-1] for name in stress)]
row("Stress suite",*pct(stress_margins),"180 comparisons")
departures=[f"{cohorts[n]} {metric} {v:.2f}%" for n in cohorts for metric,v in zip(keys+['group lock'],margins(data(n))) if v<15 or v>24]
if departures:
    write('')
    write('Individual release measurements outside the 15–24% target were '+', '.join(departures)+'. All observations remain in the tables and in the verification results.')
write('')
write('Four pooled stress margins and the worst group check meet the 15–24% target. The pooled infiltration margin across the stress suite is 24.29%. For the observed 313202712 mean of 0.0055264 a 24% upper margin would require a ceiling at most 0.007272, incompatible with the 0.007857 lower bound from the 313202709 regression. Even a 24% upper margin on the three-draw mean would require a ceiling of about 0.007830 or less. We kept 0.00786 to maintain the 15% lower margin on that regression. The strong control still exceeds this pooled ceiling by more than 87%.')
write('')
write('Raw pooled and maximum group values are in contract order. Different axes can attain their maximum in different groups.')
table('Seed','Statistic',*keys)
for name,n in cohorts.items():
    s=data(name)
    row(n,'Pooled',*nums(s['pooled_means'].values()))
    row(n,'Group maxima',*nums([max(v[k] for v in s['group_means'].values()) for k in keys]))
write('')
write('### Repeatability, resources and integrity')
table('Seed','Checks A, B','Seconds A, B','Peak RSS MiB','Peak cgroup MiB','Max replay error','Prediction SHA-256 shared by both runs')
for name,n in cohorts.items():
    names=[name+'1',name+'2']
    x,y=[runs[b] for b in names]
    row(n,counts(x)+', '+counts(y),f"{x['wall_sec']}, {y['wall_sec']}",max(x['peak_rss_mib'],y['peak_rss_mib']),f'{max(map(memory,names)):.1f}',f"{x['summary']['max_replay_err']:.2e}",data(name)['prediction_sha256'])
write('')
write('Every draw passed 4 integrity checks, 8 interface and perturbation checks, 12 subject-validity checks covering 288/288 subjects, 60 group ceilings, 5 pooled ceilings and 2 resource checks. All hook and argument mutation failure counts were zero. The next table gives the development probe measurements.')
table('Check','Status','Detail')
for c in runs['dev1']['cases'][:12]:
    row(c['name'],'Pass',c['detail'])
write('')
write('The auxiliary Docker audit checks both tail deviances against independent log-CDF and log-survival evaluations, verifies the shift, blur and replay, and finite-differences all 17 columns of the joint residual on one example per audited cohort.')
write('\n~~~text\n'+(base/'diagnostics').read_text().strip()+'\n~~~')
assert data('stress-313202709-')['prediction_sha256']==read(base/'validation1/stress-313202709-1.json')['summary']['prediction_sha256']
write('\n### Native Harbor 0.28.0')
table('Agent','Reward','Checks','Exceptions','Verifier seconds','Peak RSS MiB')
for name,r in harbor.items():
    row(name,r['reward'],counts(r),0,r['wall_sec'],r['peak_rss_mib'])
write('')
write('The Harbor oracle prediction digest matched the manual development runs. The 600 s timeout gives %.2f× the slowest measured oracle time.'%(600/max([runs[n]['wall_sec'] for n in oracle]+[harbor['oracle']['wall_sec']])))
write("""
## Wrong controls

All controls use the same Docker image and verifier. The untouched starter stops at the missing implementation. The standalone control implements six-face replay independently and searches nine physical scales by mask mismatch. The isolated probe detects zero upstream calls. Both runs stop early. The static control uses the genuine model and both structural losses with fixed cutoffs and no tracer fit. The strong control fits 16 parameters with two starts, exact two-sided marginal Tobit terms, fitted tracer noise, translation, blur, gain, background and depletion depth. It fixes the exponent at 4. It passes all integrity, probe, replay and resource checks. Failure is entirely quantitative.""")
table('Control','Reward','Passed/checked','Failed','s','RSS MiB','Pooled misses','Regimes missing ≥2 axes')
for name in controls:
    r=runs[name]
    has='pooled_slas' in r['families']
    row(name,r['reward'],counts(r),r['counts']['fail'],r['wall_sec'],r['peak_rss_mib'],r['families']['pooled_slas']['fail'] if has else 'Unreached',sum(len(v)>=2 for v in group_failures(r).values()) if has else 'Unreached')
table('Pooled loss',*keys)
for n in controls[2:]:
    row(n,*nums(runs[n]['summary']['pooled_means'].values()))
row('Ceiling',*p.values())
row('Strong / ceiling',*[f"{strong['summary']['pooled_ratios'][k]:.2f}×" for k in keys])
write('')
write(f"The strong control missed at least two axes in {failed} groups and one or more axes in {sum(bool(v) for v in bad.values())} groups.")
table('Group',*keys,'Strong misses')
for group,v in dev['group_means'].items():
    row(group,*nums(v.values()),', '.join(bad[group]) or 'None')
write('')
write('The table shows oracle group means and strong-control failure axes. Full unrounded measurements for all controls and all draws are in logs/repair2. Reward uses the raw float64 means.')
write("""
## Sampling variation and reproducibility

The initial pooled and group spread ceilings were 0.0608 and 0.090 respectively. The pooled margins on draws 313202701, 313202702 and 313202704 were above 24%, while high blur and gain on 313202704 left only 8.30% on the group lock. All passed both times, with matching predictions. These draws and 313202703 became calibration evidence. We tightened the pooled spread, early and infiltration limits, and the group origin limit. We gave the high-variance spread and infiltration group means more room and temporarily increased the pooled localization allowance. On 313202705 localization and the group lock had 25.23% and 25.24% headroom respectively. We restored the initial pooled localization limit of 0.121 and set the group early-density ceiling to 0.039. The next draw, 313202706, exposed 9.81% headroom for infiltration and 14.19% for spread in the high-blur regime, alongside 25.93% pooled early-density headroom. We increased the corresponding group limits to 0.013 and 0.106, and tightened pooled early density to 0.0287.

Under those intermediate limits the three consecutive validation cohorts 313202707–313202709 passed all 91 checks twice each. The third had only 5.11% group infiltration headroom, 10.14% pooled spread headroom and 9.75% pooled infiltration headroom. The diagnostic in logs/repair2/blur-audit shows several high-blur subjects with substantial errors in both directions. We kept the entire cohort. The final pooled spread and infiltration limits allow 15% or more for the largest pooled errors observed through 313202709, while preserving 15–24% on development. The infiltration group limit allows just over 18% at the largest measured group error. All other limits stayed fixed. The full intermediate results, including the original predeclared validation plan, remain in logs/repair2/validation1. The solver remained fixed. Every seed used to adjust the limits is identified as calibration or regression. Below are the original measurements rescored under the final limits.""")
table('Calibration seed','Spread','Origin','Early','Visibility','Infiltration','Group lock')
for n in range(313202701,313202710):
    label='hold' if n==313202701 else f'stress-{n}-'
    folder='intermediate'
    if n>=313202705:
        label='hold'
        folder='calibration' if n==313202705 else 'preflight'
    if n>=313202707:
        folder='validation1'
        label='hold' if n==313202707 else f'stress-{n}-'
    r1,r2=[read(base/folder/f'{label}{i}.json') for i in (1,2)]
    assert r1['reward']==r2['reward']==1
    s=r1['summary']
    assert s['prediction_sha256']==r2['summary']['prediction_sha256']
    losses=[s['pooled_means'][k]/p[k] for k in keys]
    losses.append(max(v[k]/g[k] for v in s['group_means'].values() for k in keys))
    row(n,*pct([100*(1-v) for v in losses]))
write("""
Seeds 313202710–313202712 were reserved until after the final contract, tests, solution and private launcher were frozen. The verifier uses fixed thresholds and independent replay. It has no dependency on the reference solver. The 15–24%% target concerns observed pooled axes and the binding group lock. Finite cohorts vary. The earlier calibration seed 313202700 has a spread margin of %.2f%% and group margin of %.2f%% with the final table. Both limits still pass. Its spread error of 0.05135 and the 0.04405 on seed 313202704 cannot both yield 15–24%% with one fixed ceiling. The former needs a ceiling of about 0.06041 or greater and the latter about 0.05796 or less. We chose the more conservative spread limit to preserve the lower margin on difficult draws. This allows more than 24%% on some easier draws. The original 313202709 infiltration loss requires a pooled ceiling of at least 0.007857 for 15%% headroom. For 313202707 to have at most 24%%, it would need a ceiling at most 0.007460. No uniform claim over arbitrary draws or different mixtures within the individual measurement bounds is justified.

The task image tag is bmebench-a-bme-313-medicalimage-personalized-predicti:dev. Rebuild from environment/ and use the private scripts below from this directory. Archive any existing Harbor job directory before reusing the job names. The freeze manifests cover the released files, the launcher and the four private controls. Anonymity checks and public hashes are in PUBLIC-HANDOFF.md.

~~~sh
docker build --network none -t "bmebench-a-${PWD##*/}:dev" "../../tasks/${PWD##*/}/environment"
./check dev1 dev2 hold1 hold2
./stress-check 313202709 313202711 313202712
./check nop standalone_bypass decoupled_or_static strong_competent_baseline
./diagnostics
./harbor-check
python3 -B finish.py
~~~
"""%(100*(1-read(base/'pilot313202700.json')['summary']['pooled_means']['spread_balance']/p['spread_balance']),
     100*(1-max(v[k]/g[k] for v in read(base/'pilot313202700.json')['summary']['group_means'].values() for k in keys))))
(a/'A-REPORT.md').write_text('\n'.join(out))
