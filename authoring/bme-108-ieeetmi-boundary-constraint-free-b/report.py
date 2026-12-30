from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
base=a/'repair/verified'
strong='strong_competent_baseline'
names=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static',strong,'independent','modal']
def load(p):
    d=json.loads((p/'results.json').read_text())
    d.pop('build_sec')
    for c in d['cases']: c.pop('sec')
    return d
results={k:load(base/k) for k in names}
o=results['oracle1']
assert o==results['oracle2']
assert 'Interface OK' in (base/'smoke.log').read_text()
hits=re.findall(r'(\d+) hits passed',(base/'projections.log').read_text())
assert len(hits)==13 and int(hits[0])==600 and sum(map(int,hits[1:]))==53427
assert (base/'truth.log').read_text().count(' True ')==12
assert (a/'a-controls'/strong/'ForceDrivenRegistration.cpp').read_bytes()==(a/'b-controls/strong-competent-baseline/ForceDrivenRegistration.cpp').read_bytes()
old=a/'repair/review'
for k in ('oracle',strong):
    assert (old/k/'reward.txt').read_text().strip()=='1.0'
contract=(t/'environment/CONTRACT.md').read_text()
limits=[[float(v) for v in line.split('|')[2:-1]] for line in contract.splitlines() if line.startswith(('| Pooled |','| Each case'))]
assert len(limits)==2
out=['''# Role A repair verification

The independent Role B control beat the previous reference across all five axes. Both scored 1.0 when replayed with the archived tests and solution in repair/review. The earlier Role B freeze and reports apply to that revision.

## Registration and discrimination

The original contact patterns were almost collinear with the supplied axes. That made axial basis functions unusually effective even though the desired motion was three-dimensional. The 12 phantoms retain their seeds, geometry, five signed contacts per column, six acquisitions, and six families. The revised load perturbation standard deviation is 0.18 per coordinate in relative force units, up from 0.025. Elastic RMS motion is 1.25 and 0.94 mm for the two columns, up from 0.88 and 0.61. Each contact can produce oblique motion. Partial visibility and unlabelled scans make transverse load recovery interact with rigid alignment and phase estimation. A common set of case ceilings replaces the three noise bands. No hidden inputs, seeds or per-case tuning enter the reference.

Engine.cpp assembles upstream tetrahedral stiffness, adds capsule springs, factors the matrix, solves both equilibrium fields and updates upstream closest-triangle barycentric projections at each iteration. ForceModel.cpp represents spatially correlated nodal forces along and transverse to the measured axes, separates rigid motion from self-balanced loads and computes their elastic response. ForceDrivenRegistration.cpp jointly fits the two columns using robust normal residuals with refreshed correspondences. The verifier independently assembles stiffness in SciPy and evaluates local gradients at all six levels and zero. Each mesh supports 256 volume-sampled embedded targets. Independent exhaustive triangle and edge checks verified barycentric reconstruction and nearest distances at the initial geometry for 53,427 observations plus a separate 600-point probe. All 12 truth fields passed with zero metric error. These are simulation tolerances without clinical validation.

The verifier checks fixed sources against hashes and rebuilds in a clean directory. The bypass installs a separate two-state rigid registration program that the clean build ignores. The static control fits one elastic field. The primary strong control is byte-identical to the Role B implementation with 48 axial Gaussian basis functions per column, force and moment balancing, explicit rigid motion and robust joint optimization. Two extra controls use 32 Gaussian vector centres with area weighting and 115 elastic response modes per column respectively.

## ARM64 CPU Docker verification

Run `bash gate.sh verified oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline independent modal smoke`, `bash check-projection.sh >repair/verified/projections.log 2>&1`, `bash truth.sh >repair/verified/truth.log`, `python3 handoff.py` and `python3 report.py`. Reproduce the original failure with `TASK="$PWD/repair/review" bash gate.sh review oracle strong_competent_baseline` from this directory. Each verification uses a fresh offline container with two CPUs and a 3 GiB memory limit. The single public interface smoke passed. Both oracle result records match exactly after excluding timing fields. Raw JSON, wall times including compilation and cgroup peaks are under repair/verified.

| Run | Reward | Cases passed | Families fully passed | Cases failing ≥2 metrics | Pooled misses | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---|---:|---:|''']
multi={}
times=[]
for k,d in results.items():
    reward=float((base/k/'reward.txt').read_text())
    log=(base/(k+'.log')).read_text()
    peak=int(re.search(r'peak_bytes (\d+)',log)[1])/2**20
    m=re.search(r'real\s+(\d+)m([\d.]+)s',log)
    sec=60*int(m[1])+float(m[2])
    assert reward==float(k.startswith('oracle')) and peak<=3072
    if reward: times.append(sec)
    assert len(d['cases'])==12 and all('metrics' in c for c in d['cases'])
    multi[k]=sum(len(set(c['failed']).intersection(c['metrics']))>=2 for c in d['cases'])
    fam=sum(x['fail']==0 for x in d['families'].values())
    miss=', '.join(d['pooled']['failed']) or 'none'
    out.append(f"| {k} | {reward} | {d['counts']['pass']}/12 | {fam}/6 | {multi[k]} | {miss} | {sec:.3f} | {peak:.1f} |")
assert multi[strong]>=4 and len(results[strong]['pooled']['failed'])>=2 and max(times)<=120
out.append(f'''
The 600 s verifier budget is {600/max(times):.1f}× the slower oracle run. All 12 cases, all six families, all five pooled limits and every physical check are mandatory. Discrete gates have no partial credit.

## Calibration

Each cell gives oracle error / limit and 100 × (1 − error/limit). The pooled row and column-wise worst case determine binding margins. All cases use the same ceilings.

| Scope | Target | Excursion | Normal | Strain | Tail |
|---|---:|---:|---:|---:|---:|''')
worst={key:max(c['metrics'][key] for c in o['cases']) for key in o['pooled']['metrics']}
for i,c in enumerate([o['pooled'],dict(metrics=worst,limits=o['cases'][0]['limits']),*o['cases']]):
    assert list(c['limits'].values())==limits[int(i>0)]
    cells=[]
    for val,lim in zip(c['metrics'].values(),c['limits'].values()):
        gap=100*(1-val/lim)
        assert gap>=15 and (i>1 or gap<=24)
        cells.append(f'{val:.7f} / {lim:g} ({gap:.2f}%)')
    label=['Pooled','Worst'][i] if i<2 else str(c['id'])+' '+c['family']
    out.append('| '+label+' | '+' | '.join(cells)+' |')
out.append('\n| Pooled metric | Original oracle | Original Role B | Former limit | Revised oracle | Revised Role B | New limit | Headroom |\n|---|---:|---:|---:|---:|---:|---:|---:|')
before=load(old/'oracle')['pooled']
old_control=load(old/strong)['pooled']
for key,x in o['pooled']['metrics'].items():
    lim=o['pooled']['limits'][key]
    out.append(f"| {key} | {before['metrics'][key]:.8f} | {old_control['metrics'][key]:.8f} | {before['limits'][key]} | {x:.8f} | {results[strong]['pooled']['metrics'][key]:.8f} | {lim} | {100*(1-x/lim):.2f}% |")
physics=[x['physics'] for x in o['cases']]
out.append('\n| Physical gate | Oracle worst | Required |\n|---|---:|---:|')
for key,limit in zip(physics[0],['≤1e-5','≤1e-9','≥0.64','≤1.36','≥0.58','≤1.42']):
    worst=(min if key.endswith('min') else max)(p[key] for p in physics)
    out.append(f'| {key} | {worst:.9g} | {limit} |')
out.append('\nBoth fields passed finite and magnitude checks.\n\n## Strong controls\n')
for k in names[-3:]:
    d=results[k]
    out.append('**'+k+'** pooled errors in table order were '+', '.join(f'{x:.8f}' for x in d['pooled']['metrics'].values())+'.\n')
    out.extend(f"- Case {c['id']} missed {', '.join(c['failed']) or 'no limits'}" for c in d['cases'])
    out.append('')
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Tetrahedral elasticity with capsule springs','Closest-triangle projection on moving surfaces','Joint inverse oblique loads across six partial views','Embedded target and element distortion checks'],wrong_controls_failed=4,additional_controls_failed=2,strong_baseline_failed_regimes=multi[strong],strong_baseline_reward=0.0)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
