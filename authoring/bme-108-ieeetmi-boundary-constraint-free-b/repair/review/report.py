from pathlib import Path
import json, re
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
base=a/'repair/final'
names='oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline independent'.split()
def load(p):
    return json.loads((p/'results.json').read_text())
results={k:load(base/k) for k in names}
assert (base/'oracle1/results.json').read_bytes()==(base/'oracle2/results.json').read_bytes()
assert 'Interface OK' in (base/'smoke.log').read_text()
assert (base/'projections.log').read_text().count('hits passed')==13
assert (base/'truth.log').read_text().count(' True ')==12
assert (a/'a-controls/independent/install.sh').read_bytes()==(a/'b-controls/strong-competent-baseline/prepare.sh').read_bytes()
for k in ('oracle','independent'):
    assert (a/'repair/original'/k/'reward.txt').read_text().strip()=='1.0'
contract=(t/'environment/CONTRACT.md').read_text()
limits=[[float(v) for v in line.split('|')[2:-1]] for line in contract.splitlines() if line.startswith(('| Pooled |','| Each case'))]
assert len(limits)==4
out=['''# Role A repair verification

The unmodified independent solver and the former oracle both passed all 12 original cases in Docker. The original data and results are in repair/original. The earlier Role B report and freeze describe that revision only.

## Registration and discrimination

The revised phantoms keep all 12 seeds, six families and six acquisition phases per mesh. Each scan has 360–560 samples. A fixed patch hides 10% of faces across all views, or 18% in the occlusion family, in addition to individual crops. Four signed contacts per column have independently varying widths from 0.80 to 1.22 times their nominal width. This requires extrapolating both motion and local strain under uneven load coverage. The other families stress focal contacts, nearly incompressible tissue, clustered outliers, thin lobes and heterogeneous noise. The limits use the same three observable noise bands for everyone. No case-specific calibration enters the solver.

The fixed C++ driver assembles upstream tetrahedral stiffness, adds surface springs, factors the matrix, solves both equilibrium fields and updates upstream closest-triangle barycentric projections at each iteration. The oracle separates rigid motion from self-balanced nodal loads, models smooth directional contact with weaker transverse components and fits both columns jointly with robust projected residuals. SciPy independently assembles equilibrium and evaluates gradients at all six levels and zero. Each phantom has 256 volume-sampled embedded targets. An independent exhaustive face and segment distance check verified barycentric reconstruction and nearest distances at the initial geometry for 33,268 scan points and a separate 600-point probe. All 12 truth fields passed with zero metric error. These are simulation tolerances without clinical validation.

The verifier checks the fixed sources against hashes and rebuilds in a clean directory. The bypass installs a separate two-state rigid registration program that the clean build ignores. The static fit uses one elastic field. The original strong control uses 115 elastic response modes per column plus rigid motion. The additional independent control is byte-identical to Role B's 32-centre Gaussian vector basis implementation with rigid initialization and 28 robust joint updates.

## ARM64 CPU Docker runs

Reproduce with `bash gate.sh final oracle1 oracle2 independent strong_competent_baseline nop standalone_bypass decoupled_or_static smoke`, then `bash check-projection.sh > repair/final/projections.log 2>&1`, `bash truth.sh > repair/final/truth.log`, `python3 handoff.py` and `python3 report.py`. The image uses the authorized base. Each run uses a fresh offline container with two CPUs and a 3 GiB memory limit. The single public interface smoke passed. Both oracle result records match exactly. Raw JSON, wall times including compilation and cgroup peaks are under repair/final.

| Run | Reward | Cases passed | Families fully passed | Cases failing ≥2 errors | Pooled misses | Seconds | Peak MiB |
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
    multi[k]=sum(len(set(c['failed'])-{'physics'})>=2 for c in d['cases'])
    fam=sum(x['fail']==0 for x in d['families'].values())
    miss=', '.join(d['pooled']['failed']) or 'none'
    out.append(f"| {k} | {reward} | {d['counts']['pass']}/12 | {fam}/6 | {multi[k]} | {miss} | {sec:.3f} | {peak:.1f} |")
assert min(multi[k] for k in names[-2:])>=4 and max(times)<=120
out.append(f'''
The 600 s verifier budget is {600/max(times):.1f}× the slower oracle run. All 12 cases, all six families, all five pooled limits and every physical check are mandatory. Discrete gates have no partial credit.

## Calibration

Each cell gives oracle error / limit (100 × (1 − error/limit)). The pooled row and worst error in each noise band determine binding margins. Individual cases share ceilings within their band.

| Scope | Target | Excursion | Normal | Strain | Tail |
|---|---:|---:|---:|---:|---:|''')
o=results['oracle1']
for c in [o['pooled'],*o['cases']]:
    band=0 if 'sigma' not in c else 1+(c['sigma']>=.5)+(c['sigma']>=.8)
    assert c['limits']==limits[band]
    cells=[]
    for val,lim in zip(c['metrics'].values(),c['limits']):
        gap=100*(1-val/lim)
        assert gap>=15 and (band or gap<=24)
        cells.append(f'{val:.7f} / {lim:g} ({gap:.2f}%)')
    out.append('| '+str(c.get('id',''))+' '+c['family']+' | '+' | '.join(cells)+' |')
for lim in limits[1:]:
    group=[c for c in o['cases'] if c['limits']==lim]
    assert all(max(c['metrics'][key] for c in group)>=.76*b for key,b in zip(o['pooled']['metrics'],lim))
out.append('\n| Pooled metric | Original oracle | Original independent | Former limit | Revised oracle | Revised independent | New limit | Headroom |\n|---|---:|---:|---:|---:|---:|---:|---:|')
before=load(a/'repair/original/oracle')['pooled']
old_control=load(a/'repair/original/independent')['pooled']
for i,(key,x) in enumerate(o['pooled']['metrics'].items()):
    lim=limits[0][i]
    out.append(f"| {key} | {before['metrics'][key]:.8f} | {old_control['metrics'][key]:.8f} | {before['limits'][i]} | {x:.8f} | {results['independent']['pooled']['metrics'][key]:.8f} | {lim} | {100*(1-x/lim):.2f}% |")
physics=[x['physics'] for x in o['cases']]
out.append('\n| Physical gate | Oracle worst | Required |\n|---|---:|---:|')
for key,limit in zip(physics[0],['≤1e-9','≤1e-5','≥0.64','≤1.36','≥0.58','≤1.42']):
    worst=(min if key.endswith('min') else max)(p[key] for p in physics)
    out.append(f'| {key} | {worst:.9g} | {limit} |')
out.append('\nBoth fields passed finite and magnitude checks.\n\n## Strong controls\n')
for k in names[-2:]:
    d=results[k]
    out.append('**'+k+'** pooled errors in table order were '+', '.join(f'{x:.8f}' for x in d['pooled']['metrics'].values())+'.\n')
    out.extend(f"- Case {c['id']} missed {', '.join(c['failed']) or 'no limits'}" for c in d['cases'])
    out.append('')
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Tetrahedral elasticity with capsule springs','Closest-triangle projection on moving surfaces','Joint inverse loads across six partial views','Embedded target and element distortion checks'],wrong_controls_failed=len(names)-2,strong_baseline_failed_regimes=multi['strong_competent_baseline'],independent_baseline_failed_regimes=multi['independent'])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
