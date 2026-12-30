"""Rebuild the private repair report from Docker receipts, checking the handoff gates."""
import json,re
from pathlib import Path

base=Path(__file__).resolve().parent
logs=base/'repair'
def read(name):
    s=(logs/(name+'.log')).read_text()
    data=json.JSONDecoder().raw_decode(s[s.index('{\n'):])[0]
    data['reward']=float(re.search(r'^reward (.+)$',s,re.M)[1])
    peak=re.search(r'^peak_bytes (.+)$',s,re.M)
    if peak:
        data['peak']=int(peak[1])
        assert data['peak']<=3*1024**3 and 'status 0' in s
    assert len(data['cases'])==78
    return data

def failed(d):
    return {k:[c['axis'] for c in d['cases'] if c['family']==k and not c['pass']] for k in d['families']}

def margin(c):
    return 100*(1-c['value']/c['limit'])

intro=(logs/'prior/A-REPORT.md').read_text().split('The 12 fixed regimes')[0]
intro=intro.replace('Round 0 engineering report','Role A repair verification').replace('the supplied preprint versus the final article','the 2025 publisher edition, hashes and source mapping')
lines=[intro.strip(),"""
## Repair and calibration

The private seed and symlinks now resolve to the 31-page published edition and its complete text. The public contract states the outer 600 s timeout and the 580 s monotonic deadline that begins before staging and panel generation. Worker checks occur about every 50 ms. The sampled worker memory watermark can miss a final spike. Each Docker run also enforces a 3 GiB cgroup limit with swap disabled.

The current generator has 12 regimes with six chromosomes each, 2–160 rows and 2–6 siblings. The first replay of the original limits passed all gates on seed 831071 and an additional seed 831072. On 831072 the single regime had only 13.01% Event and 5.33% Rate margin. Both seeds therefore serve as calibration data. The revised limits tighten four pooled and four local bounds, retain pooled Event and Crossover, and allow more local variation in Event and Rate. Only the constants in metrics.py differ from the B freeze. No change to the oracle, generator, observations, gate definitions, worker or timing. The previous Harbor receipts cover the earlier limits.

An interim check on 831073–831075 (18 chromosomes per regime, receipts in interim/) returned 30.29% pooled Inheritance margin at 0.00175. Tightening that bound to 0.00167 gives 26.95% on those measurements. A second check on 831076–831077 (12 chromosomes per regime, receipts in second/) gave 14.12% pooled False discovery margin at 0.152. The final 0.155 bound yields 15.78% on the same losses. All five of those seeds are calibration data. For an independent check of the final limits, the holdout combines three new seeds 831078–831080 with the same six replicate designs per seed. It sums counts over 18 chromosomes per regime before division. It tests aggregate stability and does not certify each seed separately. The private run.sh changes only temporary container copies for extra suites. All receipts are under repair/, with the original calibration logs in prior/.

## Oracle results

Each margin is 100 × (1 − loss / limit). The worst local loss is the maximum over the twelve regimes. All 78 loss values must repeat exactly. Each chromosome must pass source protection, operator tracing, read-only input, shape, bounds, normalization, exact sentinel, zero start and interval feasibility checks. Each regime must have positive calls.

| Suite | Axis | Pooled | Limit | Margin | Worst regime | Loss | Limit | Margin |
|---|---|---:|---:|---:|---|---:|---:|---:|"""]
runs=[]
for label,prefix in [('Dev','oracle'),('Calibration','oracle_fresh'),('Holdout','oracle_holdout')]:
    x,y=[read(prefix+str(i)) for i in [1,2]]
    assert x['cases']==y['cases'] and x['reward']==y['reward']==1
    assert x['counts']['pass']==78 and min(map(margin,x['cases']))>=15
    runs.extend([(label+' '+str(i),d) for i,d in enumerate((x,y),1)])
    for c in x['cases'][-6:]:
        w=max((v for v in x['cases'][:-6] if v['axis']==c['axis']),key=lambda v:v['value'])
        lines.append(f"|{label}|{c['axis']}|{c['value']:.10g}|{c['limit']}|{margin(c):.2f}%|{w['family']}|{w['value']:.10g}|{w['limit']}|{margin(w):.2f}%|")
    if prefix!='oracle_holdout':
        assert x['families']==read('prior/'+prefix+'1')['families']
lines.extend(['','| Run | Gates passed | Reward | Grader seconds | Worker peak KiB | Container peak bytes |','|---|---:|---:|---:|---:|---:|'])
for name,d in runs:
    assert d['seconds']<=120
    lines.append(f"|{name}|78/78|1.0|{d['seconds']:.3f}|{d['sampled_peak_kib']}|{d['peak']}|")
lines.extend(['','The pooled ceiling is the tighter constraint on Rate in development. Its worst local margin is 29.39% there and 15.78% on the additional calibration seed. On the aggregate holdout the pooled constraints bind more tightly than the worst local losses on all six axes. Four pooled holdout margins and five pooled development margins lie in the 15–24% range. Each pooled margin stays below 28%.',
    f"The longest recorded grader interval was {max(d['seconds'] for _,d in runs):.3f} s, giving {580/max(d['seconds'] for _,d in runs):.1f}× headroom against the worker deadline. The Docker memory limit covers the entire process group."])
lines.extend(['','## Negative controls','','| Control | Passed | Failed | Reward | Pooled failures or staging rejection | Regimes failing ≥2 axes |','|---|---:|---:|---:|---|---:|'])
for name in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline'):
    d=read(name)
    assert d['reward']==0
    assert [c["limit"] for c in d["cases"]]==[c["limit"] for c in runs[0][1]["cases"]]
    failures=failed(d)
    n=sum(len(v)>=2 for k,v in failures.items() if k!='pooled')
    if name=='strong_competent_baseline':
        assert n>=4 and len(failures['pooled'])>=2
    reason=d.get('error',', '.join(failures['pooled']))
    count='—' if 'error' in d else str(n)
    lines.append(f"|{name}|{d['counts']['pass']}|{d['counts']['fail']}|0.0|{reason}|{count}|")
lines += ['','The starter and standalone control both leave the two required extensions absent. The latter runs an independent trio estimator outside the installed path. Neither reaches numerical grading. The decoupled solver smooths markers before scoring repeats by trio. The strong solver integrates both assays, dropout, descendant transmission, event priors and shared orientation and bias. Its four-state smoother treats sibling trajectories separately. It loses joint information about shared phase reversals.','',
          '| Scope | Strong inheritance | Strong crossover | Failed axes |','|---|---:|---:|---|']
for k,v in d['families'].items():
    lines.append(f"|{k}|{v['Inheritance']:.10g}|{v['Crossover']:.10g}|{', '.join(failures[k]) or 'None'}|")
dev=runs[0][1]['cases']
for _,run in runs:
    assert [c['limit'] for c in run['cases']]==[c['limit'] for c in dev]
    assert max(map(margin,run['cases'][-6:]))<=28
    assert sum(15<=margin(c)<=24 for c in run['cases'][-6:])>=3
for folder in ('interim','second'):
    x,y=[read(f'{folder}/oracle_holdout{i}') for i in (1,2)]
    assert x['cases']==y['cases']
    assert min(1-c['value']/r['limit'] for c,r in zip(x['cases'],dev))>=.15
joint=read('b_joint')['cases']
strong=read('b_strong')['cases']
for other in (joint,strong):
    assert [(c['family'],c['axis']) for c in other]==[(c['family'],c['axis']) for c in dev]
assert all(c['value']<=r['limit'] for c,r in zip(joint,dev))
delta=max(abs(c['value']-r['value']) for c,r in zip(joint,dev))
count=sum(c['value']<=r['limit'] for c,r in zip(strong,dev))
lines.extend(['','## Independent implementation check','',
    f'Role B’s joint and strong implementations were also replayed in Docker at the interim limits. Reapplying the final ceilings to the saved unrounded losses gave 78/78 for the independent joint solver and {count}/78 for the strong approximation. Maximum absolute joint loss difference from the native oracle was {delta:.3g}. These checks are separate from the four Role A controls.'])
lines.extend(['','## Reproduction','',
'Build the environment with Docker using the tag bmebench-a-'+base.name+':dev. Run ./run.sh once per control and for oracle1, oracle2, oracle_fresh1, oracle_fresh2, oracle_holdout1 and oracle_holdout2. The runner uses two CPUs, no GPU, no network and automatic container removal. The holdout repeats the six replicate designs for each new seed. Check repair/verifier.sha256 from the repository root. Run python3 audit.py and python3 report.py here. Remove the dev image after verification. The published paper and all control data remain private. No frontier agent trial was performed.'])
(base/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((logs/'prior/A-STATUS.json').read_text())
status.update(status='ready_for_b',strong_baseline_failed_regimes=n,
              minimum_margin_percent=round(min(margin(c) for _,run in runs for c in run['cases']),5),
              docker_oracle_runs=len(runs))
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
