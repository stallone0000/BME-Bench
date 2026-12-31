from pathlib import Path
import json,re
P=[9.04,2.10,20.,.01402,.00918,.760]
C=[1.28,1.22,1.23,.0178,.0125]
names=['Field (mm/s)','Transport (mL/s)','Jet (mm/s)','Shear (Pa)','Oscillation','Continuity (1/s)','Max B(field, jet)','Max B(transport, continuity)','Max B(shear, oscillation)','Max median shear (Pa)','Max median oscillation']
def log(f):
    s=Path(f+'.log').read_text()
    d=[json.loads(x) for x in s.splitlines() if x.startswith('{')]
    return d, {x:float(y) for x,y in re.findall(r'^(seconds|peak|reward) ([.0-9]+)',s,re.M)}
def failed(vals,caps):
    return [i for i,(x,c) in enumerate(zip(vals,caps)) if x>c]
suite=['dev','fresh','blind']
words=['Development','Stress','Blind']
overview=Path('overview.md').read_text()
results=[]
runs=[]
for root in suite:
    a,r1=log(root+'1')
    b,r2=log(root+'2')
    assert len(a)==13 and a==b
    assert all(x['reward']==1 and x['seconds']<=120 and x['peak']<=3*1024**3 for x in [r1,r2])
    results.append(a[-1]['pool']+a[-1]['worst'])
    runs.extend([(root+'1',r1),(root+'2',r2)])
out=[overview,'## Verification results','',
'Both consecutive runs in each suite produced identical floating-point metric records for all 12 regimes, all local gates and the pooled summary. Entries below give error and headroom. Maxima are across regime statistics.','',
'| Metric | Ceiling | Development | Stress | Blind |','|---|---:|---:|---:|---:|']
for i,(n,c) in enumerate(zip(names,P+C)):
    vals=[v[i] for v in results]
    margins=[100*(1-v/c) for v in vals]
    assert all(15<=m<=24 for m in margins)
    out.append('| '+n+' | '+str(c)+' | '+' | '.join(f'{v:.7g} ({m:.2f}%)' for v,m in zip(vals,margins))+' |')
out.extend(['','| Oracle log | Seconds | Timeout multiple | Peak MiB | Reward |','|---|---:|---:|---:|---:|'])
for f,r in runs:
    out.append(f"| {f}.log | {r['seconds']:.3f} | {600/r['seconds']:.2f}× | {r['peak']/2**20:.2f} | {r['reward']} |")
out.extend(['','Every oracle run passed source integrity, output type, shape, finite values, exact exterior zeros and the 3000 mm/s speed ceiling on 96/96 scans. The upper speed bound rejects unphysical phase orders and is a hard invariant. No partial credit is assigned.','',
'## Wrong controls on development','',
'| Control | Reward | Failed pooled axes | Regimes failing ≥1 / ≥2 local checks | Outcome |','|---|---:|---|---|---|'])
for f in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    a,r=log(f)
    assert r['reward']==0.
    if not a:
        assert 'unmodified velocity module' in Path(f+'.log').read_text()
        out.append(f'| {f} | 0.0 | Unscored | Unscored | Rejected at source gate |')
        continue
    pool=failed(a[-1]['pool'],P)
    local=[failed(x['guards'],C) for x in a[:-1]]
    n1=sum(bool(x) for x in local)
    n2=sum(len(x)>=2 for x in local)
    assert n2>=4 and len(pool)>=2
    out.append(f'| {f} | 0.0 | '+', '.join(names[i].split()[0] for i in pool)+f' | {n1} / {n2} | Failed both locks |')
out.extend(['','The exact control arrays are in the corresponding log files. Numerical control scores follow the six pooled metrics in the same order as the table above.',''])
for f in ['decoupled_or_static','strong_competent_baseline']:
    out.append('- '+f+' scored '+', '.join(str(v) for v in log(f)[0][-1]['pool'])+'.')
out.extend(['','### Strong control by regime','','| Regime | Field + jet | Transport + continuity | Shear + oscillation | Median shear | Median oscillation | Violations |','|---|---:|---:|---:|---:|---:|---:|'])
for x,l in zip(a[:-1],local):
    out.append('| '+str(x['regime'])+' | '+' | '.join(f'{v:.7g}'+(' **fail**' if i in l else '') for i,v in enumerate(x['guards']))+' | '+str(len(l))+' |')
out.extend(['','The strong control exceeded the local paired wall ceiling and the separate median oscillation ceiling together in regimes 5, 7, 10 and 11. Its paired and median checks share observations. The independent pooled failures are jet velocity, shear magnitude and oscillation. These controls establish discrimination against the tested implementations. No live frontier model trial was run.',''])
Path('A-REPORT.md').write_text('\n'.join(out))
s=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['4D-flow MRI coordinate conversion and eddy-current correction','dual-encoding phase recovery and spatial deconvolution','no-slip pulsatile velocity reconstruction and incompressibility','section flow, resolved wall shear and oscillation'],wrong_controls_failed=4,strong_baseline_failed_regimes=n1)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
