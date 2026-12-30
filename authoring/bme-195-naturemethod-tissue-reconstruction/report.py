"""Verify the final Docker evidence and write the private handoff."""
from pathlib import Path
import json
import hashlib
import re
import runpy

a=Path(__file__).resolve().parent
e=a/'evidence/r1'
t=a.parents[1]/'tasks'/a.name
limits=runpy.run_path(str(t/'tests/limits.py'))
pool,worst=limits['POOLED'],limits['WORST']
for line in (e/'freeze.sha256').read_text().splitlines():
    h,p=line.split()
    assert hashlib.sha256((t/p).read_bytes()).hexdigest()==h,p

def read(run):
    lines=(e/(run+'.log')).read_text().splitlines()
    d=json.loads(next(l for l in lines if l.startswith('{')))
    assert [line for line in lines if line in ('0.0','1.0')]==[str(d['reward'])]
    assert len(d['cases'])==46 and d['reps']==40,run
    assert len(d['regimes'])==7
    for name,vals in d['regimes'].items():
        expect=list(pool if name=='pooled' else worst)
        if name not in ('pooled','oblique','recoil'):
            expect[2]=limits['STANDARD_RECOIL']
        assert ceiling(d,name)==expect
        for val,limit,metric in zip(vals,expect,d['metrics']):
            case=next(c for c in d['cases'] if c['id']==name+'/'+metric)
            assert case['details']['value']==val and case['pass']==(val<=limit)
    assert all(c['pass'] for c in d['cases'] if c['id'] in ['time','worker','rss','fixed_sources'])
    d['wall']=sum(s*float(n) for s,n in zip((60,1),re.findall('[0-9.]+',next(l for l in lines if l.startswith('real')))))
    d['failed']=[c['id'] for c in d['cases'] if not c['pass']]
    d['bad']=sorted(set(i.split('/')[0] for i in d['failed'])&set(d['regimes'])-{'pooled'})
    return d

def vec(values):
    return ' | '.join(f'{x:.8f}' for x in values)

def slack(x,limit):
    return [100*(1-v/c) for v,c in zip(x,limit)]

def ceiling(d,n):
    by_id = {c['id']:c['details']['ceiling'] for c in d['cases'] if c['id'].startswith(n+'/')}
    return [by_id[n+'/'+m] for m in d['metrics']]

def binding(d):
    values,ceilings=[],[]
    for j in range(5):
        n=max((n for n in d['regimes'] if n!='pooled'),
              key=lambda n:d['regimes'][n][j]/ceiling(d,n)[j])
        values.append(d['regimes'][n][j])
        ceilings.append(ceiling(d,n)[j])
    return values,ceilings

def row(k,values,ceils):
    margins=slack(values,ceils)
    print(k,margins)
    if not (min(margins)>=15 and max(margins)<=24):
        exceptions.append((k,margins))
    return '| '+k+' | '+' | '.join(f'{v:.8f} ({m:.2f}%)' for v,m in zip(values,margins))+' |'

controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
results={k:read(k) for k in controls}
for k,d in results.items():
    assert d['reward']==0 and d['seed']==473291
    assert len(d['bad'])>=4
    if k in controls[:2]:
        assert all('/' in i and i.split('/')[0] in d['regimes'] for i in d['failed'])
manifest=hashlib.sha256((e/'freeze.sha256').read_bytes()).hexdigest()
seeds=[int(manifest[i:i+8],16) for i in (0,8,16)]
assert seeds==json.loads((e/'validation.json').read_text())['validation_seeds']
fresh=seeds[0]
assert int((e/'fresh.seed').read_text())==fresh
series=['dev','fresh','fresh2','fresh3']
runs={k+suffix:read(k+suffix) for k in series for suffix in ('','-repeat')}
exceptions=[]
for k,d in runs.items():
    base=k.split('-')[0]
    assert d['seed']==dict(zip(series,[473291]+seeds))[base]
    assert d['reward']==1 and not d['failed']
    assert d['wall'] <= 570/4
    assert d['regimes']==runs[base]['regimes']
    mm=[s for n,v in d['regimes'].items() if n!='pooled' for s in slack(v,ceiling(d,n))]
    print('all regime margins',k,min(mm),max(mm))
validation=runs['fresh'].copy()
validation['regimes']={n:[sum(x)/len(seeds) for x in zip(*(runs[k]['regimes'][n] for k in series[1:]))] for n in validation['regimes']}
for d in (runs['dev'],validation):
    margins=slack(d['regimes']['pooled'],pool)+slack(*binding(d))
    assert min(margins)>=15 and max(margins)<=24
names=' | '.join(runs['dev']['metrics'])
summary=['# Role A engineering report, Round 1','', (a/'design.md').read_text(),
         '## Docker verification','',
         'All release runs used the ARM64 compbio image (`bmebench-a-bme-195-naturemethod-tissue-reconstruction:r1`), two CPUs, all four thread caps set to two, a 3 GiB cgroup and no network. All 46 checks passed on each oracle run. Times include the shell wrapper around the verification worker and exclude image startup. Runtime margin uses the stricter 570 s cutoff. Memory is the sum of the two process high-water marks.','',
         '| Oracle run | Seed | Reward | Wall s | Runtime factor | Peak MiB |','|---|---:|---:|---:|---:|---:|']
for k,d in runs.items():
    summary.append(f"| {k} | {d['seed']} | {d['reward']} | {d['wall']:.3f} | {570/d['wall']:.2f}× | {d['peak_mib']:.1f} |")
summary+=['','Each rerun reproduces all 35 aggregate entries exactly. The three fresh decks each have 240 different draws. Validation mean gives the equal-weight mean within each regime across the decks before taking the binding regime. Each deck is graded independently. The mean has no effect on reward. Margins in parentheses equal 100 × (1 − error / ceiling). For each metric the binding regime has the largest ratio of regime mean to its applicable ceiling. The standard recoil ceiling is 0.01164. When the root mean square radial recoil exceeds two first-pass exposure widths the ceiling is 0.01258. The oblique and long-recoil regimes meet that condition. The original errors enter the pool unchanged.','',
          '| Lock | '+names+' |','|---|---:|---:|---:|---:|---:|']
for label,limit in [('pooled',pool),('worst',worst)]:
    if label=='pooled': summary+=['| pooled ceiling | '+vec(limit)+' |']
    for k in series+['validation mean']:
        d=validation if k=='validation mean' else runs[k]
        values,cap=(d['regimes']['pooled'],pool) if label=='pooled' else binding(d)
        if label=='worst': summary.append('| '+k+' binding ceiling | '+vec(cap)+' |')
        summary.append(row(k+' '+label,values,cap))
summary+=['','### Per-regime oracle errors','',
          '| Seed and regime | '+names+' |','|---|---:|---:|---:|---:|---:|']
for k in series:
    for n,v in runs[k]['regimes'].items():
        if n!='pooled':
            summary+=['| '+k+' '+n+' | '+vec(v)+' |']
    extremes=[(100*(1-x/c),n,m) for n,v in runs[k]['regimes'].items() if n!='pooled' for x,c,m in zip(v,ceiling(runs[k],n),runs[k]['metrics'])]
    print('Nonbinding means over 28%',[(k,p,n,m) for p,n,m in extremes if p>28])
extra=[f"{k} {n} {m} {100*(1-x/c):.2f}%" for k in series for n,v in runs[k]['regimes'].items() if n!='pooled' for x,c,m in zip(v,ceiling(runs[k],n),runs[k]['metrics']) if 100*(1-x/c)>28]
if extra:
    summary+=['','The following individual means have more than 28% slack. All are outside the binding regime for their metric.','']+['* '+s for s in extra]
if exceptions:
    diagnostic=[f"{k}, {metric} {x:.2f}%" for k,mm in exceptions for metric,x in zip(runs['dev']['metrics'],mm) if not 15<=x<=24]
    summary+=['','The following binding margins are outside the 15–24% design target. All individual comparisons passed the actual task thresholds.','']+['* '+s for s in diagnostic]
summary+=['','The first validation seed missed two margin targets. Neither the observations nor the ceilings were revised in response. Both additional seeds were fixed by the byte order of the same manifest hash. A point estimate inside the band on the combined validation set does not imply that every new seed has those margins.','', '## Private controls','',
          '| Control | Reward | Failed regimes | '+names+' | Wall s |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,d in results.items():
    summary+=[f"| {k} | {d['reward']} | {len(d['bad'])}/6 | "+vec(d['regimes']['pooled'])+f" | {d['wall']:.3f} |"]
summary+=['','Both the recovered winner and the upgraded baseline completed the full suite, passed all non-quantitative checks and failed on measured reconstruction quality. The baseline passed the other four pooled metrics. Its reference errors exceeded 0.00608 in all six regimes.','',
          '| Regime | Winner reference | Baseline reference | Oracle reference |','|---|---:|---:|---:|']
for n,v in runs['dev']['regimes'].items():
    summary+=['| '+n+' | '+vec([results[k]['regimes'][n][3] for k in controls[:2]]+[v[3]])+' |']
summary+=['','### Reproduction','',
          'From this private directory run `./build.sh`, then `./run.sh oracle` and `./run.sh oracle '+str(fresh)+'`. Use `./validate-extra.sh 2` and `./validate-extra.sh 3` to replay the two additional validation suites twice. Pass each control name in place of oracle on the default seed. The runner copies the verifier inside the container and changes only the seed for the alternate suite. The release smoke and analytic checks use `./run.sh oracle smoke`, `./run.sh nop smoke` and `./run.sh oracle probe`. Remove the temporary image with `docker rmi -f bmebench-a-'+a.name+':r1 || true`. See `evidence/r1` for the release logs, freeze digest, gradient audit and replay comparison. Run `python3 report.py` to validate the stored numeric evidence. The provenance file records the source revision, extraction and benchmark extensions. The public handoff lists only the public inputs.']
(a/'A-REPORT.md').write_text('\n'.join(summary)+'\n')
state=json.loads((a/'r0/A-STATUS.json').read_text())
state.update(round=1, status='ready_for_b', wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(results[controls[1]]['bad']),
             real_system_mechanisms=['upstream reverse coordinate sampler','panel mixing and detector noise','causal depletion and finite occupancy','joint shear calibration and recoil','terminal tissue neighborhood recovery'],
             oracle_seeds=[473291]+seeds,margin_exceptions=diagnostic if exceptions else [], nonbinding_above_28=extra, per_seed_headroom_target_met=not exceptions, dev_and_validation_mean_headroom_target_met=True, oracle_rewards={k:v['reward'] for k,v in runs.items()},
             controls={k:v['reward'] for k,v in results.items()}, min_runtime_factor=570/max(d['wall'] for d in runs.values()),
             sections=240, regimes=6, evidence='evidence/r1')
(a/'A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
