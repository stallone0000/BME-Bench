"""Verify measured gates and summarize actual runs. Run from the authoring directory."""
from pathlib import Path
import json,hashlib,statistics
from compare import read
import os
os.chdir(Path(__file__).resolve().parent)
def result(key):
    return json.loads(Path(key+'.json').read_text())
def digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(',',':')).encode()).hexdigest()
def table(labels, data):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [labels, ['---']*len(labels),*data])
def numeric(row):
    return [f'{v:.6f}' for v in row]
keys=['Lineage','Active','Resting','Ambient','Split','Boundary']
limits=json.loads(Path('limits.json').read_text())
regimes=['Index dropout','Rapid reversals','Lot contrast','Partial panel','Short islands','Depth and prevalence skew','Pooled']
def head(key):
    return [[100*(1-x/y) for x,y in zip(row,cap)] for row,cap in zip(read(key),limits)]
def binding(key):
    h=head(key)
    return [min(c) for c in zip(*h[:-1])]+h[-1]
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['dev1','dev2','validation1','validation2']
data={k:result(k) for k in controls+runs}
failed=lambda k:[c['name'] for c in data[k]['cases'] if not c['passed']]
failedreg=lambda k:[x for x in failed(k) if x.startswith('R')]
def rows(key):
    return [[name,*numeric(row)] for name,row in zip(regimes,read(key))]
def margins(key):
    return [[name,*[f'{v:.2f}%' for v in row]] for name,row in zip(regimes,head(key))]
for k,r in data.items():
    assert r['counts']['total']==26
    assert r['reward']==float(k in runs)
    if k in runs:
        assert r['counts']['pass']==26
        assert r['elapsed_sec']<150
        assert all(15<=v<=24 for v in binding(k))
        assert all(15<=v<=28 for row in head(k) for v in row)
assert read('dev1')==read('dev2')==read('cal1')
assert read('validation1')==read('validation2')
assert len(failedreg('strong_competent_baseline'))>=4
assert len(failedreg('r0_winner'))==6
assert all(x>y for row, cap in zip(read('r0_winner'),limits) for x,y in zip(row,cap))
assert all(data[k]['reward']==0. for k in controls)
assert failed('standalone_bypass')==['forward_execution_and_immutability']
assert read('standalone_bypass')==read('dev1')
assert result('replayed')['reward']==1.
for k in controls[:3]:
    assert all(c['passed'] for c in data[k]['cases'] if c['family'].startswith(('F1','F2','F3')) or c['name'].startswith('resource'))
longest=max(data[k]['elapsed_sec'] for k in runs)
binding_all=binding('dev1')+binding('validation1')
hr_min, hr_max=min(binding_all),max(binding_all)
rss=max(data[k]['peak_rss_mib'] for k in runs)
report=Path('report.md.in').read_text()
out=[]
for k in runs:
    r=data[k]
    out.append([k,'26/26',r['reward'],r['elapsed_sec'],f"{600/r['elapsed_sec']:.2f}×",r['peak_rss_mib'],digest(read(k))[:16]])
report+='\n'+table(['Oracle run','Passed','Reward','Seconds','600 s / elapsed','Peak MiB','Score SHA-256 prefix'],out)+'\n'
report+=f'''
The two pairs agree exactly on the full-precision regime and pooled arrays. The slowest evaluator run used {longest:.3f} s, giving {600/longest:.2f}× runtime headroom. Peak oracle process RSS was {rss:.2f} MiB. Times come from the verifier's internal wall clock and exclude container startup, solution installation and interpreter imports. The runtime cap is external to the scoring arithmetic.

## Discrimination on the published task

'''
report+=table(['Control','Passed','Reward','Regimes failed','Pooled losses above cap'],[[k,str(data[k]['counts']['pass'])+'/26',data[k]['reward'],len(failedreg(k)) if k!='nop' else 'Skipped','Skipped' if k=='nop' else ', '.join(x[7:] for x in failed(k) if x.startswith('pooled_')) or 'None'] for k in controls])
report+='\n\n'+table(['Control',*keys],[[k,*numeric(read(k)[-1])] for k in controls[:-1]]+[['Pooled ceiling',*limits[-1]]])+'\n'
report+='''
The unchanged winner exceeds all 36 regime ceilings and all six pooled ceilings. The first three controls pass every API, integrity, invariance, scale and resource probe. Their failures are numerical. The bypass has exactly the oracle score array and loses only the forward execution gate. The starter raises its original exception on the API probe. The verifier reports subsequent skips as failed checks.

## All losses and margins

Headroom is 100 × (1 − loss / ceiling). For each axis the binding regime is the one with the least relative headroom. Each pooled cap is stricter than the average of the corresponding six regime caps. Hence winning all regime checks alone does not imply a pooled pass.
'''
report+=f'''
The twelve binding margins per suite span {hr_min:.2f}% through {hr_max:.2f}% across the two seed sets. Two nonbinding checks on the independent validation set exceed 24% slightly, active on the partial panel and split reconstruction on short islands. The largest margin is {max(v for k in runs for row in head(k) for v in row):.2f}%. The thresholds were frozen before that run and were kept unchanged.
'''
for k,label in [('dev1','Development'),('validation1','Fresh validation')]:
    report+=f'\n### {label}\n\n'+table(['Loss',*keys],rows(k))+'\n\n'+table(['Headroom',*keys],margins(k))+'\n'
report+='\n### Regime losses of the two main challengers\n'
for k in controls[:2]:
    report+='\n'+table([k,*keys],rows(k))+'\n'
Path('../A-REPORT.md').write_text(report)
status=json.loads(Path('../round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=len(failedreg(controls[1])),
              r0_winner_failed_regimes=6,r0_archived_reward=1.0,regimes=6,fields_per_regime=72,oracle_rewards={k:data[k]['reward'] for k in runs},
              controls={k:data[k]['reward'] for k in controls},binding_headroom_pct=[round(hr_min,3),round(hr_max,3)],
              max_headroom_pct=round(max(v for k in runs for row in head(k) for v in row),3),
              runtime_headroom=round(600/longest,2),peak_rss_mib=rss,validation_seed=int(Path('fresh_seed').read_text()),
              evidence_dir="r1",report="A-REPORT.md")
status['real_system_mechanisms']+=['split-panel two-lane registration under time-varying orientation errors and sparse index reads','shared unknown reagent lots with gene-specific capture effects']
Path('../A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
