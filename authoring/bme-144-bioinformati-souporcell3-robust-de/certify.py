"""Verify frozen artifacts and emit tables directly from raw run records."""
import json, subprocess
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
base=a/'r1-results'
subprocess.run(['sha256sum','-c',str(base/'frozen.sha256')],cwd=t,check=True,stdout=subprocess.DEVNULL)
source=(t/'tests/verify.py').read_text()
defs={}
exec(source[source.index('AXES ='):source.index('TOTAL_TIME_LIMIT_SEC')],defs)
axes=defs['AXES']
limits={**defs['REGIME_CAPS'],'pooled':tuple(defs['POOLED_CAPS'].values())}
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['dev','dev-repeat','validation','validation-repeat']
rows={}
def scores(r):
    return [{k:x for k,x in c["metrics"].items() if not k.endswith('_sec')}
            for c in r["cases"] if 'ari' in c.get('metrics',{})]
old=Path(a.parents[1]/'synth/harbor-jobs/bme-sol-bme-144-bioinformati-sou-r0-a1-1798594581/bme-144-bioinformati-souporcell3__wCWey2H/verifier')
orig=json.loads((old/'results.json').read_text())
replay=json.loads((a/'r0/rerun/results.json').read_text())
assert scores(orig)==scores(replay) and len(scores(orig))==12
assert float((a/'r0/rerun/reward.txt').read_text())==1
for name in oracles+controls:
    case=base/name
    doc=json.loads((case/'results.json').read_text())
    assert doc['summary']['experiments_completed']==len(scores(doc))==18
    assert doc['families']['integrity_and_isolation']['fail']==0
    assert all(c['pass'] for c in doc['cases'] if c['name']=='resource_and_workspace_budget')
    reward=float((case/'reward.txt').read_text())
    assert reward==float(name in oracles)
    for p in (t/'tests').iterdir():
        data=p.read_bytes()
        if name.startswith('validation') and p.name=='hidden_suite.py':
            data+=b'\nfor config in EXPERIMENTS:\n    config["seed"] += 73000\n'
        assert data==(case/'tests'/p.name).read_bytes()
    subprocess.run(['sha256sum','-c',str(case/'digests')],check=True,stdout=subprocess.DEVNULL)
    rows[name]=doc
for group in ['dev','validation']:
    assert scores(rows[group])==scores(rows[group+'-repeat'])
def failed(r):
    return [c for c in r['cases'] if c['name']=='regime_caps' and not c['pass']]
assert scores(rows['standalone_bypass'])==scores(rows['nop'])
assert len(failed(rows['strong_competent_baseline']))>=4
assert all(len(failed(rows[x]))==6 for x in controls)
def fmt(values):
    return ' | '.join(f'{x:.5f}' for x in values)
report=[]
out=report.append
out('## Results from the frozen runs\n')
out('| Run | Reward | Checks passed | Failed regimes | Time (s) | Peak MiB | Dosage | Singlet | Escape | Doublet | Pair |')
out('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for name,r in rows.items():
    s=r['summary']
    out(f"| `{name}` | {int(name in oracles)}.0 | {r['counts']['pass']}/34 | {len(failed(r))} | {s['total_elapsed_sec']:.3f} | {s['peak_combined_mib']:.2f} | {fmt(s['pooled'].values())} |")
out('')
all_margins=[]
for name in ['dev','validation']:
    s=rows[name]['summary']
    out(f'### {name.capitalize()} errors and margins\n')
    out('| Regime | Dosage | Singlet | Escape | Doublet | Pair |')
    out('|---|---:|---:|---:|---:|---:|')
    for family,v in [*s['regimes'].items(),('pooled',s['pooled'])]:
        values=[v[k] for k in axes]
        margins=[100*(1-x/y) for x,y in zip(values,limits[family])]
        all_margins.extend(margins)
        out('| '+family+' | '+' | '.join(f'{x:.5f} ({y:.2f}%)' for x,y in zip(values,margins))+' |')
    out('')
worst=max(rows[n]['summary']['total_elapsed_sec'] for n in oracles)
assert worst<=150
floors={n: [min(c[key] for c in scores(rows[n])) for key in ('min_donor_recall','ari')] for n in ('dev','validation')}
for name,(recall,ari) in floors.items():
    assert recall>=.98 and ari>=.98
    out(f'Minimum discovery recall and ARI on {name} were {recall:.6f} and {ari:.6f} (margins {100*(1-.80/recall):.2f}% and {100*(1-.83/ari):.2f}%).')
out('')
out(f'The slowest oracle ran in {worst:.3f} s, giving {600/worst:.2f}× runtime headroom. Error margins ranged from {min(all_margins):.2f}% to {max(all_margins):.2f}% across the two suites.\n')
out('### Upgraded baseline failures\n')
for c in failed(rows['strong_competent_baseline']):
    out(f"- {c['family']} — {c['detail'].replace('; ', ', ')}")
out('')
out('### Singlet RMS over successive lanes\n')
out('| Run | Lane 1 | Lane 2 | Lane 3 | Lane 4 |')
out('|---|---:|---:|---:|---:|')
for n in ['r0_winner','dev']:
    trials=scores(rows[n])
    out(f"| {n} | "+fmt([sum(c['lanes'][i]['singlet_rms'] for c in trials)/18 for i in range(4)])+" |")
out('')
print(report[-12:])
print(min(all_margins),max(all_margins),600/worst)
assert min(all_margins)>=15 and max(all_margins)<=24
(a/'A-REPORT.md').write_text((a/'report-intro.md').read_text()+'\n'+'\n'.join(report)+'\n')
status=json.loads((a/'r0/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',wrong_controls_failed=len(controls),
              strong_baseline_failed_regimes=len(failed(rows[controls[1]])),
              strong_baseline_multi_axis_regimes=sum(';' in c['detail'] for c in failed(rows[controls[1]])),
              reward={k:float(k in oracles) for k in rows}, oracle_min_runtime_headroom=round(600/worst,3),
              continuous_error_headroom_pct=[round(min(all_margins),3),round(max(all_margins),3)],
              dev_and_validation_repeats_exact=True, experiments_per_suite=18,
              regime_count=6,lanes_per_experiment=4,manifest='r1-results/frozen.sha256')
status['real_system_mechanisms'][-1:]=['Sequential overlapping capture panels and irreversible singlet evidence transfer','Cell-state-specific allele expression with asymmetric doublets, ambient RNA and repeat reads','Diploid posterior inference and droplet calibration under sampling uncertainty']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
