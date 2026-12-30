from read1 import a,read,margins
from pathlib import Path
import json,hashlib
t=a.parents[1]/'tasks'/a.name
for line in (a/'freeze1.sha256').read_text().splitlines():
    digest,name=line.split()
    assert digest==hashlib.sha256((t/name).read_bytes()).hexdigest()
for line in (a/'a-controls/r0_winner/SHA256SUMS').read_text().splitlines():
    digest,name=line.split()
    assert digest==hashlib.sha256((a/'a-controls/r0_winner'/name).read_bytes()).hexdigest()
record=next((a.parents[1]/'synth/harbor-jobs').glob('bme-sol-bme-231-naturecomput-a-c-r0-a1-1798631417/*__dvya3Ng/verifier/results.json'))
archived=read('archived')
assert archived['reward']==1 and archived['counts']['pass']==91
for k in ('conditions','pooled'):
    assert archived['metrics'][k]==json.loads(record.read_text())['metrics'][k]
names=['dev','repeat','fresh84589317','fresh36739541']
controls=['r0_winner','r0_reconnected','strong_competent_baseline','spatial_l2','decoupled_or_static','standalone_bypass','nop']
runs={n:read(n) for n in names+controls}
def measured(r):
    return {k:v for k,v in r['metrics'].items() if k!='timing'}
assert measured(runs['dev'])==measured(runs['repeat'])
regimes=['rest','adaptation','inhibitory','fast_excitation']
def failed(r):
    return [k for k in regimes if r['families'].get(k,{}).get('fail',0)>0]
assert all(runs[n]['reward']==0 for n in controls)
for n in ['strong_competent_baseline','r0_reconnected','r0_winner']:
    r=runs[n]
    assert len(failed(r))==4 and r['families']['pooled']['fail']>0
    assert next(c['passed'] for c in r['cases'] if c['id']=='main_contract_valid')
    if n!='r0_winner':
        assert r['families']['F0_main_contract_physics']['fail']==0
r=runs['standalone_bypass']
assert r['families']['F0_antibypass']['fail']>0
doc=[(a/'intro1.md').read_text().strip(),'','## Docker results','',
     '| Run | Reward | Passed | Verifier seconds | Main worker seconds | Combined peak MiB | Regimes missing a ceiling |',
     '|---|---:|---:|---:|---:|---:|---:|']
for n,r in [('archived winner on Round 0',archived),*runs.items()]:
    timing=r['metrics']['timing']
    count=r['counts']
    f=str(len(failed(r))) if 'pooled' in r['metrics'] and r is not archived else '—'
    doc.append(f"| {n} | {r['reward']} | {count['pass']}/{count['total']} | {r['time']:.3f} | {timing['wall_sec']:.3f} | {timing['total_rss_mib']} | {f} |")
doc+=['','A dash denotes an archived protocol or rejection before numerical scoring. The unchanged winner completed the new main worker and failed all 25 accuracy ceilings as well as reconstruction. The strong two-stage baseline passed every structural check and failed 17 of 20 individual regime ceilings and all five pooled ceilings.','','### Pooled losses','','| Run | Decay | Adaptation | Tonic | Population | Evoked |','|---|---:|---:|---:|---:|---:|']
for n,r in runs.items():
    if 'pooled' in r['metrics']:
        doc.append('| '+n+' | '+' | '.join(f'{v:.6f}' for v in r['metrics']['pooled'].values())+' |')
doc+=['','### Every continuous ceiling','','Entries give the observed loss and headroom percentage computed as 100 × (1 − observed / ceiling) before rounding. The repeat matched all 25 development values exactly.','','| Draw and regime | Decay | Adaptation | Tonic | Population | Evoked |','|---|---:|---:|---:|---:|---:|']
values=[]
for n in names:
    r=runs[n]
    assert r['reward']==1 and r['counts']['pass']==38
    for k,vs in margins(r).items():
        values.extend(vs.values())
        if n!='repeat':
            doc.append('| '+n+' · '+k+' | '+' | '.join(f"{r['metrics'][k][key]:.6f} ({v:.2f}%)" for key,v in vs.items())+' |')
assert len(values)==100 and min(values)>=15 and max(values)<=24
slow=max(runs[n]['time'] for n in names)
worker=max(runs[n]['metrics']['timing']['wall_sec'] for n in names)
assert slow<=150 and worker<=135
doc+=['',f'Observed headroom spans {min(values):.2f}% to {max(values):.2f}%. The slowest complete oracle verification had {600/slow:.2f}× headroom. The slowest main worker had {540/worker:.2f}× headroom.','','Build the stated image from the environment directory. Run archived1.sh for the archived replay and run1.sh with the Round 1 run names as arguments. Run summary1.py to verify the logs, the recorded winning metrics and the frozen task digests, then audit.py for the solver-facing checks.']
(a/'A-REPORT.md').write_text('\n'.join(doc)+'\n')
status=json.loads((a/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),
              strong_baseline_failed_regimes=4,oracle_runs=len(names),dev_seed=18941,
              validation_seeds=[84589317,36739541],oracle_deterministic=True,
              headroom_percent=[round(min(values),4),round(max(values),4)],
              verifier_headroom=round(600/slow,3),worker_headroom=round(540/worker,3),
              control_rewards={n:runs[n]['reward'] for n in controls},
              archived_winner_reward=archived['reward'],evidence='r1-logs/')
status['real_system_mechanisms']+=['Conserved synaptic release, clearance and refilling across epochs','Paired source leakage, latent sensitivity and detector drift']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(doc[-3])
