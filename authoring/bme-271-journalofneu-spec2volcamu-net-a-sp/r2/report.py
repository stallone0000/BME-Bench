from margins import *
from validate import binding_limits, combined, validate, summary, labels, seeds
validate()
import hashlib, subprocess
subprocess.run(['sha256sum','-c',str(a/'r2/locked.sha256')],cwd=t,check=True)
devseed=75239881
seed=int((a/'r2/validation.seed').read_text())
for p in (t/'tests').iterdir():
    assert (a/'r2/validation'/p.name).read_text()==p.read_text().replace('base_seed: int = '+str(devseed),'base_seed: int = '+str(seed))
base=read('archive')
assert base['metrics']==json.loads((a/'r2/harbor-original.json').read_text())['metrics'] and base['reward']==1
def final(name):
    p=a/'r2-runs'/('final_'+name)
    r=read('final_'+name)
    assert float((p/'reward.txt').read_text())==r['reward']
    assert not any(k in r['families'] for k in ['grader_wrapper','grader_internal'])
    assert r['elapsed_sec'] < (1200 if name=='r1_winner' else 600)
    return r
runs={k:final(k) for k in ['dev1','dev2','fresh1','fresh2','b1','c1','d1']}
for k,d in runs.items():
    assert d['reward']==1 and d['counts']['pass']==37 and d['elapsed_sec']<150
    assert d['metrics']==runs[k[:-1]+'1']['metrics']
    assert len(d['metrics']['regimes'])==4
    for c in d['cases']:
        if 'limit' in c.get('extra',{}):
            m=c['name'].split('_')[-1]
            assert c['extra']['limit']==(pooled if c['family']=='pooled_sla' else regime)[m]
    assert 15 <= margin(d['memory_mib']['total_mib'],2016) <= 24
dev,fresh=runs['dev1'],binding_limits(runs)
mean_panel=combined(runs)
assert dev['metrics']==read('dev1')['metrics']
margins=[v[-1] for d in [dev,fresh] for v in bindings(d)]
print('binding',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
nonbinding=[margin(v,regime[m]) for d in (dev,fresh) for r in d['metrics']['regimes'].values() for m,v in r.items()]
print('regime margins',min(nonbinding),max(nonbinding))
assert min(nonbinding)>=15 and max(nonbinding)<=28
maxsec=max(d['elapsed_sec'] for d in runs.values())
mem=max(d['memory_mib']['total_mib'] for d in runs.values())
controls={}
for name in ['r1_winner','strong_competent_baseline','fixed_recorder','decoupled_or_static','standalone_bypass','nop']:
    d=final(name)
    assert d['reward']==0
    if name not in ('standalone_bypass','nop'):
        assert d['counts']['total']==37
        assert all(c['passed'] for c in d['cases'] if 'limit' not in c.get('extra',{}))
        failed=sum(any(x>regime[m] for m,x in row.items()) for row in d['metrics']['regimes'].values())
        assert failed==4
    else:
        failed=None
    controls[name]={'reward':d['reward'],'numeric_failures':failed,'elapsed_sec':d['elapsed_sec']}
assert final('strong_competent_baseline')['metrics']['pooled']['source']==dev['metrics']['pooled']['source']
def fmt(x):return ' | '.join(f'{x[m]:.6f}' for m in metrics) if x else ' | '.join(['—']*5)
out=[(a/'r2/intro.md').read_text()]
out.insert(0,f"""# Role A hardening report · Round 2

**Ready for Role B.** The replayed winner went from 1.0 to 0.0 with all four regime output checks, interface checks and resource checks passing. All six private controls scored 0.0. The oracle passed all 37 checks in seven runs. The ten binding margins on development and on the worst observed validation errors span {min(margins):.2f}%–{max(margins):.2f}%. The slowest oracle verification took {maxsec:.3f} s, giving {600/maxsec:.2f}× headroom.
""")
out[1]=out[1].split('\n',1)[1]
out.append(f"""The first final holdout seed was {seed}. The development panel and first final holdout each ran twice with identical regime and pooled errors. For each limit, the binding validation error is the largest observed across the four fresh panels. The pooled column uses the largest single-panel pooled mean. The regime check uses the largest of 16 regime means. These are the errors that determine whether all four panels pass. Three validation seeds ran once apiece. Headroom is 100 × (1 − error / limit) computed on the pooled mean and the largest regime mean per axis. For each named regime and metric, the margins on development and the hardest panel for that check range from {min(nonbinding):.2f}% to {max(nonbinding):.2f}%.

| Run | Checks | Seconds | Runtime factor | Peak sum MiB |
|---|---:|---:|---:|---:|""")
for k,d in runs.items():
    out.append(f"| {k} | 37/37 | {d['elapsed_sec']:.3f} | {600/d['elapsed_sec']:.2f}× | {d['memory_mib']['total_mib']:.2f} |")
out += ['','| Metric | Scope | Limit | Dev | Margin | Fresh maximum | Margin |','|---|---|---:|---:|---:|---:|---:|']
for (scope,m,x,l,h),(_,_,y,_,j) in zip(bindings(dev),bindings(fresh)):
    out.append(f'| {m} | {scope} | {l:g} | {x:.6f} | {h:.2f}% | {y:.6f} | {j:.2f}% |')
out+=['','| Panel | Regime | Source | Volume | Structure | Active | Quiet |','|---|---|---:|---:|---:|---:|---:|']
for name,d in [('Dev',dev),('Fresh maximum',fresh),('Fresh mean',mean_panel)]:
    for r,row in d['metrics']['regimes'].items():
        out.append(f'| {name} | {r} | {fmt(row)} |')
out+=['','For comparison, the pooled mean across 432 validation subjects is '+fmt(mean_panel['metrics']['pooled']).replace(' | ', ', ')+'. The mean rows show the same average by regime.']
out+=summary(runs)
winner=final('r1_winner')
diagnostic = ("The repeat also finished within the 600 s budget." if winner['elapsed_sec']<=600 else "The repeat exceeded the 600 s budget. It establishes numerical rejection even when given extra time.")
out+=['',(a/'r2/controls.md').read_text(),f"""The first final winner replay on the shared host hit the outer 600 s watchdog, exited 124 and produced no grade. It is excluded. A clean repeat under r2/diagnostic.sh allowed 1200 s for that control only, with identical model, image, test files, seed, CPU quota and thread limits. {diagnostic} All oracle runs and other final controls used the 600 s watchdog. The task remains at 600 s.""",'','| Control | Checks passed | Seconds | Failed regimes | Pooled source | Volume | Structure | Active | Quiet |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,c in controls.items():
    d=final(name)
    out.append(f"""| {name} | {d['counts']['pass']}/{d['counts']['total']} | {d['elapsed_sec']:.3f} | {c['numeric_failures'] or 'probe failure'} | {fmt(d['metrics']['pooled'])} |""")
out+=['','| Control | Regime | Failed numerical limits |','|---|---|---|']
for name in ('r1_winner','strong_competent_baseline'):
    for r,row in final(name)['metrics']['regimes'].items():
        out.append(f"| {name} | {r} | {', '.join(m for m,v in row.items() if v>regime[m])} |")
out+=['','## Reproduction','','From the task directory build the environment using the requested Round 2 tag. In the authoring directory run `bash r2/check.sh`, then `bash r2/run.sh repeat_dev oracle` and `bash r2/run.sh repeat_fresh oracle "$PWD/r2/validation"`. Substitute a control name for oracle to exercise that control. For the long winner diagnostic use `bash r2/diagnostic.sh repeat_winner r1_winner`. Each label gets its own r2-runs subdirectory. The final evidence uses the final_ prefix. Run `python3 r2/report.py` to verify the evidence and regenerate this report and the status file.']
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=json.loads((a/'r2/previous-A-STATUS.json').read_text())
for k in ['r0_archive_replay','r0_winner']:status.pop(k)
status.update(status='ready_for_b',round=2,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
    controls=controls,dev_seed=devseed,validation_seed=seed,validation_seeds=list(map(int,seeds)),margin_scope='development and maximum across four fresh panels, pooled and worst regime',per_seed_binding_margins={str(n):[round(x[-1],2) for x in bindings(runs[k+'1'])] for k,n in zip(labels,seeds)},oracle_rewards=[d['reward'] for d in runs.values()],
    min_margin_percent=round(min(margins),2),max_margin_percent=round(max(margins),2),runtime_headroom=round(600/maxsec,2),
    max_elapsed_sec=maxsec,max_peak_mib=mem,regimes=4,subjects_per_regime=27,r1_archive_replay=1.0,r1_winner=0.0,winner_first_watchdog_exit=124,winner_repeat_watchdog_sec=1200,winner_repeat_within_task_budget=winner["elapsed_sec"]<=600,
    evidence='r2-runs/final_*',manifest='r2/locked.sha256',winner_sha256=hashlib.sha256((a/'a-controls/r1_winner/model.py').read_bytes()).hexdigest())
status['real_system_mechanisms']+=['switching recorder scale and independent latent vigilance bouts','state-dependent neurovascular responsiveness with opposing regional networks']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
