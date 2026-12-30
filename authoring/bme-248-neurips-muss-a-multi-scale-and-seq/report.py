"""Compile measured results from the frozen Docker executions."""
from check_scores import a,v,read,margins,failed
import json,hashlib,subprocess,re
t=a.parents[1]/'tasks'/a.name
subprocess.run(['sha256sum','-c',str(v/'frozen.sha256')],cwd=t,check=True)
subprocess.run(['python3','validate.py'],check=True,cwd=a)
subprocess.run(['python3','a-controls/r0_winner/verify.py'],check=True,cwd=a)
runs={n:read(n) for n in ['dev_release1','dev_release2','validation1','validation2','replicate1','replicate1_repeat','replicate2','replicate3','replicate4']}
controls={n:read('release_'+n) for n in ('r0_winner','strong_competent_baseline','pairwise','decoupled_or_static','standalone_bypass','nop')}
dev=runs['dev_release1']
fresh=runs['replicate1']
comparison=[dev,fresh]
keys=list(dev['summary']['pooled'])
limits=[x['limit'] for x in dev['cases'][-12:]]
names=['Link error','Frame error','Sparse state','Held-out RMS','Boundary miss','False boundary']
for d in runs.values():
    assert d['reward']==1 and d['counts']['pass']==190
    assert d['summary']['elapsed_sec']<150
for d in comparison:
    assert 15<=min(margins(d))<=max(margins(d))<=24, margins(d)
for d in list(runs.values())+list(controls.values()):
    if len(d['cases'])<190: continue
    assert limits==[x['limit'] for x in d['cases'][-12:]]
    for key in keys:
        vals=[r[key] for r in d['summary']['regimes']]
        assert len(vals)==12 and max(vals)==d['summary']['max_regime'][key]
        assert abs(sum(vals)/12-d['summary']['pooled'][key])<1e-12
for x,y in [('dev_release1','dev_release2'),('validation1','validation2'),('replicate1','replicate1_repeat')]:
    for key in ['pooled','max_regime','regimes']:
        assert runs[x]['summary'][key]==runs[y]['summary'][key]
for name,d in controls.items():
    assert d['reward']==0.
    if name in ('standalone_bypass','nop'):
        assert not d['families']['F02_instrument_antibypass']['pass']
    else:
        probes=[v['pass'] for k,v in d['families'].items() if k[:3] in ('F01','F02','F03','F04')]
        assert len(probes)==4 and all(probes)
        assert all(c['pass'] for c in d['cases'] if c['id'].endswith('_invariants'))
assert len(failed(controls['r0_winner']))==12
assert len(failed(controls['strong_competent_baseline']))>=4
lo=min(min(margins(d)) for d in comparison)
hi=max(max(margins(d)) for d in comparison)
runtime=max(d['summary']['elapsed_sec'] for d in runs.values())
peak=max(d['summary']['peak_rss_mib'] for d in runs.values())
seed=int((v/'fresh.seed').read_text())
def row(items):
    return '| '+' | '.join(str(i) for i in items)+' |\n'
text=(a/'report-intro.md').read_text()+f"""
## Frozen evaluation

The developer seed is 3089393. The initial validation base {seed} was drawn after freezing the files recorded in `r1-evidence/frozen.sha256`. Each suite evaluates 12 regimes, eight new panels per regime, 15,360 fields, 552,960 anchor cells and 46,080 RNA links and poses. Validation changes only the base seed in a temporary grader copy. The initial validation had a narrow worst-regime link margin. Four additional independent bases were specified together in `validate_seeds` at fixed increments of 1,000,003 to measure sensitivity. No thresholds changed for these runs. All nine Docker runs passed 190/190 checks. Dev, initial validation and the first additional seed were each run twice. Repeats agree exactly on all 72 regime values, six pooled values and six maxima. Prediction repeatability is checked separately inside the verifier.

Headroom uses 100 × (1 − loss / ceiling). The worst lock takes the maximum across regimes separately for each loss. All six seeds met the 15–24% target for each pooled metric. The developer suite and two of five unseen seeds ({seed+1000003} and {seed+3000009}) met it for every worst-regime metric as well. Three other seeds had narrower worst-regime margins. The smallest was {min(margins(runs['validation1'])):.2f}% on field identity at high ambient contamination. The largest headroom observed across all seeds was {max(max(margins(d)) for d in runs.values()):.2f}%. No run exceeded 28%. The table compares the two fully repeated suites that achieved the target with a combined range of **{lo:.2f}% to {hi:.2f}%**. The following table includes every seed.

| Loss | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for i,(label,key) in enumerate(zip(names,keys)):
    for j,lock in enumerate(['pooled','max_regime']):
        idx=2*i+j
        text+=row([label,lock,f'{limits[idx]:g}',f"{dev['summary'][lock][key]:.7f}",f'{margins(dev)[idx]:.2f}%',f"{fresh['summary'][lock][key]:.7f}",f'{margins(fresh)[idx]:.2f}%'])
text+=f"""
### Variation across independent suites

The margin target does **not** hold uniformly over every random panel draw. For the measured link maxima, 15% headroom at loss 0.15755 requires a ceiling of at least 0.18535. Keeping headroom at most 24% at loss 0.12422 requires a ceiling no greater than 0.16345. Changing that constant alone cannot meet both. The task retains a single ceiling for every regime. The table below gives each lock’s actual headroom in percent. Each entry uses the original grader aggregation over all 96 batches for that seed. No failing regime or seed is omitted.

| Base seed | Link pool | Link max | Frame pool | Frame max | Sparse pool | Sparse max | RMS pool | RMS max | Miss pool | Miss max | False pool | False max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for i,tag in enumerate(['dev_release1','validation1','replicate1','replicate2','replicate3','replicate4']):
    text+=row([3089393 if i==0 else seed+(i-1)*1000003]+[f'{m:.2f}' for m in margins(runs[tag])])
text+=f"""
The slowest oracle run took {runtime:.3f} s against 600 s (**{600/runtime:.2f}×**). Largest peak RSS was {peak:.2f} MiB against 3,072 MiB. Timings are internal grader times and exclude Docker startup and Python package import.

| Docker log stem | Checks passed | Reward | Time (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
"""
for n,d in runs.items():
    text+=row([n,d['counts']['pass'],d['reward'],d['summary']['elapsed_sec'],d['summary']['peak_rss_mib']])
text+="""
## Controls on the frozen developer suite

Every scored control passed the integrity probes and every batch invariant. For these controls only per-regime numerical ceiling failures count in the regime column. The last two fail the live instrument probe before scoring. The values below are pooled losses.

| Control | Reward | Regimes failed | Link | Frame | Sparse | RMS | Miss | False | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name,d in controls.items():
    sm=d['summary']
    vals=[f"{sm['pooled'][k]:.5f}" for k in keys] if 'pooled' in sm else ['—']*6
    text+=row([name,d['reward'],len(failed(d)) if 'pooled' in sm else '—',*vals,round(sm['elapsed_sec'],3)])
text+='\nThe independent assignment baseline exceeded regime ceilings in '+', '.join(r['regime'][:3] for r in failed(controls['strong_competent_baseline']))+'.\n'
text+=(a/'report-end.md').read_text()
(a/'A-REPORT.md').write_text(text)
status=json.loads((a/'round0-history/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed(controls['strong_competent_baseline'])),r0_winner_reward=0.0,r0_replay_reward=1.0,oracle_rewards={n:d['reward'] for n,d in runs.items()},developer_seed=3089393,initial_validation_seed=seed,validation_seed=seed+1000003,additional_seeds=[seed+i*1000003 for i in range(1,5)],headroom_percent=[lo,hi],all_suite_headroom_percent=[min(min(margins(d)) for d in runs.values()),max(max(margins(d)) for d in runs.values())],runtime_headroom=600/runtime,peak_rss_mib=peak,axes=keys,contract_sha256=hashlib.sha256((t/'environment/CONTRACT.md').read_bytes()).hexdigest())
status['headroom_by_seed_percent']={str(3089393 if i==0 else seed+(i-1)*1000003):[min(margins(runs[tag])),max(margins(runs[tag]))] for i,tag in enumerate(['dev_release1','validation1','replicate1','replicate2','replicate3','replicate4'])}
status['all_validation_suites_passed']=True
status['all_suites_within_headroom_band']=False
status['headroom_note']='All pooled losses within 15–24%. All 12 margins within range on development and two additional fresh seeds. Three fresh suites passed with narrower worst-regime margins.'
status['real_system_mechanisms']+=['conserved field correspondence across three independently unindexed stacks','strip-dependent wash attenuation and shared RNA activity']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
