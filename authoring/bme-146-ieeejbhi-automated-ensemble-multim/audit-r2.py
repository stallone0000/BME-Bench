"""Independently aggregate full-precision checks from the private Docker artifacts."""
import json
import pathlib
import statistics
import subprocess

root = pathlib.Path(__file__).resolve().parent
runs = root / 'runs-r2'
task = root.parents[1] / 'tasks' / root.name
subprocess.run(['sha256sum','--quiet','-c',str(runs/'frozen.sha256')],cwd=task,check=True)
subprocess.run(['sha256sum','--quiet','-c','winner.sha256'],cwd=root/'a-controls/r1_winner',check=True)
positive = ['oracle','fresh','validation','repeat','fresh-repeat','validation-repeat']
negative = ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
summary = {}
for name in positive+negative+['archived']:
    path = runs/name
    details = json.loads((path/'results.json').read_text())
    reward = float((path/'reward.txt').read_text())
    ok = name not in negative
    assert reward == float(ok) and details['counts']['total'] == (54 if name=='archived' else 57)
    cases = {c['name']:c for c in details['cases']}
    assert cases['worker_execution_clean']['passed'] and details['families']['resource_budget_sla']['passed']
    if name=='archived':
        continue
    assert details['families']['integrity_anti_bypass']['passed']
    metrics = {}
    missed = {k:set() for k in ('review','clinic')}
    for c in details['cases']:
        if not c['name'].endswith(('_pooled','_every_regime')):
            continue
        field, agg = c['name'].replace('_every_regime','_worst').rsplit('_',1)
        lim = c['detail']['limit']
        if field.startswith('channel_'):
            group = 'review'
            scores = details['part3_summary'][field[8:]]['regime_rms']
            pooled = statistics.mean(s*s for s in scores.values())**.5
        else:
            group='clinic'
            scores = {m['regime']:m[field] for m in details['part4_summary']['per_regime']}
            pooled = statistics.mean(scores.values())
        assert len(scores)==12
        if agg=='worst':
            missed[group].update(r for r,v in scores.items() if v > lim)
        v = max(scores.values()) if agg=='worst' else pooled
        assert abs(v-next(c['detail'][k] for k in ['pooled_rms','worst_rms','value'] if k in c['detail']))<1e-12
        margin = (1-v/lim)*100
        metrics[c['name']] = dict(value=v, limit=lim, margin=margin)
        assert (v<=lim)==c['passed']
        if ok:
            assert 15<=margin<=24, (name,c['name'],margin)
    assert len(metrics)==20
    if name=='strong_competent_baseline':
        assert len(missed['review'])>=4
        assert cases['all_72_mass_constraints_valid']['passed'] and cases['all_36_shifts_constraints_valid']['passed']
    if ok:
        assert details['resources']['elapsed_sec']*4 <= 580
    summary[name] = dict(reward=reward, metrics=metrics, resources=details['resources'],
                         passed=details['counts']['pass'], failed=[n for n,c in cases.items() if not c['passed']],
                         exceeded={k: sorted(v) for k,v in missed.items()})
for original,again in zip(positive[:3],positive[3:]):
    for key in ['part3_summary','part4_summary']:
        assert json.loads((runs/original/'results.json').read_text())[key]==json.loads((runs/again/'results.json').read_text())[key]
(runs/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print('All locks verified.')
