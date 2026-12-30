"""Validate the Docker evidence before generating the private handoff."""
import ast
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

a = Path(__file__).resolve().parent
root = a.parents[1]
r = a/'results/r2/final'
t = root/'tasks'/a.name
old = root/'easy-pool'/(a.name+'__round-1')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())
def check_files():
    for line in (r/'locked.sha256').read_text().splitlines():
        sha, fn = line.split()
        assert digest(t/fn) == sha, fn
    for name in ('routers','brain_moe_encoder','base_encoders','prf'):
        path = 'environment/'+name+'.py'
        assert digest(t/path)==digest(old/path)
    src = a/'a-controls/r1_winner'
    for f in src.glob('*.py'):
        assert digest(f) in (src/'README.md').read_text()
    for f in (a/'PUBLIC-HANDOFF.md').read_text().splitlines():
        if re.match(r'^[0-9a-f]{64}  ',f):
            sha, fn = f.split()
            assert digest(t/fn)==sha
check_files()
def subjects(d):
    return [c['info']['metrics'] for c in d['cases'] if 'metrics' in c['info']]
def case(d,name):
    return next(c for c in d['cases'] if c['id']==name)
def failed(d):
    return [c['family'] for c in d['cases'] if c['id']=='regime_accuracy_sla'
            and c['info'].get('violations')]
def margin(x,y):
    return 100*(1-x/y)
oracle = ['dev','holdout','dev_repeat','holdout_repeat']
controls = ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
all_runs = ['replay']+oracle+controls+['run_reset']
results = {name:read(r/(name+'.json')) for name in all_runs}
original = read(next((root/'synth/harbor-jobs').glob('*188*1798617916/*route__*/verifier/results.json')))
replay = results['replay']
assert replay['reward']==original['reward']==1 and replay['metrics']==original['metrics']
assert subjects(replay)==subjects(original) and len(subjects(replay))==36
for x in oracle:
    d = results[x]
    assert d['reward']==1 and d['counts']['pass']==45
    assert len(subjects(d))==24 and d['resources']['total_sec']<=150
    assert not any(case(d,'repeat_subject_0')['info']['max_abs_diffs'].values())
for name in oracle[:2]:
    d,e = results[name],results[name+'_repeat']
    assert d['metrics']==e['metrics'] and subjects(d)==subjects(e)
for name in controls:
    d = results[name]
    assert d['reward']==0 and d['counts']['total']==45
    assert d['families']['resource_and_memory_budget']['fail']==0
    if name!='nop':
        assert len(subjects(d))==24
    if name in controls[:3]:
        assert len(failed(d))>=4
        for fam in ['ast_and_file_integrity','worker_and_probe_integrity','smoke_interface_contract',
                    'component_anti_bypass_symmetry','determinism_and_statelessness']:
            assert not d['families'][fam]['fail'], (name,fam)
before = read(r.parent/'r1_winner.json')
after = results['r1_winner']
assert before['reward']==after['reward']==0
assert [c['passed'] for c in before['cases']]==[c['passed'] for c in after['cases']]
delta = max(abs(x-after['metrics']['pooled'][k]) for k,x in before['metrics']['pooled'].items())
assert delta < 1e-7
print('R1 negative control maximum pooled difference',delta)
for name in ('strong_competent_baseline','decoupled_or_static','standalone_bypass'):
    assert read(r.parent/(name+'.json'))['metrics']==results[name]['metrics'],name
assert results['standalone_bypass']['families']['ast_and_file_integrity']['fail']==1
assert results['standalone_bypass']['metrics']==results['dev']['metrics']
assert results['standalone_bypass']['families']['component_anti_bypass_symmetry']['fail']==1
axes = ['W','X','diff','S','D','C']
limits = {}
for node in ast.parse((t/'tests/phantoms_hidden.py').read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id.endswith('_LIMITS'):
        limits[node.targets[0].id]=ast.literal_eval(node.value)
pairs = re.findall(r'^\| [^|]+ \| ([.0-9]+) \| ([.0-9]+) \|$', (t/'environment/CONTRACT.md').read_text(), re.M)
assert len(pairs)==6
table=[]
headroom=[]
for k,pair in zip(axes,pairs):
    for col,limit,kind in zip(('pooled','worst_regime'),map(float,pair),('POOLED_LIMITS','REGIME_LIMITS')):
        assert limit==limits[kind][k]
        row = [k,col,f'{limit:g}']
        for name in ('dev','holdout'):
            d = results[name]['metrics']
            vals = [z[k] for z in d['per_regime'].values()]
            assert abs((max if col=='worst_regime' else mean)(vals)-d[col][k])<1e-12
            x = d[col][k]
            pct = margin(x,limit)
            row.extend([f'{x:.6f}',f'{pct:.2f}%'])
            headroom.append(pct)
        table.append('| '+' | '.join(row)+' |')
print('Headroom',min(headroom),max(headroom))
assert all(len(case(results['r1_winner'],f'pooled_{k}')['info']) for k in axes)
assert sum(not c['passed'] for c in results['r1_winner']['cases'] if c['family']=='pooled_accuracy_sla')==6
assert all(len(c['info']['violations'])==6 for c in results['r1_winner']['cases'] if c['id']=='regime_accuracy_sla')
for x in ('dev','fresh'):
    alt = read(r.parent/(x+'.json'))
    alt2 = read(r.parent/(x+'_repeat.json'))
    assert alt['metrics']==alt2['metrics']
    for stat, limit_name in [('pooled','POOLED_LIMITS'),('worst_regime','REGIME_LIMITS')]:
        for k,v in alt['metrics'][stat].items():
            pct=margin(v,limits[limit_name][k])
            assert 15<=pct<=24,(x,stat,k,pct)
assert 15 <= min(headroom) <= max(headroom) <= 24
worst = max(results[x]['resources']['total_sec'] for x in oracle)
fresh = int((r/'holdout.seed').read_text())
lines=[]
for name in all_runs:
    d = results[name]
    stats=d['resources']
    n = len(failed(d)) if subjects(d) else '—'
    lines.append(f"| {name} | {d['reward']:.1f} | {d['counts']['pass']}/{d['counts']['total']} | {n} | {stats['total_sec']:.3f} | {stats['total_peak_rss_mib']:.2f} |")
reset = results['run_reset']
assert len(subjects(reset))==24 and not reset['families']['resource_and_memory_budget']['fail']
assert reset['metrics']['pooled']['W']==results['dev']['metrics']['pooled']['W']
scores=[]
for name in ['dev','holdout']+controls[:4]+['run_reset']:
    row = results[name]['metrics']['pooled']
    scores.append('| '+name+' | '+' | '.join(f'{row[k]:.6f}' for k in axes)+' |')
def hard_passes(name):
    return sum(c['passed'] for c in results[name]['cases'] if c['id'].endswith('hard_checks'))
def o_passes(name):
    return sum(c['info'].get('o_exact',False) for c in results[name]['cases'])
template = (a/'report-template.md').read_text()
report = template.format(reset_count=len(failed(reset)), reset_reward=reset["reward"], runtime=600/worst, worst=worst, lo=min(headroom), hi=max(headroom),
                         fresh=fresh, checks='\n'.join(lines), scores='\n'.join(scores),
                         table='\n'.join(table), strong=len(failed(results[controls[1]])),
                         rh=hard_passes(controls[0]), ro=o_passes(controls[0]),
                         sh=hard_passes(controls[1]), so=o_passes(controls[1]),
                         rw=len(failed(results[controls[0]])))
(a/'A-REPORT.md').write_text(report)
status=read(a/'archive-r1/A-STATUS.json')
status.update(status='ready_for_b',round=2,
              real_system_mechanisms=['subject-specific pRF calibration','fast neural adaptation and cross-run vascular memory',
                                      'state-dependent delayed venous transport','joint multiband phase and leakage ambiguity',
                                      'gaze registration with correlated censored fMRI','frozen hierarchical expert conditioning'],
              wrong_controls_failed=len(controls)+int(reset['reward']==0),strong_baseline_failed_regimes=len(failed(results[controls[1]])),
              base_seeds={'development':34962052,'fresh':fresh,'recalibration':[61328926,391932632]},
              reproducible_full_suite_scores=True,verifier_checks=45,regimes=6,subjects=24,
              rewards={k:v['reward'] for k,v in results.items()},
              worst_runtime_factor=round(600/worst,3),
              continuous_headroom_pct=[round(min(headroom),4),round(max(headroom),4)],
              contract_sha256=digest(t/'environment/CONTRACT.md'),
              evidence='results/r2/final/',r1_original_metrics_match=True,
              r1_winner_failed_regimes=len(failed(results['r1_winner'])))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
