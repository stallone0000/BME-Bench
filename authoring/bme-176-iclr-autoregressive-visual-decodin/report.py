"""Cross-check final Docker receipts before creating the handoff."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from statistics import mean

root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
oracle = ['reference1','reference2','fresh1','fresh2']
controls = ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
for script in ['audit.py','check_upstream.py','a-controls/r1_winner/check.py']:
    subprocess.run([sys.executable,script],check=True,cwd=root)
assert 'Sensor-domain posterior and phase transition checks passed' in (root/'smoke.log').read_text()
public = (task/'environment/CONTRACT.md').read_text()
hidden = (task/'tests/verify.py').read_text()
fresh = (root/'fresh/verify.py').read_text()
seed = int(re.search(r'DRAW_SEED = (\d+)',fresh)[1])
assert seed not in (818231,9235741,195941873861735)
assert hidden.replace('DRAW_SEED = 818231',f'DRAW_SEED = {seed}') == fresh
assert (task/'tests/test.sh').read_bytes()==(root/'fresh/test.sh').read_bytes()

def result(raw):
    return json.loads(raw[raw.index('{\n'):])
def axes(report):
    return {c['family']+' '+c['name']:c['metrics'] for c in report['cases']
            if c['name'].startswith(('sla_','pooled_')) and 'metrics' in c}
trial=Path(json.loads((root/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
archived=json.loads((trial/'verifier/results.json').read_text())
replay=result((root/'dev/replay.log').read_text())
assert replay['meta']['reward']==1.0 and len(axes(replay))==42
assert axes(replay)==axes(archived)
assert (root/'a-controls/strong_competent_baseline/likelihood.py').read_text()==(root/'dev/first_gate/inverse.py').read_text().split('def candidates')[0]
rows = {}
for name in oracle+controls:
    raw = (root/'runs'/(name+'.log')).read_text()
    d=result(raw)
    d['wall']=int(re.search(r'^ns (\d+)$',raw,re.M)[1])/1e9
    reward=float(re.search(r'^reward ([01]\.0)$',raw,re.M)[1])
    assert reward==d['meta']['reward']==float(name in oracle)==float(d['counts']['fail']==0)
    assert d['meta']['peak_rss_mib']<=3072 and d['wall']<600
    assert 'verifier_runtime' not in d['families']
    if name in oracle+controls[:3]:
        assert len(axes(d))==42
        assert all(d['families'][k]['fail']==0 for k in ('submission_boundary','render_contract'))
        for k,v in d['meta']['pooled'].items():
            vs=[m['value'] for label,m in axes(d).items() if label.endswith('sla_'+k)]
            assert len(vs)==6 and abs(mean(vs)-v['value'])<1.e-12
        for c in d['cases']:
            if c['name'].startswith(('sla_','pooled_')):
                m=c['metrics']
                assert (c['status']=='pass')==(m['value']<=m['ceiling'])
                assert abs(m['headroom_pct']-100*(1-m['value']/m['ceiling']))<1.e-10
        if name in oracle:
            assert d['wall']<=150 and d['counts']['total']==104
    rows[name]=d
for a,b in [oracle[:2],oracle[2:]]:
    assert axes(rows[a])==axes(rows[b])
assert axes(rows['reference1'])!=axes(rows['fresh1'])
previous=result((root/'dev/first_gate/runs/reference1.log').read_text())
assert all(m['value']==axes(previous)[k]['value'] for k,m in axes(rows['reference1']).items())
assert all(m['ceiling']==axes(rows['reference1'])[k]['ceiling'] for n in oracle+controls[:3] for k,m in axes(rows[n]).items())
assert all(len(d['families'])==10 for d in rows.values())
def failed(n):
    return len({k.split()[0] for k,m in axes(rows[n]).items() if ' sla_' in k and m['value']>m['ceiling']})
assert failed(controls[0])==6 and failed(controls[1])>=4 and failed(controls[2])>=1
assert all(v['value']>v['ceiling'] for v in axes(rows[controls[0]]).values())
assert all(rows[n]['families']['interface_edge_probes']['fail']==0 for n in controls[1:3])
assert 'attention backbone blocks not executed' in str(rows[controls[3]]['cases'])
assert 'NotImplementedError' in str(rows['nop']['cases'])
keys=list(rows[oracle[0]]['meta']['pooled'])
def regimes(n):
    return {f:{k:v['details']['sla_'+k] for k in keys} for f,v in rows[n]['families'].items() if f.startswith('regime_')}
for k in keys:
    limits = [rows[oracle[0]]['meta']['pooled'][k]['ceiling']]
    reglimits = [z[k]['ceiling'] for z in regimes(oracle[0]).values()]
    assert mean(reglimits)>limits[0]
    limits.extend(reglimits[i] for i in [0,1,4,2])
    assert ''.join(f'|{v:.3f}' for v in limits)+'|' in public
tables=[]
binding=[]
individual=[]
for level in ('pooled','worst'):
    for k in keys:
        line=[level,k]
        for name in oracle[::2]:
            m=rows[name]['meta']['pooled'][k]
            if level=='worst':
                ms=[z[k] for z in regimes(name).values()]
                individual.extend(v['headroom_pct'] for v in ms)
                m=min(ms,key=lambda v:v['headroom_pct'])
            binding.append(m['headroom_pct'])
            line += [f"{m['value']:.6f} / {m['ceiling']:.3f}",f"{m['headroom_pct']:.2f}%"]
        tables.append('|'+ '|'.join(line)+'|')
print(*tables,sep='\n')
print('Binding',min(binding),max(binding),'all individual',min(individual),max(individual))
assert 15<=min(binding) and max(binding)<=24 and max(individual)<=28
worst_time=max(rows[n]['wall'] for n in oracle)
status=dict(status='ready_for_b',round=2,task_id=root.name,subdomain='T07_NRE',stack='neuro-signal',
    gpu_required=False,repo_url='https://github.com/ddicee/avde',commit_sha='3be06a90ae69932c203bf4ae45d90803d8e752ed',
    real_system_mechanisms=['coupled counterphase switching, overlapping visual potentials and shared EEG and optical interference',
        'irrevocable four-run release before final recordings, schedule support and forecast conservation',
        'block-causal conditional attention and cumulative residual quantization'],
    regimes=6,groups_per_regime=[1280]*5+[2560],wrong_controls_failed=5,strong_baseline_failed_regimes=failed(controls[1]),
    r1_winner_failed_regimes=failed(controls[0]),r1_replay_exact_metrics=True,binding_headroom_pct=[min(binding),max(binding)],
    individual_regime_headroom_pct=[min(individual),max(individual)],min_runtime_factor=600/worst_time,
    oracle_suites=4,mandatory_checks_per_oracle=104,platform="linux/arm64",control_trials=5,
    binding_margin_definition="100*(1 - error/limit), pooled and minimum across regimes for each metric and seed",
    max_oracle_rss_mib=max(rows[n]['meta']['peak_rss_mib'] for n in oracle),
    max_oracle_wall_seconds=worst_time,
    rewards={n:r['meta']['reward'] for n,r in rows.items()},deterministic_repeats=True)
doc=(root/'report-intro.md').read_text().strip().replace('HOLDOUT',str(seed)).splitlines()
doc+=['','## Oracle margins','',
      'Margin is 100 × (1 − measured / ceiling). Each worst row uses the regime with the smallest margin for that metric. All 42 measured values agree at full precision across each pair of runs.','',
      '|Lock|Axis|Dev error / limit|Margin|Fresh error / limit|Margin|','|---|---|---:|---:|---:|---:|',*tables,'',
      f'The 24 binding margins span {min(binding):.2f}% to {max(binding):.2f}%. The 72 individual margins span {min(individual):.2f}% to {max(individual):.2f}%.','',
      '## Docker receipts','','|Run|Reward|Checks passed|Wall seconds|600 s / wall|Peak RSS MiB|',
      '|---|---:|---:|---:|---:|---:|']
for name,r in rows.items():
    count=r['counts']
    doc.append(f"|{name}|{r['meta']['reward']:.1f}|{count['pass']}/{count['total']}|{r['wall']:.3f}|{600/r['wall']:.2f}×|{r['meta']['peak_rss_mib']:.2f}|")
doc+=['','Wall time covers the entire test shell including interpreter startup. Each receipt in runs/ contains the reward, elapsed nanoseconds, cgroup peak and complete verifier JSON. Invalid outputs prevent downstream scoring. Only the first three controls yield quantitative metrics.','',
      '## Pooled control errors','','|Control|'+'|'.join(keys)+'|Regimes failed|','|---|'+'---:|'*7]
for n in controls[:3]:
    doc.append('|'+n+'|'+'|'.join(f"{rows[n]['meta']['pooled'][k]['value']:.6f}" for k in keys)+f'|{failed(n)}/6|')
doc+=['','### Adjacent-run baseline by regime','','|Family|'+'|'.join(keys)+'|Missed ceilings|','|---|'+'---:|'*6+'---|']
for f,m in regimes(controls[1]).items():
    misses=[k for k in keys if m[k]['value']>m[k]['ceiling']]
    doc.append('|'+f+'|'+'|'.join(f"{m[k]['value']:.6f}" for k in keys)+'|'+', '.join(misses)+'|')
doc+=['','## Individual regime margins','','|Suite|Family|'+'|'.join(keys)+'|','|---|---|'+'---:|'*6]
for n in oracle[::2]:
    for f,m in regimes(n).items():
        doc.append('|'+n+'|'+f+'|'+'|'.join(f"{m[k]['headroom_pct']:.2f}%" for k in keys)+'|')
doc+=['','## Reproduction','',
      'From this authoring directory on ARM64, run the following commands. The runner uses disposable, network-isolated 4 GiB containers with two CPUs. All four requested thread variables are set to two on docker run. The verifier pins numerical libraries to one thread as specified in the contract. The runner traps exits and removes the named container.','',
      '~~~sh','id=$(basename "$PWD")','docker build -t "bmebench-a-$id:r2" "../../tasks/$id/environment"',
      "./docker.sh '/solution/solve.sh; python3 smoke.py; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace:/tests; python3 /devwork/compare.py; python3 /devwork/check.py' >smoke.log",
      './dev/replay.sh','./gate.sh '+' '.join(oracle+controls),'python3 report.py','docker rmi -f "bmebench-a-$id:r2" || true','~~~','',
      'The public handoff contains the 13 public SHA-256 digests. The private evidence manifest records the submitted files, test harness, held-out verifier, control sources and final receipts. The previous B and C reports concern Round 1. Round 2 awaits independent review.']
(root/'A-REPORT.md').write_text('\n'.join(doc)+'\n')
paths=[f for d in [task,root/'fresh',root/'a-controls',root/'runs'] for f in d.rglob('*') if f.is_file()]
paths.extend(root/p for p in ['PROVENANCE.md','PUBLIC-HANDOFF.md','dev/first_gate/runs/reference1.log','dev/first_gate/runs/fresh1.log','dev/compare.py','dev/first_gate/inverse.py','dev/replay.sh','dev/replay.log','smoke.log','build.log','docker.sh','gate.sh','audit.py','dev/check.py','report.py','report-intro.md','check_upstream.py','vendor.py'])
(root/'evidence.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(root.parents[1]))+'\n' for f in sorted(paths)))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
