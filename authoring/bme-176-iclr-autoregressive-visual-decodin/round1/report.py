"""Recompute Role A evidence from the nine final Docker receipts."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
oracle = ['reference1','reference2','fresh1','fresh2']
controls = ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
subprocess.run([sys.executable,'audit.py'],check=True,cwd=root)
subprocess.run([sys.executable,'check_upstream.py'],check=True,cwd=root)
subprocess.run([sys.executable,'a-controls/r0_winner/check.py'],check=True,cwd=root)
assert 'Sensor-domain posterior, interaction and pair law checks passed' in (root/'smoke.log').read_text()
public = (task/'environment/CONTRACT.md').read_text()
hidden = (task/'tests/verify.py').read_text()
fresh = (root/'fresh/verify.py').read_text()
assert hidden.replace('(932030, 53711271, 38124079, 67634329)','(135436450, 129743394, 127533203, 155884740)') == fresh
assert (task/'tests/test.sh').read_bytes()==(root/'fresh/test.sh').read_bytes()
rows = {}
for name in oracle+controls:
    raw = (root/'runs'/(name+'.log')).read_text()
    result = json.loads(raw[raw.index('{\n'):])
    reward = float(re.search(r'^reward ([01]\.0)$',raw,re.M)[1])
    elapsed = int(re.search(r'^ns (\d+)$',raw,re.M)[1])/1e9
    assert reward == float(name in oracle) == float(result['counts']['fail']==0)
    assert result['peak_rss_mib']<=3072
    metrics = [c for c in result['cases'] if 'metrics' in c]
    if name in oracle+controls[:3]:
        assert len(metrics)==6
        assert len(set(c['family'] for c in metrics))==6
        assert all(result['families'][f]['passed'] for f in ('integrity_and_antibypass','boundary_and_stability','resource_and_determinism'))
    if name in oracle:
        assert elapsed<=150, (name,elapsed)
        assert result['counts']=={'total':30,'pass':30,'fail':0}
    rows[name]=dict(**result,regimes=metrics,reward=reward,elapsed=elapsed)

limits=rows[oracle[0]]['limits']
assert all(r['limits']==limits for r in rows.values())
keys=list(limits['pooled'])
for k in keys:
    assert f"|{limits['pooled'][k]:.3f}|{limits['regime'][k]:.3f}|" in public
for a,b in [oracle[:2],oracle[2:]]:
    assert rows[a]['pooled_metrics']==rows[b]['pooled_metrics']
    for x,y in zip(rows[a]['regimes'],rows[b]['regimes']):
        assert all(x['metrics'][k]==y['metrics'][k] for k in keys)
assert rows['reference1']['pooled_metrics']!=rows['fresh1']['pooled_metrics']
def failed(name):
    return sum(not c['passed'] for c in rows[name]['regimes'])
assert failed(controls[0])==6 and failed(controls[1])>=4 and failed(controls[2])>=1
for name in oracle+controls[:3]:
    data=rows[name]
    for k,limit in limits['pooled'].items():
        assert abs(sum(c['metrics'][k] for c in data['regimes'])/6-data['pooled_metrics'][k])<1e-12
    for c in data['regimes']:
        assert c['passed']==all(c['metrics'][k]<=v for k,v in limits['regime'].items())
assert 'Not all VAREEG blocks executed' in str(rows[controls[3]]['cases'])
assert 'NotImplementedError' in str(rows['nop']['cases'])
tables=[]
binding=[]
all_reg=[]
def margin(v,lim): return 100*(1-v/lim)
for level in ('pooled','regime'):
    for k in keys:
        lim=limits[level][k]
        line=[level,k,f'{lim:.3f}']
        for name in oracle[::2]:
            res=rows[name]
            obs=res['pooled_metrics'][k]
            if level=='regime':
                vals=[c['metrics'][k] for c in res['regimes']]
                all_reg.extend(margin(v,lim) for v in vals)
                obs=max(vals)
            head=margin(obs,lim)
            binding.append(head)
            line+= [f'{obs:.6f}',f'{head:.2f}%']
        tables.append('|'+ '|'.join(line)+'|')
print(*tables,sep='\n')
print('Binding',min(binding),max(binding),'all individual',min(all_reg),max(all_reg))
assert 15<=min(binding) and max(binding)<=24 and max(all_reg)<=28
worst_time=max(rows[n]['elapsed'] for n in oracle)
status=dict(status='ready_for_b',round=1,task_id=root.name,subdomain='T07_NRE',stack='neuro-signal',
    gpu_required=False,repo_url='https://github.com/ddicee/avde',commit_sha='3be06a90ae69932c203bf4ae45d90803d8e752ed',
    real_system_mechanisms=['joint attended and foil marker association under adaptation and overlapping EEG responses',
        'irrevocable four-run release followed by full six-run reconstruction',
        'block-causal conditional attention and cumulative residual quantization'],
    regimes=6,groups_per_regime=[1280,1280,1280,1280,2560,1280],wrong_controls_failed=5,strong_baseline_failed_regimes=failed(controls[1]),
    r0_winner_failed_regimes=failed(controls[0]),binding_headroom_pct=[min(binding),max(binding)],
    individual_regime_headroom_pct=[min(all_reg),max(all_reg)],min_runtime_factor=600/worst_time,
    rewards={n:r['reward'] for n,r in rows.items()},deterministic_repeats=True)
doc=(root/'report-intro.md').read_text().rstrip().splitlines()
doc+=['','## Oracle margins','',
      'For each error the margin is 100 × (1 − measured / ceiling). The regime rows use the largest error on that axis, independently for each suite. Each value agrees at full reported precision between repeated containers, including all individual regime scores.','',
      '|Lock|Axis|Ceiling|Development|Margin|Fresh|Margin|','|---|---|---:|---:|---:|---:|---:|',*tables,'',
      f'The 24 binding margins span {min(binding):.2f}% to {max(binding):.2f}%. Across all 72 individual regime margins the range is {min(all_reg):.2f}% to {max(all_reg):.2f}%.','',
      '## Docker receipts','','|Run|Reward|Checks passed|Wall seconds|600 s / wall|Peak RSS MiB|',
      '|---|---:|---:|---:|---:|---:|']
for name,r in rows.items():
    count=r['counts']
    doc.append(f"|{name}|{r['reward']:.1f}|{count['pass']}/{count['total']}|{r['elapsed']:.3f}|{600/r['elapsed']:.2f}×|{r['peak_rss_mib']:.2f}|")
doc+=['','Elapsed time brackets the entire test shell, including interpreter startup. The independent resource check uses process peak resident memory. Each receipt under runs/ contains reward, timing, cgroup peak and the complete verifier JSON. A failed renderer or missing implementation prevents the six pooled evaluations, producing one incomplete-suite failure instead.','',
      '## Quantitative controls','','All three numerical controls pass the interface, boundary, determinism and backbone checks. Their errors below are pooled.','',
      '|Control|'+'|'.join(keys)+'|Regimes failed|','|---|'+'---:|'*7]
for n in controls[:3]:
    doc.append('|'+n+'|'+'|'.join(f"{rows[n]['pooled_metrics'][k]:.6f}" for k in keys)+f'|{failed(n)}/6|')
doc+=['','### Adjacent-run baseline by regime','','|Family|'+'|'.join(keys)+'|Missed ceilings|','|---|'+'---:|'*6+'---|']
for c in rows[controls[1]]['regimes']:
    m=c['metrics']
    misses=[k for k in keys if m[k]>limits['regime'][k]]
    doc.append('|'+c['family']+'|'+'|'.join(f"{m[k]:.6f}" for k in keys)+'|'+', '.join(misses)+'|')
doc+=['','## Individual regime margins','',
      'Each cell is the percentage below the individual ceiling. The binding regime for each metric has the smallest percentage in its column within that suite.','',
      '|Suite|Family|'+'|'.join(keys)+'|','|---|---|'+'---:|'*6]
for n in oracle[::2]:
    for c in rows[n]['regimes']:
        doc.append('|'+n+'|'+c['family']+'|'+'|'.join(f"{margin(c['metrics'][k],limits['regime'][k]):.2f}%" for k in keys)+'|')
doc+=['','## Reproduction','',
      'From this authoring directory on ARM64, run the following commands. The runner uses disposable, network-isolated 4 GiB containers with two CPUs. All four requested thread variables are set to two on docker run. The verifier pins numerical libraries to one thread as specified in the contract. The runner traps exits and removes the named container.','',
      '~~~sh','id=$(basename "$PWD")','docker build -t "bmebench-a-$id:r1" "../../tasks/$id/environment"',
      "./docker.sh '/solution/solve.sh; python3 smoke.py; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace:/tests; python3 /devwork/check.py' >smoke.log",
      './gate.sh '+' '.join(oracle+controls),'python3 report.py','docker rmi -f "bmebench-a-$id:r1" || true','~~~','',
      'The public handoff contains the 13 public SHA-256 digests. The private evidence manifest records the submitted files, test harness, held-out verifier, control sources and final receipts. The previous B and C reports concern Round 0. Round 1 awaits independent review.']
(root/'A-REPORT.md').write_text('\n'.join(doc)+'\n')
paths=[f for d in [task,root/'fresh',root/'a-controls',root/'runs'] for f in d.rglob('*') if f.is_file()]
paths.extend(root/p for p in ['smoke.log','build.log','docker.sh','gate.sh','audit.py','dev/check.py','report.py','report-intro.md','check_upstream.py','vendor.py'])
(root/'evidence.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(root.parents[1]))+'\n' for f in sorted(paths)))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
