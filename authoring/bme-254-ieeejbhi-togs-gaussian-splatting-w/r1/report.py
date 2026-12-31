from evaluate import *
import re, hashlib, ast
a=d.parent
root=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
caps=json.loads((d/'limits.json').read_text())
roles=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracle=['dev','validation','holdout']
labels=['Pooled','Persistence','Readout','Collateral','Short arc']
for row in caps:
    assert '|'+ '|'.join(map(str,row))+'|' in (root/'environment/CONTRACT.md').read_text()
module=ast.parse((root/'tests/verifier.py').read_text())
assign={n.targets[0].id:ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and n.targets[0].id in ('POOLED_LIMITS','CAPS')}
assert [dict(zip(names,r)) for r in caps]==[assign['POOLED_LIMITS']]+assign['CAPS']
assert all(w<sum(z)/4 for w,z in zip(caps[0],zip(*caps[1:])))
def mdrow(*fields):
    return '|'+'|'.join(map(str,fields))+'|\n'
def table(cols):
    return mdrow(*cols)+mdrow(*(['---']*len(cols)))
def wall(name):
    m=re.search(r'real\s+(\d+)m([\d.]+)s',(d/'logs'/(name+'.log')).read_text())
    return int(m[1])*60+float(m[2])
def vals(j):
    return [c['value'] for c in j['cases'] if 'value' in c]
def nf(j):
    return sum(r.get('pass_all') is False for r in j['regimes'].values())
summary=table(['Run','Reward','Passed','Failed regimes','Wall s','Peak RSS MiB'])
for run in oracle+roles:
    j=load(run)
    assert j['reward']==float(run in oracle)
    if run in oracle:
        assert len(vals(j))==30 and wall(run)<585/4 and j['counts']['pass']==38
        assert j['stdout_bytes']==0
    elif run in roles[:3]:
        assert nf(j)==4 and len(vals(j))==30
        assert all(c['passed'] for c in j['cases'] if 'value' not in c)
    n=j['counts']
    summary+=mdrow(run,j['reward'],f"{n['pass']}/{n['total']}",nf(j) if len(vals(j))==30 else 'aborted',wall(run),j['peak_rss_mb'])
for run,other in [('dev','fastdev'), ('validation','fastblind')]:
    assert vals(load(run))==vals(load(other))
    assert load(run)['reward']==load(other)['reward']==1.
    assert all(c['passed'] for c in load(run)['cases'])
for current,old in zip(caps,json.loads((d/'v3/limits.json').read_text())):
    assert all(v<=u for v,u in zip(current,old))
all_margins=[z for run in oracle for row in margins(values(load(run)),caps) for z in row]
assert 15 <= min(all_margins) <= max(all_margins) <= 24
for run in oracle:
    ref=json.loads((d/'v4'/(run+'.json')).read_text())
    assert vals(load(run))==vals(ref) and ref['reward']==1.
    assert all(c['limit']==lim for c,lim in zip([c for c in load(run)['cases'] if 'value' in c], [v for row in caps[1:]+caps[:1] for v in row],strict=True))
    assert any('max_diff=(P:0.000e+00, R:0.000e+00, D:0.000e+00)' in c.get('detail','') for c in load(run)['cases'])
before=(d/'v4/frozen.sha256').read_text().splitlines()
after=(d/'frozen.sha256').read_text().splitlines()
assert [s.split('/')[-1] for s,t in zip(before,after,strict=True) if s!=t]==['verifier.py','CONTRACT.md']
runtime=max(wall(k) for k in oracle)
print('range',min(all_margins),max(all_margins),'runtime',runtime)
pools=table(['Run','View','Thin','Change','Width','Motion','Quiet'])
pools+=mdrow('Limit',*caps[0])
for run in oracle+roles[:3]:
    pools+=mdrow(run,*['%.6f'%x for x in values(load(run))[0]])
head=table(['Suite','Score','View %','Thin %','Change %','Width %','Motion %','Quiet %'])
for run in oracle:
    for label,row in zip(labels,margins(values(load(run)),caps)):
        head+=mdrow(run,label,*['%.2f'%x for x in row])
failure=table(['Regime','Old winner misses','Strong baseline misses'])
for i,label in enumerate(labels[1:],1):
    failure+=mdrow(label,*[', '.join(k[:-4] for k,x,m in zip(names,values(load(run))[i],caps[i]) if x>m) for run in roles[:2]])
text=(d/'intro.md').read_text()+f'''
## Final Docker runs

The dev seed is 9135207, validation is {(d/'seed').read_text().strip()} and the solver holdout is {(d/'holdout-seed').read_text().strip()}.

{summary}
Times include test.sh compilation, worker startup, reconstruction, independent grading and the repeat. At {runtime:.3f} s worst wall time the factor is {600/runtime:.2f}× against 600 s and {585/runtime:.2f}× against the inner 585 s budget. Empty starter and standalone controls stop on protocol violations. All other runs reach all 144 studies and pass all eight non-accuracy checks. The optimized solver returned identical 30 floating-point scores across separate cold runs for all three seeds. Every oracle suite also repeats its first study in the worker.

### Pooled errors

{pools}
### Relative margin by ceiling

For each entry the percentage is 100 × (limit − error) / limit. Comparisons use full precision. Each pooled ceiling is stricter than the average of the corresponding four individual ceilings.

{head}
### Numerical discrimination

{failure}
The one-time static scene loses all temporal change. The standalone control independently backprojects detector intensities and interpolates them in time through a modified driver. The original driver and call sequence checks reject it. The no-op control leaves both methods empty.

## Reproduction

Run from this authoring directory. The scripts use the shared ARM64 image with no network, two CPUs, all four thread variables set to two and a 3 GiB container limit. Each run uses a fresh disposable container. The verification seed changes only in a temporary copy of the tests. Inspect r1/logs for raw JSON, stderr, wall times and memory peaks. Earlier calibration artifacts have separate names.

```bash
id=$(basename "$PWD")
docker build -t bmebench-a-$id:r1 ../../tasks/$id/environment
python3 r1/recover.py
r1/check.sh
./box.sh oracle dev
./box.sh oracle {(d/'seed').read_text().strip()}
./box.sh oracle {(d/"holdout-seed").read_text().strip()}
for role in {' '.join(roles)}; do ./box.sh "$role" dev; done
docker rmi -f bmebench-a-$id:r1 || true
```
'''
(a/'A-REPORT.md').write_text(text)
status=json.loads((d/'old/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',wrong_controls_failed=5,strong_baseline_failed_regimes=4,
    validation_seed=int((d/'seed').read_text()),holdout_seed=int((d/'holdout-seed').read_text()),studies=144,regimes=4,oracle_rewards={k:load(k)['reward'] for k in oracle},
    controls={k:load(k)['reward'] for k in roles},min_margin_pct=min(all_margins),max_margin_pct=max(all_margins),worst_wall_sec=runtime,runtime_factor=600/runtime)
status['real_system_mechanisms']+=['counterpropagating collateral enhancement','switching detector persistence and spatial readout trailing']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
