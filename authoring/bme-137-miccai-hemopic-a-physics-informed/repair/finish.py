import json
from pathlib import Path
from check_runs import root,load
a=root.parent
s=json.loads((a/'seed_spec.json').read_text())
def strong_count():
    cases=load('strong_competent_baseline')['cases']
    return sum(sum(1 for c in cases if c['name'].startswith(str(i)+'-') and not c['passed'])>=2 for i in range(1,13))
def result(mode):
    job=Path((root/(mode+'.job')).read_text().strip())
    trial,=job.glob('*/result.json')
    x=json.loads(trial.read_text())
    assert not x['exception_info']
    r=x['verifier_result']['rewards']['reward']
    assert r==float(mode=='oracle')
    v=json.loads((trial.parent/'verifier/results.json').read_text())
    if mode=='oracle':
        assert sorted(v['cases'],key=lambda c:c['name'])==sorted(load('dev1')['cases'],key=lambda c:c['name'])
    return f"{mode} received {r} in {v['seconds']:.3f} grading seconds"
summary=' and '.join(result(m) for m in ('oracle','nop'))
with (a/'A-REPORT.md').open('a') as f:
    f.write(f'\n## Harbor 0.28.0\n\nNative Docker trials completed without exceptions. The {summary}. See repair/native.log and the two job pointers.\n')
status={k:s[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=s['head_sha'],
    real_system_mechanisms=['pressure-dependent outlet relaxation','regional tracer conservation','dual-branch inlet and spatial detector mixing','paired inverse fitting with block motion','central-volume maps and held-out pressure response'],
    wrong_controls_failed=5,strong_baseline_failed_regimes=strong_count())
assert status['strong_baseline_failed_regimes']>=4
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
