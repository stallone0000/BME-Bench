from report import *
import subprocess
subprocess.run(['python3','-B',str(here/'audit.py')], check=True)
subprocess.run(['python3','-B',str(here/'report.py')],stdout=(here/'A-REPORT.md').open('w'),check=True)
for suite,seed in [('holdout',613349176),('blind',712458305),('fresh',582417609)]:
    assert (here/(suite+'.py')).read_text()==ver.replace('1591037',str(seed))
for suite in ['dev','fresh','blind','holdout']:
    r=read(suite+'1')
    ms=[margin(x,t) for x,t in zip(r['pooled'],pooled)]
    print(suite,'binding margins',ms)
    assert all(15<=p<=24 for p in ms)
    assert all(x<=t for x,t in zip(worst(r),caps))
    assert all(x<=t for x,t in zip(r['peak'],safety))
for sh in root.glob('**/*.sh'):
    assert sh.stat().st_mode & 0o111
    subprocess.run(['bash','-n',str(sh)],check=True)
for line in (here/'PUBLIC-HANDOFF.md').read_text().splitlines():
    if '  environment/' in line or '  task.toml' in line or '  instruction.md' in line:
        digest,p=line.split()
        import hashlib
        assert hashlib.sha256((root/p).read_bytes()).hexdigest()==digest
s=json.loads((here/'seed_spec.json').read_text())
status={k:s[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=s['head_sha'],
    real_system_mechanisms=['recurrent residual state prediction with measured warm-up',
    'load-dependent hysteresis and inter-section coupling',
    'serial constant-curvature tip kinematics',
    'differentiable multi-step preview control with packet feedback',
    'tendon balance, motor speed, stroke, slew and tool clearance limits'],
    wrong_controls_failed=4,strong_baseline_failed_regimes=sum(v>=2 for v in fail(read('strong_competent_baseline.log'))))
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
