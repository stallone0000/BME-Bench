from report import *
from pathlib import Path
import subprocess
subprocess.run(['python3','audit.py'],check=True)
for log in runs:
    full=(a/(log['file']+'.log')).read_text()
    for key in ('pooled margins','worst margins'):
        v=vec(full,key)
        assert len(v)==5 and all(.15<=x<=.24 for x in v), (key,v)
assert 'fail counts [ 0  8 12  0  0] regimes 12' in (a/'strong_competent_baseline.log').read_text()
assert 'AssertionError: Safety' in (a/'decoupled_or_static.log').read_text()
for c in ('nop','standalone_bypass'):
    assert 'NotImplementedError' in (a/(c+'.log')).read_text()
assert 'Interface OK' in (a/'standalone_bypass.log').read_text()
assert '0.240' in (t/'environment/CONTRACT.md').read_text()
s=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,
            repo_url=s['repo_url'],commit_sha=s['head_sha'],
            real_system_mechanisms=['3D scribble-conditioned normalized prototype propagation','CT watershed and Sobel-Gaussian boundary guidance','dual-resolution target and organ attention with constrained dose spread','DVH coverage, homogeneity and organ-tail scoring'],
            wrong_controls_failed=4,strong_baseline_failed_regimes=12)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
