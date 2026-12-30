from pathlib import Path
from summarize import *
import subprocess,json
subprocess.run([sys.executable,'-B','audit.py'],check=True)
report=subprocess.check_output([sys.executable,'-B','report.py'],text=True)
for name in ['oracle1','oracle2','fresh1','fresh2']:
    assert all(.15<1-u/v<.24 for u,v in zip(take(name)[0],limits(),strict=True))
(a/'A-REPORT.md').write_text(report+'''
## Reproduction

Harbor 0.28.0 parsed the task with the requested 2 CPUs, 4096 MB, 8192 MB storage, zero GPUs, 3600 s agent budget and 600 s verifier budget. Tests were run directly in the development image. From the private authoring directory, use `./run build` and `./trials oracle1 oracle2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline joint_refit`. The fresh tests are a temporary private copy with one seed substitution. Each invocation runs in a clean container. Remove only the tagged development image after testing.
''')
seed=json.loads((a/'seed_spec.json').read_text())
status={'status':'ready_for_b',**{k:seed[k] for k in ('task_id','subdomain','stack')},
 'gpu_required':False,'repo_url':seed['repo_url'],'commit_sha':seed['head_sha'],
 'real_system_mechanisms':['Paired RNA and chromatin latent diffusion trajectories','Shared sparse support for bidirectional attention across noise levels','Local derivative preservation with independent autograd replay','RNA library and binary accessibility likelihood decoding'],
 'wrong_controls_failed':5,'strong_baseline_failed_regimes':12}
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
