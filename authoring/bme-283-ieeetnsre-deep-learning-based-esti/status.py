from pathlib import Path
import json
from report import count
spec=json.loads(Path('seed_spec.json').read_text())
o=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,
       repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
       real_system_mechanisms=['quaternion IMU frame conversion and asynchronous foot clock recovery','overlapping sequence inference of bilateral vertical reactions','subject-calibrated stance transfer and load reconstruction under mounting vibration'],
       wrong_controls_failed=4,strong_baseline_failed_regimes=count)
Path('A-STATUS.json').write_text(json.dumps(o,indent=2)+'\n')
