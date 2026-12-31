from pathlib import Path
import hashlib, json, re
from make_report import base,seed,task,double,bad,controls
for c in [*controls,'dev1','dev2']:
    assert float((base/'logs'/c/'reward.txt').read_text())==int(c.startswith('dev'))
files=set()
for h,p in re.findall(r'^(\w{64})  (.*)$',(base/'PUBLIC-HANDOFF.md').read_text(),re.M):
    assert hashlib.sha256((task/p).read_bytes()).hexdigest()==h
    files.add(task/p)
assert files==set([task/'instruction.md',task/'task.toml',*task.joinpath('environment').iterdir()])
assert all(v>limit for v,limit in zip([bad[controls[-1]]['pooled'][i] for i in (1,3,4,5)],[3.39,.307,8.62,.254]))
out=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['60 Hz forearm EMG envelope decoding','Private synchronous client updates and decoder aggregation','Assisted cross-subject calibration','Delayed closed-loop cursor integration with fatigue and unstable contacts','Weight dispersion and velocity safety constraints'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=double)
(base/'A-STATUS.json').write_text(json.dumps(out,indent=2)+'\n')
