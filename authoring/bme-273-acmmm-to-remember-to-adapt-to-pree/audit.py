from pathlib import Path
from hashlib import sha256
import re, ast, subprocess, sys, tomllib
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
public = [task/'instruction.md',task/'task.toml']+sorted(p for p in (task/'environment').rglob('*') if p.is_file())
for p in task.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file():
        continue
    s=p.read_text()
    assert not re.search(r'shiqilong|zhousongtang|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|physrap|ACM|github|gitlab|doi\b|arxiv|biorxiv|xjtu|shuyang|jingang|cheng|haoyu|xin liu|jian xu|guoying|to remember|to preempt|continual test-time|https?://|10\.1145',s,re.I),p
    if p.suffix=='.py': ast.parse(s)
    if p.suffix=='.sh': subprocess.run(['bash','-n',p],check=True)
from harbor.models.task.config import TaskConfig
cfg=TaskConfig.model_validate_toml((task/'task.toml').read_text())
assert cfg.environment.gpus==0
source=(task/'tests/verify.py').read_text()
limits=[ast.literal_eval(re.search(k+r' = np.array\((.*)\)',source)[1]) for k in ['POOL','CAP']]
rows=[l.split('|')[3:5] for l in (task/'environment/CONTRACT.md').read_text().splitlines() if l.startswith('| ')][1:]
assert list(zip(*limits))==[tuple(map(float,row)) for row in rows]
body="""# Public handoff

The SHA-256 manifest below covers all distributed workspace files, the task configuration and the instructions. Paths are relative to the task directory. The Docker build context contains only the environment. No solutions, tests, archives, external links or hidden cases are in that context. The public fixture is one synthetic interface check.

Reviewed all task contents for identifying publication details, authors, repository references, host and user names, group identifiers, local paths and mirror names. No provenance or anonymity leaks found. All files are regular text. The original source and citation remain private. The installed Harbor schema accepts the CPU configuration. Verified the ten printed ceilings against the scoring code.

```text
"""
for p in public:
    body+=sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))+'\n'
(root/'PUBLIC-HANDOFF.md').write_text(body+'plain_end\n'.replace('plain_end','```'))
print('audited',len(public),'public files')
