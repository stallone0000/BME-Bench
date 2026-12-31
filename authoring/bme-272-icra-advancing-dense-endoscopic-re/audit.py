from pathlib import Path
import re
import ast
import tomllib
import hashlib
import json
import os

here = Path(__file__).resolve().parent
os.chdir(here)
seed = json.loads(Path('seed_spec.json').read_text())
task = here.parents[1]/'tasks'/seed['task_id']
env = task/'environment'
tests = task/'tests'
public = [task/'instruction.md', task/'task.toml', *sorted(env.rglob('*'))]
for item in task.rglob('*'):
    assert not item.is_symlink()
    if not item.is_file():
        continue
    data = item.read_text()
    # The hidden results schema identifies the task with its assigned slug.
    if item in (tests/'run_grader.py',tests/'test.sh'):
        data = data.replace(seed['task_id'], '')
    for token in [seed['head_sha'],seed['title'],seed['repo_url'], 'arxiv','biorxiv','doi.org',
                  'github','gitlab','lastbasket','endo2dtam','endo-2dtam','c3vd','icra',
                  'zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata',
                  '/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun',
                  'huang','beilei','long bai','zhen chen','jinlin','zhen li','hongbin','hongliang']:
        assert token.casefold() not in data.casefold(), (item,token)
    if item.suffix=='.py':
        ast.parse(data)
for name in ('renderer.py','engine.py','geometry.py'):
    assert (env/name).read_bytes()==(tests/'trusted_pipeline'/name).read_bytes()
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
assert os.access(task/'solution/solve.sh', os.X_OK)
assert os.access(tests/'test.sh',os.X_OK)
for name in ['paper.txt','paper.pdf','upstream-repo']:
    assert Path(name).is_symlink()
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
defs = {}
for node in ast.parse((tests/'run_grader.py').read_text()).body:
    if isinstance(node,ast.Assign) and isinstance(node.value,ast.Dict):
        defs[node.targets[0].id] = ast.literal_eval(node.value)
for table in ['STARTER_SUBMISSION_SHA256','FROZEN_PIPELINE_SHA256']:
    for name, sha in defs[table].items():
        assert h(env/name) == sha, name
bounds = {k:list(defs[n].values()) for k,n in [('LIMIT','POOLED_LIMITS'),('WORST','REGIME_LIMITS')]}
contract = (env/'CONTRACT.md').read_text()
for i, row in enumerate(contract.strip().splitlines()[-6:]):
    assert list(map(float,row.split('|')[2:4])) == [bounds[k][i] for k in ['LIMIT','WORST']]
print(bounds)
Path('PUBLIC-HANDOFF.md').write_text('''# Public freeze for round 1

SHA-256 paths are relative to the task directory. All public files were inspected as UTF-8. The public files contain no source title, author, venue, source links, identifiers, personal or host identifiers, private paths, mirrors or embedded archives. The build context contains only the CPU workspace and one interface smoke. Fixed operators match the verifier copies. The private verifier retains the assigned task ID in its results schema. Private attribution, controls and run logs stay outside this handoff.

```text
'''+''.join(f'{h(p)}  {p.relative_to(task)}\n' for p in public if p.is_file())+'```\n')
