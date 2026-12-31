from pathlib import Path
from hashlib import sha256
import re, ast, subprocess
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
source = (task/'tests/phantom.py').read_text()
values = {stmt.targets[0].id: ast.literal_eval(stmt.value)
          for stmt in ast.parse(source).body if isinstance(stmt, ast.Assign)
          and stmt.targets[0].id in ('POOLED_CEILINGS', 'REGIME_CEILINGS')}
rows = [line.split('|') for line in (task/'environment/CONTRACT.md').read_text().splitlines()
        if line.startswith('| ')][1:]
assert len(rows) == 5
for _, name, _, pool, cap, _ in rows:
    key = name.strip().lower()
    assert values['POOLED_CEILINGS'][key] == float(pool)
    assert values['REGIME_CEILINGS']['gain_adj' if key == 'gain' else key] == float(cap)
for row in (root/'repair/original.sha256').read_text().splitlines():
    digest, name = row.split()
    if name == 'tests/phantom.py':
        old = (root/'repair/original_phantom.py').read_bytes()
        assert sha256(old).hexdigest() == digest
        assert old.split(b'REGIME_SPECS =',1)[1] == source.encode().split(b'REGIME_SPECS =',1)[1]
    else:
        assert sha256((task/name).read_bytes()).hexdigest() == digest
body="""# Public handoff

The SHA-256 manifest below covers all distributed workspace files, the task configuration and the instructions. Paths are relative to the task directory. The Docker build context contains only the environment. No solutions, tests, archives, external links or hidden cases are in that context. The public fixture is one synthetic interface check.

Reviewed all task contents for identifying publication details, authors, repository references, host and user names, group identifiers, local paths and mirror names. No provenance or anonymity leaks found. All files are regular text. The original source and citation remain private. The installed Harbor schema accepts the CPU configuration. Verified the ten printed ceilings against the scoring code.

```text
"""
for p in public:
    body+=sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))+'\n'
(root/'PUBLIC-HANDOFF.md').write_text(body+'plain_end\n'.replace('plain_end','```'))
print('audited',len(public),'public files')
# Keep grading changes auditable. The only mutable grader data are limits.
old = (root/'repair/original_phantom.py').read_text()
assert old.split("POOLED_CEILINGS =")[0] == source.split("POOLED_CEILINGS =")[0]
for stmt in ast.parse(old).body:
    if isinstance(stmt, ast.Assign) and stmt.targets[0].id in values:
        after = values[stmt.targets[0].id]
        before = ast.literal_eval(stmt.value)
        assert before.keys() == after.keys()
        assert all(v > 0 for v in after.values())
        for key in before:
            if after[key] > before[key]:
                print('Increased ceiling', stmt.targets[0].id, key, before[key], '->', after[key])
for name in ('stress', 'fresh', 'validation', 'unseen', 'holdback', 'blind', 'confirmation'):
    suite = root/'repair'/name
    main, probe = (suite/'seed').read_text().split()
    for p in (task/'tests').iterdir():
        baseline = p.read_text()
        if p.name == 'phantom.py':
            baseline = baseline.replace('base_seed=741900','base_seed='+main).replace('base_seed=918273','base_seed='+probe)
            if name in ('stress', 'validation', 'unseen', 'holdback', 'blind', 'confirmation'):
                baseline += (root/'repair/match_template').read_text().replace('SEED',main).replace(
                    'TARGETS',(root/'repair/strata.json').read_text().strip())
                assert (suite/'strata.py').read_bytes() == (root/'repair/strata.py').read_bytes()
        assert (suite/p.name).read_text() == baseline
print('verified all suites and original verifier diff')
