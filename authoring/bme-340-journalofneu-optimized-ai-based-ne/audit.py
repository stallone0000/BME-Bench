import ast, hashlib, re
from pathlib import Path
import tomllib
from harbor.models.task.task import Task
import json
root=Path('../../tasks')/json.loads(Path('seed_spec.json').read_text())['task_id']
t=Task(str(root))
assert t.config.environment.gpus==0 and t.config.environment.cpus==2
assert t.config.verifier.environment is None
assert t.config.verifier.timeout_sec==600
assert t.config.agent.timeout_sec==3600
print("Harbor OK")
paths=sorted(root.rglob('*'))
pattern=r'Veronese|Moglia|Pecco|Scifo|Mainardi|Cerveri|Ozcelik|Della Rosa|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\b|journal|conference|10\.1088|2412\.13237|optimized ai|optimized two.stage|https?://'
seen=set()
for p in paths:
    assert not p.is_symlink()
    if p.is_dir(): continue
    src=p.read_text()
    assert re.search(pattern,src,re.I) is None, str(p)
    if p.suffix=='.py':
        ast.parse(src)
    if 'environment' in p.parts or p.name in ('instruction.md','task.toml'):
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        assert f'{digest}  {p.relative_to(root)}' in Path('PUBLIC-HANDOFF.md').read_text()
        seen.add(str(p.relative_to(root)))
assert len(seen)==9
print("No matching provenance or host terms. All 9 public hashes OK")
contract=(root/'environment/CONTRACT.md').read_text()
limits=re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',contract)
source=(root/'tests/grade.py').read_text()
assert source.replace('SEED = 2718','SEED = 756291843')==Path('holdout_grade.py').read_text()
for name,lim in zip(('POOL','WORST'),zip(*limits)):
    expected=list(map(float,lim))
    assert len(expected)==5
    assert ast.literal_eval(re.search(rf'^{name} = np.array\((.+)\)',source,re.M)[1])==expected
    assert ast.literal_eval(re.search(rf'^{name.lower()}=(.+)',Path('report.py').read_text(),re.M)[1])==expected
print('All ten limits aligned. Holdout differs only by seed.')
