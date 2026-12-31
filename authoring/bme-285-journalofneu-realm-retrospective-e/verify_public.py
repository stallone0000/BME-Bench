from pathlib import Path
import hashlib,sys,re
from harbor.models.task.task import Task
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
cfg=Task(t).config
assert cfg.environment.gpus==0 and cfg.verifier.environment is None
assert cfg.verifier.timeout_sec==600 and cfg.agent.timeout_sec==3600
table=re.findall(r'^\| [^|]+ \| ([0-9.]+) \| ([0-9.]+) \|$',(t/'environment/CONTRACT.md').read_text(),re.M)
assert len(table)==6
grade=(t/'tests/grade.py').read_text()
for k,vals in zip(['LIMITS','CAPS'],zip(*table)):
    assert k+' = np.array(['+', '.join(vals)+'])' in grade
for path in (t/'tests').iterdir():
    left=path.read_bytes()
    right=(a/'blind'/path.name).read_bytes()
    assert re.sub(rb'SEED = \d+',b'',left)==re.sub(rb'SEED = \d+',b'',right)
pub=sorted([*t.joinpath('environment').rglob('*'),t/'instruction.md',t/'task.toml'])
for p in pub:
    if p.is_file():
        assert f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}' in (a/'PUBLIC-HANDOFF.md').read_text()
print('Harbor schema, CPU, timeout, thresholds, blind suite diff and public hashes OK')
