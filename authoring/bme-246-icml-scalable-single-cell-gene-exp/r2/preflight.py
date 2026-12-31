import ast,hashlib,json,re,tomllib
from pathlib import Path
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
old=a.parents[1]/'easy-pool'/(a.name+'__round-1')
def public(t):
    return sorted([t/'instruction.md',t/'task.toml',*(t/'environment').iterdir()])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
docs=public(t)
assert len(docs)==10
for p in docs:
    if p.name not in ('instruction.md','task.toml','CONTRACT.md'):
        assert p.read_bytes()==(old/p.relative_to(t)).read_bytes()
    assert not re.search(r'shiqilong|spark-7873|/data/|/home/|arxiv|github|scldm|ICML|http[s]?://|hf-mirror|modelscope|Palla|bme-246|easy-pool',p.read_text(),re.I)
    print(p.relative_to(t),sha(p))
model=tomllib.loads((t/'task.toml').read_text())
contract=(t/'environment/CONTRACT.md').read_text()
assert str(int(model['verifier']['timeout_sec']))+' seconds' in contract
assert model['environment']['cpus']==2 and model['environment']['gpus']==0
vals={}
for stmt in ast.parse((t/'tests/verify.py').read_text()).body:
    if isinstance(stmt,ast.Assign) and isinstance(stmt.targets[0],ast.Name):
        try: vals[stmt.targets[0].id]=ast.literal_eval(stmt.value)
        except ValueError: pass
for f,h in vals['EXPECTED_UNCHANGED_SHA256'].items():
    assert sha(t/'environment'/f)==h
assert vals['FIELDS_PER_REGIME']==192 and vals['MAX_RSS_MIB']==2048
for label,limits in vals['CEILINGS'].items():
    row,=[line for line in contract.splitlines() if line.startswith('| '+label+' |')]
    assert list(map(float,row.split('|')[2:-1]))==limits
    assert limits==json.loads((r/'limits.json').read_text())[label]
for line in (r/'frozen.sha256').read_text().splitlines():
    h,name=line.split()
    assert sha(t/name)==h
print('PASS. All public checks, frozen files and 30 ceilings agree.')
(a/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

Use only the public files below for the blind review. This single CPU task reconstructs physical cells from two buffered readouts using the supplied frozen decoder and count head. The contract specifies packet addressing, index conventions, scoring populations, separate regime and pooled ceilings, stability checks and resource limits. The public smoke check uses one twelve-cell format fixture. The original MIT notice remains intact.

SHA-256 digests use task-relative paths.

```text
"""+''.join(f'{sha(p)}  {p.relative_to(t)}\n' for p in docs)+'```\n')
