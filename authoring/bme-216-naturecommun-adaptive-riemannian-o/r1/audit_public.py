from pathlib import Path
import ast,hashlib,re,tomllib
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
contract=(t/'environment/CONTRACT.md').read_text()
pub=sorted(list((t/'environment').iterdir())+[t/'instruction.md',t/'task.toml'])
pattern=re.compile(r'fireants|rohitrango|Rohit|Jena|Pratik|Chaudhari|James C|nature.?commun|arxiv|biorxiv|10\.1038|s41467|2404\.01249|github|gitlab|shiqilong|hongyisen|zhousongtang|labdata|mirrors?\.|hf-mirror|spark-7873|/home/|/data/shared|tsinghua|modelscope|adaptive riemannian|round[ -]?[01]',re.I)
for path in t.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        assert not pattern.search(path.read_text()), path
        if path.suffix=='.py': ast.parse(path.read_text())
assert len(pub)==9
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==1
v=(t/'tests/verify_bme216.py').read_text()
scope={}
exec(v[v.index('EXPECTED_SENSOR'):v.index('@dataclass')],scope)
for name,path in [('SENSOR','sensor.py'),('REG_PREFIX','registration.py')]:
    b=(t/'environment'/path).read_bytes()
    if name=='REG_PREFIX':
        b=b[:scope['EXPECTED_REG_PREFIX_LEN']]
        assert b.endswith(scope['EDITABLE_MARKER'])
    assert hashlib.sha256(b).hexdigest()==scope['EXPECTED_'+name+'_SHA256']
limits=[scope['POOLED_LIMITS'],*scope['REGIME_LIMITS']]
table=[line.strip(' |').split('|')[1:] for line in contract.splitlines() if line.startswith('| ') and line.count('|')==8 and 'µm' not in line]
assert len(table)==len(limits)
for numbers,lim in zip(table,limits):
    assert [float(x) for x in numbers]==list(lim.values())
assert list(scope['EXPOSURES'])==[line.split('|')[1].strip() for line in contract.splitlines() if line.startswith('| ') and line.count('|')==8 and 'µm' not in line][1:]
import verify_locks
for s,n,k in scope['SCHEDULE']:
    assert f'|{s}|{n}|{k}|' in contract
hand='''# Blind handoff for Round 1

The public package contains the task text, resource declaration and GPU workspace listed below. Use a neutral directory name. Keep the assigned identifier, evaluation files, solution and authoring materials outside the agent workspace.

The executable interface and acceptance criteria are in `environment/CONTRACT.md`. The single smoke checks only the extension interface. The scanner offsets are in native units at all three acquisition levels. Tissue displacements use the current resolution. Both coordinate systems enter localization scoring. Pooled limits and all five regime rows are mandatory.

## Public SHA-256 manifest

```text
'''
for p in pub:
    hand+=f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n'
(a/'PUBLIC-HANDOFF.md').write_text(hand+'```\n')
print('Public inventory, anonymity, schedule, digest checks and all 36 gates match. All 6 pooled limits are independently binding.')
