from pathlib import Path
import ast,hashlib,re,tomllib
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
contract=(t/'environment/CONTRACT.md').read_text()
pub=sorted(list((t/'environment').iterdir())+[t/'instruction.md',t/'task.toml'])
pattern=re.compile(r'fireants|rohitrango|Rohit|Jena|Pratik|Chaudhari|James C|nature.?commun|arxiv|biorxiv|10\.1038|s41467|2404\.01249|github|gitlab|shiqilong|hongyisen|zhousongtang|labdata|mirrors?\.|hf-mirror|spark-7873|/home/|/data/shared|tsinghua|modelscope|adaptive riemannian|round[ -]?[012]',re.I)
for path in t.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        assert not pattern.search(path.read_text()), path
        if path.suffix=='.py': ast.parse(path.read_text())
assert len(pub)==9
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==1
g=(t/'tests/hidden_grader.py').read_text()
v={}
for node in ast.parse(g).body:
    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
        try: v[node.targets[0].id]=ast.literal_eval(node.value)
        except ValueError: pass
for name,path in [('SENSOR','sensor.py'),('REG_PREFIX','registration.py')]:
    b=(t/'environment'/path).read_bytes()
    if name=='REG_PREFIX':
        b=b[:v['REG_PREFIX_LEN']]
        assert b.endswith(v['REG_MARKER'])
    assert hashlib.sha256(b).hexdigest()==v[name+'_SHA256']
limits=v['LIMITS']
table=[line.strip(' |').split('|') for line in contract.splitlines() if line.startswith('| ') and line.count('|')==8 and 'µm' not in line]
assert len(table)==len(limits)==7
for row,(scope,lim) in zip(table,limits.items()):
    assert row[0].strip().lower().replace(' ','_')==scope
    assert [float(x) for x in row[1:]]==list(lim.values())
for k in 'ABCDEF':
    assert limits['pooled'][k]<sum(row[k] for scope,row in limits.items() if scope!='pooled')/6
for (s,n,k),m in zip(v['SCHEDULE'],[8,12,16]):
    assert f'|{s}|{n}|{k}|{m}D|' in contract
hand='''# Blind handoff for Round 2

Only the nine files below belong in the public package. Use a neutral directory name and keep the assigned identifier, tests, solution and authoring materials private.

The single GPU task uses the fixed local correlation loss. Read the acquisition order and all acceptance rules in `environment/CONTRACT.md`. Each calibration sees a growing prefix of the same two lists. Both detector slopes use normalized lateral coordinates at the moving point. Matrix motion affects the links, while the desired maps follow tissue. The last callback scores genuine-link probabilities. All six acquisition regime ceilings and the pooled ceilings apply. The smoke checks only the GPU interface.

## Public SHA-256 manifest

```text
'''
for p in pub:
    hand+=f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n'
(a/'PUBLIC-HANDOFF.md').write_text(hand+'```\n')
print('Public inventory, anonymity scan, schedule, digests, all 42 limits and six nonredundant pooled gates checked.')
