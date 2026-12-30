from pathlib import Path
import re,sys,hashlib,json,ast
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
archive=a.parents[1]/'easy-pool'/(a.name+'__round-0')
pattern=re.compile(rb'tfusoperator|Minjee Seo|Haris Ghafoor|Minju Seol|Seonaeng Cho|Kyungho Yoon|MICCAI|arxiv|2608\.01839|https?://|github|gitlab|/data/shared|/home/|zhousongtang|spark-7873|a51acc7c|bme-168|bme26-|10\.\d{4,9}/|mirror',re.I)
public=[]
sha=lambda b:hashlib.sha256(b).hexdigest()
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    rel=p.relative_to(t)
    b=p.read_bytes()
    assert not pattern.search(b),(rel,pattern.search(b))
    if p.suffix=='.py':
        ast.parse(b)
    if rel.parts[0] in ['environment','task.toml','instruction.md']:
        public.append(sha(b)+'  '+str(rel))
    if rel.parts[0]=='environment' and p.name not in ('CONTRACT.md','run.py','smoke.py'):
        assert (archive/rel).read_bytes()==b
assert (t/'environment/models/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
s=(t/'tests/verify.py').read_text()
d={}
for stmt in ast.parse(s).body:
    if isinstance(stmt,ast.Assign) and isinstance(stmt.targets[0],ast.Name):
        name=stmt.targets[0].id
        if name in ['IMMUTABLE_SHA256','EDITABLE_PREFIX','REGIMES']:
            d[name]=ast.literal_eval(stmt.value)
        elif name=='LIMITS':
            d[name]=ast.literal_eval(stmt.value.args[0])
for f,h in d['IMMUTABLE_SHA256'].items():
    assert sha((t/'environment'/f).read_bytes())==h
for f,(n,h) in d['EDITABLE_PREFIX'].items():
    assert sha((t/'environment'/f).read_bytes()[:n])==h
    assert sha((a/'a-controls/r0_winner'/f).read_bytes()[:n])==h
contract=(t/'environment/CONTRACT.md').read_text()
rows=[x for x in contract.splitlines() if x.startswith('|') and len(x.split('|'))==9 and x.split('|')[2].startswith('0.')]
assert [list(map(float,x.split('|')[2:-1])) for x in rows]==d['LIMITS']
assert [x.split('|')[1].lower() for x in rows]==[x[0] for x in d['REGIMES']]+['pooled']
assert len(public)==15
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 1 public handoff

The agent receives instruction.md and the environment build context. The task uses the ARM64 CPU image. Smoke covers only the commissioning interface with dummy readings. CONTRACT.md specifies the causal packet order, the physical model, the returned fields, all tolerances, the six regime limits per metric and the pooled limits. The image contains the frozen network and weights. The solution and private tests remain outside the build context.

The public surface passed the identifier and path scan, including the weight bytes. The original institutional MIT notice is retained. All paths below are relative to the task root.

```text
'''+'\n'.join(public)+'\n```\n')
print('PASS 15 public artifacts, 9 immutable hashes, 3 prefixes including winner, archive model identity, license, all 42 limits, anonymity, syntax.')
