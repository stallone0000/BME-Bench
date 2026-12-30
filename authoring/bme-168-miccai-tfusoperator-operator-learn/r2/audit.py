from pathlib import Path
import re,sys,hashlib,json,ast
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
archive=a.parents[1]/'easy-pool'/(a.name+'__round-1')
pattern=re.compile(rb'tfusoperator|Minjee Seo|Haris Ghafoor|Minju Seol|Seonaeng Cho|Kyungho Yoon|MICCAI|arxiv|2608\.01839|https?://|github|gitlab|/data/shared|/home/|zhousongtang|shiqilong|hongyisen|stallone|labdata|tsinghua.edu|spark-7873|a51acc7c|bme-168|bme26-|10\.\d{4,9}/|mirror',re.I)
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
        if name in ['IMMUTABLE_SHA256','EXTENSION_PREFIX','REGIMES']:
            d[name]=ast.literal_eval(stmt.value)
        elif name=='CEILINGS':
            d[name]=ast.literal_eval(stmt.value)
for f,h in d['IMMUTABLE_SHA256'].items():
    assert sha((t/'environment'/f).read_bytes())==h
for f,(n,h) in d['EXTENSION_PREFIX'].items():
    assert sha((t/'environment'/f).read_bytes()[:n])==h
    assert sha((a/'a-controls/r1_winner'/f).read_bytes()[:n])==h
contract=(t/'environment/CONTRACT.md').read_text()
rows=[x for x in contract.splitlines() if x.startswith('|') and len(x.split('|'))==9 and x.split('|')[2].startswith('0.')]
assert {x.split('|')[1]:tuple(map(float,x.split('|')[2:-1])) for x in rows}==d['CEILINGS']
assert [x.split('|')[1] for x in rows]==d['REGIMES']+['Pooled']
assert len(public)==15 and len(rows)==5
for i in range(6): assert d['CEILINGS']['Pooled'][i]<sum(d['CEILINGS'][k][i] for k in d['REGIMES'])/4
assert len(d['IMMUTABLE_SHA256'])==10 and len(d['EXTENSION_PREFIX'])==3
(a/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

The agent receives instruction.md and the environment build context. The ARM64 CPU worker loads the frozen field operator once. Each synthetic phantom supplies one commissioning packet and eight causal updates. All nine drive blocks enter a thermal recurrence. The next trim depends on the true field history. Optical path readings and lagged pressure scans observe complementary aspects of pad motion.

CONTRACT.md defines the interfaces, physics, admissible errors, four regime rows, pooled limits and reverse-session replay. The only public check is a dummy commissioning call. The weights and upstream model modules are unchanged. The MIT notice is retained. The image excludes private tests and solutions. Paths below are relative to the task root.

```text
"""+'\n'.join(public)+'\n```\n')
print('PASS. 15 public artifacts, 10 immutable hashes, 3 prefixes including the recovered winner, exact archive models, bank and license. All 30 limits match. All pooled limits are stricter than mean local limits. Anonymity and syntax scans passed.')
