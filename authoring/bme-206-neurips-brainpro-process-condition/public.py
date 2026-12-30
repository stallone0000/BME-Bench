from pathlib import Path
import hashlib,re,tomllib,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
e=t/'environment'
public=sorted(list(e.rglob('*'))+[t/'instruction.md',t/'task.toml'])
spec=tomllib.loads((t/'task.toml').read_text())
assert 'environment' not in spec['verifier']
assert spec['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
assert not (e/'docker-compose.yaml').exists()
assert (e/'LICENSE-CBCR').read_bytes()==(a/'upstream-repo/LICENSE-CBCR').read_bytes()
scan=r'brainpro|yi ding|muyun|weibang|shuailei|xinliang|chenyu|shanglin|yong li|cuntai|neurips|ding yi|ctguan|nanyang|ntu\.|shanghai|arxiv|biorxiv|2509\.22050|\bdoi\b|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|776d73ef'
for p in t.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file():continue
    assert not re.search(scan,str(p.relative_to(t))+'\n'+p.read_text(),re.I),p
    if p.suffix=='.py': ast.parse(p.read_text())
doc=(e/'CONTRACT.md').read_text()
caps=[list(map(float,line.strip('|').split('|')[-2:])) for line in doc.splitlines() if re.match(r'^\| (Combined|Slow|Rebound|Increment|Features|Seam) ',line)]
test=(t/'tests/grade.py').read_text()
constants={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(test).body
           if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
           and n.targets[0].id in ('AXES','CEILINGS_POOLED','CEILINGS_REGIME','SESSIONS_PER_REGIME')}
for vals,key in zip(zip(*caps),['CEILINGS_POOLED','CEILINGS_REGIME']):
    assert tuple(constants[key][axis] for axis in constants['AXES'])==vals
assert len(caps)==6 and '20 sessions per regime' in doc and constants['SESSIONS_PER_REGIME']==20
with (a/'PUBLIC-HANDOFF.md').open('w') as f:
    f.write('''# Round 2 public handoff

The public set consists of the two task entry files and the complete environment tree. Paths below are relative to the task root. The verifier and reference solution are outside the build context. Only smoke.py supplies a public fixture, with two frames for a shape and finiteness check. CONTRACT.md describes the causal frame interface, switched inputs, cable pickup, electrode rebound, DC feedback and both limits on each of six losses. A successful run covers all 240 sessions. The metadata tuple is set before each recover call. The reference clock, gain placement, two prehistory samples and the current crossbar convention apply even across a switch. The public set is self-contained.

Review of file names and contents found zero paper, author, publication, repository, personal, host, shared-path or mirror leaks under the specified exclusion list. The institutional copyright and license terms remain byte-identical as required. No archive, hidden data, remote dependency, paper link, cache or symlink is included. No GPU slot is requested.

## SHA-256

```text
''')
    for p in public:
        if p.is_file():f.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n')
    f.write('```\n')
