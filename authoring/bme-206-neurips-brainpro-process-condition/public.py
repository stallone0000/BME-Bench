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
caps=[list(map(float,line.strip('|').split('|')[-2:])) for line in doc.splitlines() if re.match(r'^\| (Combined|Shared|Selected|Increment|Features|Seam) ',line)]
test=(t/'tests/run_verifier.py').read_text()
for vals,key in zip(zip(*caps),['CEIL_POOLED','CEIL_REGIME']):
    assert tuple(ast.literal_eval(re.search('^'+key+r' = dict\(zip\(AXIS_NAMES, (.+)\)\)$',test,re.M)[1]))==vals
assert len(caps)==6 and '28 sessions per regime' in doc and 'WINDOWS_PER_REGIME = 28' in test
with (a/'PUBLIC-HANDOFF.md').open('w') as f:
    f.write('''# Round 1 public handoff

The public set consists of the two task entry files and the complete environment tree. Paths below are relative to the task root. The verifier and reference solution are outside the build context. Only smoke.py supplies a public fixture, with two frames for a shape and finiteness check. CONTRACT.md describes the causal frame interface and both limits on each of six losses. The public set is self-contained.

Review of file names and contents found zero paper, author, publication, repository, personal, host, shared-path or mirror leaks under the specified exclusion list. The institutional copyright and license terms remain byte-identical as required. No archive, hidden data, remote dependency, paper link, cache or symlink is included. No GPU slot is requested.

## SHA-256

```text
''')
    for p in public:
        if p.is_file():f.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n')
    f.write('```\n')
