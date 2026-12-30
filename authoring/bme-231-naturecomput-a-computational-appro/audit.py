from pathlib import Path
from hashlib import sha256
import json, tomllib, ast, re, os
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
s = json.loads((a/'seed_spec.json').read_text())
for key,name in zip(['local_paper_pdf','local_paper_txt','local_repo_dir'],['paper.pdf','paper.txt','upstream-repo']):
    assert (a/name).is_symlink() and (a/name).samefile(s[key])
assert all((t/f).is_file() and os.access(t/f,os.X_OK) for f in ('tests/test.sh','solution/solve.sh'))
cfg = tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
assert cfg['verifier']==dict(timeout_sec=600.0)
assert not (t/'environment/docker-compose.yaml').exists()
assert (t/'environment/Dockerfile').read_text().startswith('FROM '+s['base_image']+'\n')
verify=(t/'tests/verify_blind.py').read_text()
kernel=(t/'environment/column.py').read_bytes()[:2660]
assert sha256(kernel).hexdigest() in verify and kernel.endswith(b'2.5*dW')
contract=(t/'environment/CONTRACT.md').read_text()
thresholds=[[float(z) for z in row.split('|')[2:-1]] for row in contract.splitlines() if row.startswith('| ') and row.endswith(' |') and row.count('|')==7 and row.split('|')[1].strip()!='Regime in batch order']
limits=next(x for x in ast.parse(verify).body if isinstance(x,ast.Assign) and x.targets[0].id=='LIMITS')
assert ast.literal_eval(limits.value.args[0])==thresholds and len(thresholds)==5
assert all(x<sum(c)/4 for x,c in zip(thresholds[-1],zip(*thresholds[:-1])))
pattern=re.compile(r'sacha|tesler|cofre|destexhe|nature computational|s43588|10\.1038|github|gitlab|doi\.org|arxiv|biorxiv|researchsquare|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|molecular mechanisms|nuuria|paper_pipeline|zerlaut|bme-231',re.I)
files=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir():
        continue
    assert p.suffix in ['.txt','.md','.toml','.py','.sh'] or p.name=='Dockerfile'
    data = p.read_text()
    assert not pattern.search(data),p
    if p.suffix=='.py':
        ast.parse(data)
    if p.parent==t or p.parent==t/'environment':
        files.append(p)
entries=re.findall(r'^([0-9a-f]{64})  (.+)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M)
assert sorted(entries)==sorted([(sha256(p.read_bytes()).hexdigest(),str(p.relative_to(t))) for p in files])
print('OK',len(files),'public file hashes, task-wide anonymity, syntax, links, Harbor limits and entry points')
