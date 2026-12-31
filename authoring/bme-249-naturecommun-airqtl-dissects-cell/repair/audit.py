"""Offline audit of the public surface and frozen verifier."""
from pathlib import Path
import hashlib, json, os, re, subprocess, tomllib
root = Path(__file__).resolve().parent
a = root.parent
t = a.parents[1] / 'tasks' / a.name
def hashes(path):
    return {l.split()[1]:l.split()[0] for l in path.read_text().splitlines() if re.match('^[0-9a-f]{64}  ',l)}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
old, new = hashes(root/'before.sha256'),hashes(root/'frozen.sha256')
assert {p for p,h in old.items() if new[p]!=h} == {'solution/prepare.py'}
assert digest(root/'original.py') == old['solution/prepare.py']
public = hashes(a/'PUBLIC-HANDOFF.md')
assert len(public)==8 and public=={k:v for k,v in new.items() if not k.startswith(('tests/','solution/'))}
scan = re.compile(r'airqtl|grnlab|wang\b|lingfei|nature|communications|10\.1038|10\.1101|biorxiv|arxiv|github|gitlab|https?://|/data/shared|/home/|hongyisen|shiqilong|zhousongtang|stallone|spark-7873|labdata|hf-mirror|modelscope|bme-249|jms\b|pypi\.tuna|mirrors\.tuna|tsinghua|aliyun|copyright|license',re.I)
actual={}
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        text = f.read_text()
        name = str(f.relative_to(t))
        assert '\0' not in text and not scan.search(name+'\n'+text),name
        actual[name] = digest(f)
assert actual==new
assert all(os.access(t/p,os.X_OK) for p in ('solution/solve.sh','tests/test.sh'))
print('Anonymous files',len(actual),'public hashes',len(public),'only solution/prepare.py differs')
seed=json.loads((a/'seed_spec.json').read_text())
for path,key in [('paper.pdf','local_paper_pdf'),('paper.txt','local_paper_txt'),('upstream-repo','local_repo_dir')]:
    assert (a/path).is_symlink() and (a/path).resolve()==Path(seed[key])
repo=(a/'upstream-repo').resolve()
git=['git','-c',f'safe.directory={repo}','-C',str(repo)]
assert subprocess.check_output(git+['rev-parse','HEAD']).decode().strip()==seed['head_sha']
for module in ['kinship.py','heritability.py']:
    protected = (t/'environment'/module).read_bytes().split(b'# --- extension ---')[0].rstrip()
    src = subprocess.check_output(git+['show','HEAD:src/airqtl/'+module])
    assert protected in src
    print(module,len(protected),'bytes match', seed['head_sha'])
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['verifier']==dict(timeout_sec=600) and meta['agent']==dict(timeout_sec=3600)
assert meta['environment']==dict(cpus=2,gpus=0,memory_mb=4096,storage_mb=8192)
assert meta['metadata']==dict(author_name='BME-Bench',difficulty='hard',category='T05_CSB')
print('Configuration verified')
