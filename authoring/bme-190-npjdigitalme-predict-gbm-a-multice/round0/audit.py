"""Reproducible public bundle checks and content manifest."""
from pathlib import Path
import hashlib, re, tomllib, json, ast, subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=json.loads((a/'seed_spec.json').read_text())
files=sorted(p for p in t.rglob('*') if p.is_file())
pattern='|'.join([re.escape(s['title']),re.escape(s['doi']),re.escape(s['venue']),re.escape(s['head_sha']),r'arxiv|biorxiv|10\.1038|github|gitlab|predict[-_ ]?gbm|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|zimmer|weidner|balcerak|kofler|krupa|ezhov|cepeda|zhang|lowengrub|menze|wiestler|2509\.13360'])
public=[]
for p in files:
    assert not p.is_symlink()
    match=re.search(pattern,p.read_text(),re.I)
    assert not match,(p,match)
    if p.suffix=='.py':
        ast.parse(p.read_text())
    if p.suffix=='.sh':
        subprocess.run(['bash','-n',str(p)],check=True)
        assert p.stat().st_mode & 0o111
    if p.is_relative_to(t/'environment') or p.parent==t:
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
m=tomllib.loads((t/'task.toml').read_text())
assert m['environment']['gpus']==0 and 'environment' not in m['verifier']
assert (t/'environment/LICENCE').read_bytes()==(a/'upstream-repo/LICENCE').read_bytes()
assert (a/'holdout.py').read_text()==(t/'tests/verify.py').read_text().replace('SEED = 9261','SEED = 417596082')
(a/'PUBLIC-HANDOFF.md').write_text('''# Public bundle

SHA-256 from the task root. This includes all environment files, the instruction and task configuration. The only public fixture is the synthetic interface check. CPU only.

The full task tree was scanned case-insensitively for paper, author, venue, repository, identifier, host, account, group, local path and mirror leaks. Zero matches. No archives, symbolic links, embedded metadata files or model weights in the task. The upstream Apache licence with institutional notice is intact. All paper and repository attribution is private.

```text
'''+'\n'.join(public)+'\n```\n')
print(len(files),'checked,',len(public),'public hashes')
