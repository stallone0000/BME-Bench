from check import a,t,cfg
import hashlib, re, tomllib, ast
files = sorted(p for p in t.rglob('*') if p.is_file())
bad = re.compile(r'hemopic|miccai|yi-chen|peirong|\b(lee|liu)\b|github|gitlab|arxiv|biorxiv|doi\b|jhuldr|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|2607\.08799|771c25bea6',re.I)
public = []
for f in files:
    assert not f.is_symlink()
    rel = str(f.relative_to(t))
    s = f.read_text()
    assert not bad.search(s+'\n'+rel),rel
    if f.suffix=='.py': ast.parse(s)
    if rel.startswith('environment/') or rel in ('instruction.md','task.toml'):
        public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+rel)
conf=tomllib.loads((t/'task.toml').read_text())
assert conf['environment']['gpus']==0 and conf['verifier']==dict(timeout_sec=900.0)
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
text=(t/'environment/CONTRACT.md').read_text().split('| Limit |')[-1]
assert [[float(n) for n in s.split('|')[2:-1]] for s in text.splitlines()[2:]]==[cfg['POOL']]+cfg['CAPS']
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

Paths are relative to the task root. The list covers all environment files plus both task descriptors. SHA-256 checksums follow.

```
'''+'\n'.join(public)+'''
```

Checked the full task tree, including tests and solution, for the paper identity, personal names, article identifiers, repository URLs, host identifiers, internal groups, absolute shared paths and mirror strings. No prohibited matches. The required institutional MIT notice is intact. All deliverables are plain text. There are no archives, private provenance files, source links, hidden fixtures or answers in the public build context. The contract thresholds match the verifier numerically. The task runs on CPU and ships one shape-only smoke check.
''')
print('audited',len(files),'public',len(public))
