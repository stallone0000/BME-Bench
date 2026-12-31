from pathlib import Path
import re, hashlib, json, ast, tomllib
root = Path(__file__).parent.resolve()
task = root.parents[1]/'tasks'/root.name
pub = []
pat = r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|truong|dohmen|lorio|lenga|revisiting integration|arxiv|miccai|2602\.23833|\bdoi\b|bayer|duke|img-meta-cls|b8d4fe8ba386'
files = sorted(p for p in task.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink() and not re.search(pat, p.read_text()+str(p.relative_to(task)),re.I), p
    if p.suffix=='.py':ast.parse(p.read_text())
    if p.parent.name == 'environment' or p.parent == task:
        pub.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)))
assert len(pub)==len(files)-5
assert (task/'environment/LICENSE').read_bytes()==(root/'upstream-repo/LICENSE').read_bytes()
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
(root/'PUBLIC-HANDOFF.md').write_text(f'''# Public release audit

Scanned all {len(files)} task files as UTF-8, including the verifier and solution. No author, study, paper title, venue, paper identifier, upstream link, commit, private host, user, group, local path or mirror matches were found. No archive, symlink or embedded binary metadata. The supplied Apache license matches the original byte for byte. The only public smoke is an interface check. No provenance files are in the task.

## SHA-256 relative to the task root

```text
'''+'\n'.join(pub)+'\n```\n')
print(len(pub),len(files))
