from pathlib import Path
import ast, hashlib, re, tomllib
root=Path(__file__).resolve().parent
task=root.parents[1]/"tasks"/root.name
public=[]
for p in sorted(task.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    name=p.relative_to(task).as_posix()
    data=p.read_text()
    pattern=r'(?i)rhythmmamba|mamba|bochao|zizheng|xiaocheng|huimin|\b(zou|guo|aaai|ieee|acm|embc)\b|arxiv|biorxiv|doi\b|github|gitlab|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|2404\.06483|1533ad21'
    m=re.search(pattern,name+'\n'+data)
    assert not m, (name,m)
    if p.suffix=='.py': ast.parse(data)
    if p.suffix=='.toml':
        meta=tomllib.loads(data)
        assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
    if name.startswith('environment/') or name in ('task.toml','instruction.md'):
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name)
assert len(public)==7
(root/'PUBLIC-HANDOFF.md').write_text("""# Public file manifest

SHA-256 from the task root. All public files are listed below. Reviewed the task text, code, Docker build context, configuration and filenames. The task tree has no bundled archives, identifying citations, paper or repository names, source links, private filesystem paths, host or account identifiers, group names or mirror addresses. The only fixture is the schema smoke. Private tests and the reference are excluded from the build context. Retain the accompanying source notices in the private distribution record.

```text
"""+'\n'.join(public)+'\n```\n')
print('Scanned task files and hashed',len(public),'public files.')
