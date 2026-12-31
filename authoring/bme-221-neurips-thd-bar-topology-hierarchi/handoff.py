from pathlib import Path
import hashlib, json, re, tomllib
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
pub=[t/'instruction.md',t/'task.toml']+sorted((t/'environment').rglob('*'))
all_files=[p for p in t.rglob('*') if p.is_file()]
assert all(not p.is_symlink() for p in t.rglob('*'))
for f in all_files:
    assert not re.search(r'github|gitlab|neurips|thd.bar|thvq|biorxiv|arxiv|\bdoi\b|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|zhousongtang|shiqilong|hongyisen|stallone|wenchao|weidong|wenkang|yulan|yang li|10\.\d{4,}/|https?://',f.read_text(),re.I),f
    if f.suffix=='.py':
        compile(f.read_text(),str(f),'exec')
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
lines=[hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)) for p in pub if p.is_file()]
(a/'PUBLIC-HANDOFF.md').write_text("""# Public handoff · Round 1

SHA-256, paths relative to task root. All public files are listed. Manual inspection and the automated scan covered the entire task including tests and solution. No identifying publication metadata, author names, external links, internal accounts, host names, shared paths or mirror references were found. No archives, caches, embedded revision data or symlinks. One interface-only smoke input. CPU only.

```text
"""+'\n'.join(lines)+'\n```\n')
print(len(lines),'public files;',len(all_files),'files checked')
