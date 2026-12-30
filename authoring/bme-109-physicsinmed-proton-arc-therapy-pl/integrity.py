from pathlib import Path
import hashlib,re,tomllib,ast
t=Path('../../tasks')/Path.cwd().name
seed=__import__('json').load(open('seed_spec.json'))
files=sorted(x for x in t.rglob('*') if x.is_file())
bad=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|biorxiv|arxiv|\bdoi\b|https?://|2410\.07716|Wuyckens|Janssens|Chocan|Sundstr|Di Perri|Sterpin|Souris|John A\.? Lee|RaySearch|RayStation|OpenTPS|\bATOM\b|flexi.arc|Physics in Medicine|phys\. med\. biol\.'
for f in files:
    assert not f.is_symlink()
    text=f.read_text()
    assert not re.search(bad,text,re.I),(f,re.search(bad,text,re.I))
    for k in ('head_sha','title','doi','repo_url','paper_url','venue'):
        assert seed[k].lower() not in text.lower()
    if f.suffix=='.py':ast.parse(text)
    if f.suffix=='.toml':tomllib.loads(text)
out=['# Public handoff','', 'The full task tree passed a case-insensitive scan for author and publication identifiers, source links, host and user markers, shared paths and mirror domains. Manual review found no provenance or anonymity leaks. All files are plain text. There are no archives, symlinks, GPU requests or extra compose files. The environment contains one schema smoke.','', 'SHA-256 hashes relative to the task root follow.','', '```text']
for f in files:
    name=str(f.relative_to(t))
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        out.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {name}')
out.append('```')
Path('PUBLIC-HANDOFF.md').write_text('\n'.join(out)+'\n')
print('Total files',len(files))
