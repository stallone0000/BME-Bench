from pathlib import Path
import re, hashlib, json
seed = json.loads(Path('seed_spec.json').read_text())
base = Path('../../tasks')/seed['task_id']
pattern = r'PSG[-_ ]MAE|Yifei|Qi Liu|Fuli Min|Honghao|scut|github|arxiv|ieee|10\.1109|TNSRE|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|biorxiv|https?://'
files = []
for file in sorted(base.rglob('*')):
    assert not file.is_symlink()
    if file.is_dir():
        continue
    s = file.read_text()
    assert not re.search(pattern,s,re.I), file
    if file.suffix == '.py' or file.suffix == '.inc':
        if file.suffix=='.inc':
            s = 'class Temporary:\n'+s
        compile(s,str(file),'exec')
    relative = file.relative_to(base)
    if relative.parts[0] in ['environment','instruction.md','task.toml']:
        files.append(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+str(relative))
Path('PUBLIC-HANDOFF.md').write_text('''# Public file manifest

All environment files, the instruction and task metadata are listed below relative to the task root. SHA-256 of the exact file bytes was checked after the final build. The full task tree was reviewed for provenance and anonymity leaks. No paper title, method identifier, author, venue, persistent paper ID, repository URL, host identity, private shared path or mirror reference was found. No archives, symlinks or binary attachments are shipped. The only public fixture is the single-epoch smoke check. CPU only.

```text
'''+ '\n'.join(files)+'\n```\n')
