from pathlib import Path
import re,hashlib
root=Path.cwd()
files=sorted(p for p in root.rglob('*') if not p.is_dir())
assert not any(p.is_symlink() for p in root.rglob('*'))
pattern=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|radarode|zhang|runwei|lingxiao|yutao|eng gee|rui yang|ieee|\btmc\b|arxiv|doi:|2408\.01672|7ac6a7f|github|gitlab|https?://|zyy0844|millimeter.wave radar'
manifest=[]
public=[]
for p in files:
    rel=str(p.relative_to(root))
    assert not re.search(pattern,rel+'\n'+p.read_text(),re.I),rel
    line=hashlib.sha256(p.read_bytes()).hexdigest()+'  '+rel+'\n'
    manifest.append(line)
    if rel.startswith('environment/') or rel in ('instruction.md','task.toml'):public.append(line)
out=Path(__file__).resolve().parent
(out/'freeze.sha256').write_text(''.join(manifest))
(out/'public.sha256').write_text(''.join(public))
print(len(public),len(files))
