from pathlib import Path
import hashlib,re,json,sys
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
files = sorted(p for p in t.rglob('*') if p.is_file())
bad = r'morshuis|schlarmann|küstner|baumgartner|\bhein\b|\bsdr\b|mind the detail|miccai|semantically diverse|arxiv|biorxiv|doi\b|github|gitlab|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun'
for f in files:
    assert not re.search(bad,f.read_text(),re.I),f
    assert not f.is_symlink()
lines = ['# Public handoff, round 1','', 'All paths below are relative to the task root. SHA-256 covers every environment file plus the prompt and Harbor config. The full task tree passed a text scan for identifying names, provenance, source links, host details and mirrors. No archives or symlinks. The Docker build copies the Python modules and contract only. No identifying material in the blind view.', '', '```']
for f in files:
    p = f.relative_to(t)
    if p.parts[0] in ('environment','instruction.md','task.toml'):
        lines.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(p))
lines.append('```')
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines)+'\n')
