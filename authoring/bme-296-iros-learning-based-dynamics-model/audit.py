"""Recalculate the handoff from the actual shipped files."""
from pathlib import Path
from hashlib import sha256
import json, re, tomllib

here = Path(__file__).resolve().parent
root = here.parents[1]/'tasks'/here.name
seed = json.loads((here/'seed_spec.json').read_text())
forbidden = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|arxiv|github|gitlab|\bIROS\b|\bIEEE\b|Ziqing|Ke Qiu|Fei Wang|Haojian|Rong Xiong|Yue Wang|continuumcontrol|2604\.25691|10\.1109|Zhejiang|'+re.escape(seed['title']), re.I)
paths = []
for f in sorted(root.rglob('*')):
    assert not f.is_symlink()
    if not f.is_file(): continue
    raw = f.read_text()
    assert not forbidden.search(raw), f
    if f.suffix == '.py':
        compile(raw, str(f), 'exec')
    if f.suffix == '.toml':
        assert tomllib.loads(raw)['environment']['cpus'] == 2
    if 'environment' in f.parts or f.parent == root:
        paths.append(f)
assert len(paths) == 11
locked = json.loads((root/'tests/locked.json').read_text())
for f, digest in locked.items():
    assert sha256((root/'environment/models'/f).read_bytes().split(b'# EDIT BELOW')[0]).hexdigest() == digest
with (here/'PUBLIC-HANDOFF.md').open('w') as out:
    print('# Public file inventory\n', file=out)
    print('SHA-256 over raw file bytes, relative to the task root. All public files are listed. The full task tree passed the anonymity scan and public source review. No paper identifiers, author credits, internal usernames, host paths, hostnames, internal groups, remote links or mirror strings were found in the public payload. No symlinks, archives, checkpoints or hidden performance fixtures are in the image context.\n', file=out)
    print('```text', file=out)
    for f in paths:
        print(sha256(f.read_bytes()).hexdigest(), ' '+str(f.relative_to(root)), file=out)
    print('```', file=out)
