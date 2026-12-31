from summary import *
import hashlib,re
sys.path.insert(0,str(d.parents[2]/'netbench-public-release/scripts'))
import verify_anonymity_gate as v
hits,stats=v.scan_path(t,max_hits=50)
assert not [h for h in hits if not h.startswith('[TOML_AUTHOR]')], hits
assert 'author_name = "BME-Bench"' in (t/'task.toml').read_text()
for f in t.rglob('*'):
    assert not f.is_symlink()
    if not f.is_file(): continue
    assert not re.search(rb'kutay|ugurlu|akar\b|dogrusoz|gozde|serinagaoglu|IEEE|TBME|PULSE|github|gitlab|arxiv|doi\.org|10\.1109|3501732|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun',f.read_bytes(),re.I),f
files=sorted([t/'task.toml',t/'instruction.md',*(t/'environment').rglob('*')])
with (d/'PUBLIC-HANDOFF.md').open('w') as fd:
    print('''# Public handoff

SHA-256 values relative to the task root. All public files were checked for source attribution, machine identifiers, internal paths, mirror addresses and personal identifiers. No provenance or anonymity leaks found. The full task also passed the shared scanner with the project-specific BME-Bench author schema. There are no archives, symlinks or public case data beyond the one generated interface smoke.

```text''',file=fd)
    for f in files:
        if f.is_file(): print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(t),sep='  ',file=fd)
    print('```',file=fd)
print(stats)
