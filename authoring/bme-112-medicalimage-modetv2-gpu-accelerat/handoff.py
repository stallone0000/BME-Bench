from pathlib import Path
import hashlib, re, json, tomllib
base = Path(__file__).resolve().parent
t = base.parents[1]/'tasks'/base.name
files = sorted(f for f in t.rglob('*') if f.is_file())
leak = re.compile(r'modet|haiqiao|zhuoyuan|dong ni|yi wang|wang|shenzhen|medical image analysis|github|gitlab|arxiv|biorxiv|doi\b|10\.1016|103862|2403\.16526|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?:|@.*\.[a-z]{2,3}\b|zax130|aa91fa19|motion decomposition transformer',re.I)
listing = []
for f in files:
    p = str(f.relative_to(t))
    assert not f.is_symlink() and not leak.search(p+'\n'+f.read_text()), p
    if p.startswith('environment/') or p in ('instruction.md','task.toml'):
        listing.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+p)
assert (t/'environment/docker-compose.yaml').read_bytes() == Path(json.loads((base/'seed_spec.json').read_text())['compose_template']).read_bytes()
cfg=tomllib.loads((t/'task.toml').read_text())
assert 'environment' not in cfg['verifier'] and cfg['environment']['gpus']==1
(base/'PUBLIC-HANDOFF.md').write_text(f'''# Public handoff

The {len(listing)} public files are the full build context, instruction and manifest. SHA-256 paths are relative to the task root. Private solution and hidden tests stay out of the build. The workspace contains one interface smoke fixture.

Anonymity review passed. Inspected all {len(files)} task files as UTF-8 text and checked paths and content for the title, paper and method identifiers, author names, venue, contact details, host and account identifiers, clone and mirror URLs and shared absolute paths. Zero provenance or anonymity leaks detected. No archives, symlinks or binary payloads in the task. GPU compose matches the authorized template byte for byte.

```text
'''+ '\n'.join(listing)+'\n```\n')
