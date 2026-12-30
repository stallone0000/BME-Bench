from pathlib import Path
import re, hashlib, json
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
seed=json.loads((A/'seed_spec.json').read_text())
files=sorted(f for f in T.rglob('*') if f.is_file())
deny=r'protmamba|mamba|bioinformatics|sgarbossa|malbranke|bitbol|damiano|cyril|anne-florence|btaf348|595730|10\.1093|10\.1101|huggingface|zenodo|doi\b|biorxiv|arxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun'
public=[]
for f in files:
    assert not f.is_symlink() and not re.search(deny,str(f.relative_to(T))+'\n'+f.read_text(),re.I),f
    if f.relative_to(T).parts[0] in ('environment','instruction.md','task.toml'):
        public.append(f)
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
(A/'PUBLIC-HANDOFF.md').write_text((A/"round2public.inc").read_text()+f"""All {len(public)} public files are listed below relative to the task root. SHA-256 is computed over file bytes, including the empty package initializer. The public environment has one interface smoke case. No archives, external links to source repositories, embedded weights or host symlinks are present.

The manual review and case-insensitive denylist scan across all {len(files)} task files found zero paper, author, venue, identifier, repository, account, host, shared-path or mirror leaks. The Apache license text retains its generic copyright notice. Private grounding, controls, stress seeds and execution reports remain outside the task. The prescribed task directory identifier is external to the file contents.

```
""" + ''.join(f'{digest(f)}  {f.relative_to(T)}\n' for f in public)+'```\n')
(A/'results/manifest.sha256').write_text(''.join(f'{digest(f)}  {f.relative_to(T)}\n' for f in files))
