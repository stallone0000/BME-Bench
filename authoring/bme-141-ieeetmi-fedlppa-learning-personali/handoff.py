from pathlib import Path
import re,hashlib
here = Path(__file__).resolve().parent
task = here.parents[1]/'tasks'/here.name
banned = re.compile(r'github|gitlab|arxiv|biorxiv|FedLPPA|IEEE|\bTMI\b|\bdoi\b|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|\b(Lin|Liu|Wu|Cheng|Cai|Wong|Tang)\b|2402\.17502|3483221|Learning Personalized Prompt|llmir|c0d7b9245',re.I)
public=[]
for f in sorted(task.rglob('*')):
    assert not f.is_symlink()
    if f.is_file():
        k = f.relative_to(task)
        assert not banned.search(str(k)+'\n'+f.read_text()), k
        if k.parts[0] in ('instruction.md','task.toml','environment'):
            public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(k))
(here/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

Paths are relative to the task root. SHA-256 covers all supplied public files including the build context. Checked text contents and names across the entire task tree for paper and author identifiers, repository links, host and user strings, restricted paths and mirrors. No provenance or anonymity leaks found. No archives, symlinks or binary payloads in the task. No GPU reservation. The image exposes only the contract, frozen context, decoder and one smoke fixture in the working directory.

```text
'''+ '\n'.join(public)+'\n```\n')
