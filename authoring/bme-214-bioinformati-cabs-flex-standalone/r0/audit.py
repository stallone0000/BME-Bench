import hashlib, pathlib, re, sys, json, tomllib
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=sorted(p for p in t.rglob('*') if p.is_file())
public=[p for p in files if p.parent==t or 'environment' in p.parts]
pattern=r'(?i)bioinformatics|nithin|wr[oó]blewski|szuka[lł]o|fasemire|kuriata|kurcinski|koli[nń]ski|kmiecik|arxiv|biorxiv|doi\b|github|gitlab|cabs|lcbio|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://|10\.1093|2606\.24487'
for p in files:
    assert not p.is_symlink()
    assert not re.search(pattern,str(p.relative_to(t))+'\n'+p.read_text()),p
    if p.suffix=='.py':compile(p.read_text(),p.name,'exec')
manifest=json.loads((t/'tests/manifest.json').read_text())
for name,(n,digest) in manifest.items():
    src=(t/'environment'/name).read_bytes()
    assert hashlib.sha256(src[:n]).hexdigest()==digest
    if len(src)>n: assert src[:n].endswith(b'# EDIT BELOW\n')
from harbor.models.task.config import TaskConfig
cfg=TaskConfig.model_validate(tomllib.loads((t/'task.toml').read_text()))
assert cfg.environment.gpus==0 and cfg.verifier.timeout_sec==600
assert len(public)==10 and len(files)==24
with open(a/'PUBLIC-HANDOFF.md','w') as out:
    print('# Public handoff\n',file=out)
    print('All paths are relative to the task root. The 10 public files are listed below. The anonymous build contains a single interface smoke case. No hidden inputs, grading code, reference solution or archived files are copied to the image.\n',file=out)
    print('Reviewed the text and scanned filenames and UTF-8 content of all 24 task files, including the private solution and verifier. Zero matches for source title, package identifiers, paper authors, venue, publication IDs, source URLs, prohibited machine and user identifiers, shared paths or mirrors. The fixed Python prefixes match the verifier manifest. Harbor 0.28.0 parsed the CPU configuration.\n',file=out)
    print('## SHA-256\n\n```text',file=out)
    for p in public:print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=out)
    print('```',file=out)
