from pathlib import Path
import hashlib, re, sys, tomllib, ast, json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
ban=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|arxiv|biorxiv|github|gitlab|miccai|prdit|zhang|hiller|ehinger|drummond|https?://|2606\.20763|doi\.org|from sparse x-rays|training-free reconstruction|university of melbourne'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
for f in t.rglob('*'):
    if not f.is_file(): continue
    assert not f.is_symlink() and f.suffix not in ('.gz','.zip','.pyc')
    hits=re.findall(ban.encode(),f.read_bytes(),re.I)
    assert not hits,(f,hits)
    if f.suffix=='.py': ast.parse(f.read_text())
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and 'environment' not in cfg['verifier']
assert not (t/'environment/docker-compose.yaml').exists()
assert (t/'solution/solve.sh').stat().st_mode & 0o111
assert (t/'tests/test.sh').stat().st_mode & 0o111
public=[t/'instruction.md',t/'task.toml']+sorted(f for f in (t/'environment').rglob('*') if f.is_file())
lines=[f'{sha(f)}  {f.relative_to(t)}' for f in public]
doc="""# Public handoff

The files below are the complete public surface. SHA-256 paths are relative to the task directory. The packaged environment uses CPU inference with the authorized imaging base. No compose override is needed.

All task files passed the byte scan for paper, author and venue identifiers, external repository and mirror URLs, machine, account, group and absolute shared-storage identifiers. The manual source review found no provenance disclosures. Both binary files are anonymous raw arrays without container metadata. No compressed archives, embedded paths, patient records or hidden fixtures are present in the public files. One synthetic empty-field smoke check is included.

```text
"""+'\n'.join(lines)+'\n```\n'
(a/'PUBLIC-HANDOFF.md').write_text(doc)
print(len(public),'public files')
