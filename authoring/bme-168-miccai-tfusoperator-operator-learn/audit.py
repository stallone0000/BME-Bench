from pathlib import Path
import json, hashlib, sys, re, tomllib
root=Path(sys.argv[1])
seed=json.loads(Path('seed_spec.json').read_text())
meta=tomllib.loads((root/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
bad=r'(?i)tfusoperator|Minjee|Ghafoor|Seonaeng|Minju|Kyungho|\b(?:Seo|Seol|Cho|Yoon)\b|miccai|arxiv|biorxiv|2608\.01839|github|gitlab|doi\b|10\.\d{4,}/|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|'+seed['head_sha']
manifest=[]
for p in sorted(root.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir(): continue
    name=p.relative_to(root).as_posix()
    data=p.read_bytes()
    assert not re.search(bad,name+'\n'+data.decode('latin1')),name
    assert not name.endswith(('.zip','.tar.gz','.gz','.pyc'))
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        manifest.append(hashlib.sha256(data).hexdigest()+'  '+name)
assert (root/'environment/models/LICENSE').read_bytes()==Path('upstream-repo/LICENSE').read_bytes()
Path('PUBLIC-HANDOFF.md').write_text("""# Public handoff

SHA-256 paths relative to the task root. The public image is CPU-only. The single public smoke input is an interface fixture. The private grader and solution stay outside its build context.

The full tree passed the provenance and anonymity scan, including the raw float32 parameter bytes. No paper title, paper author names, venue, publication identifiers, source links, machine or personal identifiers, private paths or mirrors were found. The required MIT notice retains the institutional copyright as distributed. No archives or symlinks are shipped.

```text
"""+'\n'.join(manifest)+'\n```\n')
print(len(manifest),'public files')
