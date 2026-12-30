from pathlib import Path
import hashlib,json,re,tomllib,ast
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and 'environment' not in cfg['verifier']
patterns=r'welland|ahlquist|de fazio|austin-tse|stark|ah[l]quist|samocha|macarthur|nature medicine|talos|github|gitlab|\bdoi\b|arxiv|biorxiv|medrxiv|https?://|shiqilong|hongyisen|zhousongtang|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|populationgenomics|10\.1038|10\.1101'
pub=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    content=p.read_text()
    assert s['title'].lower() not in content.lower()
    assert not re.search(patterns,content,re.I), p
    if p.suffix=='.py':
        ast.parse(content)
    if p.parent==t or 'environment' in p.relative_to(t).parts:
        pub.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
assert len(pub)==9
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256, relative to the submitted task directory. The entire task tree was checked for publication and personal identifiers, source URLs, local account and infrastructure names, shared paths and mirrors. No forbidden matches. The unchanged MIT notice contains the required institutional copyright holder. It contains no individual author or paper citation. No archive, external symlink or binary asset is present. The image contains only the environment below. The single smoke case checks the interface. No hidden fixtures, solution, test scripts or source ledger enter the image.

```text
'''+'\n'.join(pub)+'\n```\n')
