import hashlib, re, json, tomllib, ast
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
pattern=re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|2605\.12140|doi\.|echotracker|ptecho|miccai|azad|holmstr.m|nyberg|lovstakken|dalen|grenne|.stvik|riponazad|ntnu|camus',re.I)
out=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    s=p.read_text()
    assert not pattern.search(str(p.relative_to(t))+'\n'+s),p
    for k in ['title','head_sha','repo_url','paper_url']:
        assert seed[k] not in s
    if p.suffix=='.py': ast.parse(s)
    if p.suffix=='.toml': tomllib.loads(s)
    if p.parent.name=='environment' or p.parent==t:
        out.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
print(len(out),'public files verified')
(a/'PUBLIC-HANDOFF.md').write_text('''# Blind workspace handoff

The public set consists of the complete environment build context plus the instruction and task manifest. All task files were inspected as text and scanned for source identifiers, personal names, venue, URLs identifying upstream, site-specific paths, account names and mirrors. No provenance or host identifiers were found. There are no bundled archives or external downloads. Preserve the attribution register separately from the blind workspace.

SHA-256 relative to the task root

```text
'''+ '\n'.join(out)+'\n```\n')
