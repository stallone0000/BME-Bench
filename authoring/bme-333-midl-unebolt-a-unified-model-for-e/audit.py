from pathlib import Path
import hashlib,re,tomllib,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=sorted([t/'instruction.md',t/'task.toml']+[p for p in (t/'environment').rglob('*') if p.is_file()])
files=sorted(p for p in t.rglob('*') if p.is_file())
rx=r'unebolt|neurdy|midl|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|doi\b|arxiv|biorxiv|yamin|ange lou|chang li|catie chang|vanderbilt|moyer|kolouri|englot|bayrak|pourmotabbed|ziyuan|shiyu|shengchao|mlresearch|pmlr|proceedings of machine learning|10\.\d{4,}/'
for f in files:
    assert not f.is_symlink() and not re.search(rx,str(f.relative_to(t))+' '+f.read_text(),re.I),f
    if f.suffix=='.py': ast.parse(f.read_text())
assert (t/'environment/COPYING').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
conf=tomllib.loads((t/'task.toml').read_text())
assert conf['environment']['gpus']==0 and 'environment' not in conf['verifier']
assert len(public)==9 and len(files)==15
with (a/'PUBLIC-HANDOFF.md').open('w') as out:
    print("""# Public file handoff

Paths below are relative to the task root. SHA-256 covers all nine public files, including the unmodified GPL text. The image contains only the environment directory. No archive, external resource, downloaded model, symlink or private fixture is included.

The anonymity review covered the contents and relative file names of all 15 task files, including verifier and solution. Checked for paper and venue identifiers, author names, repository links, publication identifiers, personal user and host names, group names, shared paths and mirror domains. Zero provenance or anonymity leaks found. Only the supplied task directory identifier outside this manifest carries the assigned slug. The mandated neutral metadata is in task.toml.

```text""",file=out)
    for f in public:
        print(hashlib.sha256(f.read_bytes()).hexdigest(),f.relative_to(t),sep='  ',file=out)
    print('```',file=out)
