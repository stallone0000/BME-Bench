from pathlib import Path
import re,json,hashlib,tomllib
here=Path(__file__).resolve().parent
spec=json.loads((here/'seed_spec.json').read_text())
t=here.parent.parent/'tasks'/here.name
assert not list(t.rglob('*.pyc'))
tokens=['github','gitlab','doi.org','biorxiv','arxiv','10.1038','10.21203','rs-9269875','research square','shiqilong','hongyisen','zhousongtang','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','Peng Wu','Huashuo Dong','Ziyun Ding','Tianyuan Gao','Weixin Kong','Yitian Liu','Rui Song','Huanghe Zhang',spec['title'],spec['venue'],spec['head_sha'],spec['repo_url']]
for path in t.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        data=path.read_bytes()
        assert not [w for w in tokens if w.lower().encode() in data.lower()],path
        if path.suffix=='.py': compile(data,str(path),'exec')
        assert path.suffix not in ['.zip','.gz']
public=[t/'instruction.md',t/'task.toml']+sorted(p for p in (t/'environment').rglob('*') if p.is_file())
report="""# Public handoff

SHA-256 paths are relative to the task root. The inventory covers all files in the image build context and both public root files. The binary is a flat float32 tensor stream. No archives, symlinks or serialized metadata are shipped.

The full task tree passed the identifier scan for article title, individual authors, venue, publication identifiers, repository links, commit, personal and host names, group, shared paths and mirror strings. The collective project attribution required by the license remains in NOTICE. No paper citation or individual attribution is visible. There is one schema-only smoke case. The image build context excludes the verifier, solution and private files.

```text
"""
for p in public:
    report+=f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n'
report+='\x60\x60\x60\n'
(here/'PUBLIC-HANDOFF.md').write_text(report)
print(report)
