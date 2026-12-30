from pathlib import Path
import re,hashlib,sys,json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
u=a/'upstream-repo/lib/spoa-rs/spoa-sys/spoa'
e=t/'environment'
files=sorted(p for p in t.rglob('*') if p.is_file())
terms=r'sawfish|https?://|github|gitlab|saunders|kronenberg|juniper|eberle|belyeu|rowell|\bholt\b|\blake\b|\bbaker\b|bioinformatics|pacbio|biorxiv|arxiv|doi\b|btaf136|608674|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|85e8245b'
for p in files:
    assert not p.is_symlink()
    assert not re.search(terms,str(p.relative_to(t))+'\n'+p.read_text(),re.I),p
for f in ['LICENSE','src/sisd_alignment_engine.cpp','src/sisd_alignment_engine.hpp','spoa/alignment_engine.hpp']:
    orig=u/('include' if f.startswith('spoa') else '')/f
    assert orig.read_bytes()==(e/f).read_bytes()
assert (e/'src/graph.cpp').read_bytes().startswith((u/'src/graph.cpp').read_bytes())
print(len(files),'task files clean')
with open(a/'PUBLIC-HANDOFF.md','w') as f:
    print('''# Public handoff

CPU-only ARM64 task for T05_CSB. The public tree contains only the instruction, metadata, build context, graph engine, interface and one miniature schema fixture. The bundled component retains its MIT license and component copyright notices. No paper authors, title, venue, identifiers, project URLs, private machine identifiers, shared paths or mirror addresses were found. The same scan covered the solution and verifier. All files are plain text. There are no archives, symlinks or compiled artifacts in the task tree.

SHA-256 manifest relative to the task root

```text''',file=f)
    for p in files:
        if e in p.parents or p.parent==t:
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=f)
    print('```',file=f)
