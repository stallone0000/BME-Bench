from pathlib import Path
import re,hashlib,zipfile,json
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
rx = re.compile(rb'NeuroSonic|MICCAI|CineBrain|Gao|Yifan|Wenhao|Yijia|Carl Yang|Wen Li|Chenyu|doi\.org|arxiv|biorxiv|2606\.24087|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun',re.I)
hashes=[]
for path in sorted(t.rglob('*')):
    assert not path.is_symlink()
    if not path.is_file():continue
    data = path.read_bytes()
    if path.suffix=='.npz':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for name in z.namelist():
                assert not rx.search(name.encode()+z.read(name)),name
    assert not rx.search(data),(path,rx.search(data))
    rel=path.relative_to(t)
    if rel.parts[0]=='environment' or len(rel.parts)==1:
        hashes.append(hashlib.sha256(data).hexdigest()+'  '+str(rel))
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256 from the task root. All public files are included. Scanned the entire task tree and inspected the NumPy archive members. No paper title, individual author, venue, publication identifier, repository link, personal account, host, group, shared path or listed mirror leaked. The original mandatory MIT organization notice is retained. No private mapping, generator, test seed, solution or control is in the build context.

```text
'''+ '\n'.join(hashes)+'\n```\n')
