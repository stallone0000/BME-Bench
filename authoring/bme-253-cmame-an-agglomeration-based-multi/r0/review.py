from pathlib import Path
import ast, json, re, hashlib, statistics
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
files=sorted(x for x in t.rglob('*') if x.is_file())
for f in files:
    text=f.read_text()
    assert not f.is_symlink()
    assert not re.search(r'github|gitlab|arxiv|10\.1016|fdrmrc|\bFeder\b|\bAfrica\b|CMAME|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|Computer Methods in Applied Mechanics|doi\.org|2602\.16312',text,re.I),f
    assert seed['title'].lower() not in text.lower()
    if f.suffix=='.py': ast.parse(text)
pub=[f for f in files if f.parent==t or f.parent.name=='environment']
hashes=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t))+'\n' for f in pub)
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

Verified all task files as UTF-8 text. No paper title, author identities, publication venue, DOI, preprint identifier, repository URL, private host or account strings, shared storage paths, or mirror addresses were found. The collective software copyright and license terms are preserved. There are no payload archives, binary caches or links. One public shape-only smoke test is included.

## SHA-256 relative to the task root

```text
'''+hashes+'''```
''')
src=(t/'tests/bench.py').read_text()
limits=[ast.literal_eval(re.search('^'+key+'=(.*)',src,re.M)[1]) for key in ('POOL','WORST')]
contract=(t/'environment/CONTRACT.md').read_text()
assert list(zip(*limits))==[tuple(map(float,row)) for row in re.findall(r'^\| \w+ \| ([\d.]+) \| ([\d.]+) \|$',contract,re.M)]
def parse(name):
    raw=(a/(name+'.log')).read_text()
    rows=[[float(x) for x in line.split()[1:6]] for line in raw.splitlines() if 'iters' in line]
    avg=[statistics.mean(v) for v in zip(*rows)]
    worst=[max(v) for v in zip(*rows)]
    return rows,[avg,worst],raw
def gap(x,y): return 100*(1-x/y)
if __name__=='__main__':
    for name in ['dev1','dev2','freshA','freshB','dev_pilot','strong_competent_baseline','robust_sparse','decoupled_or_static']:
        if (a/(name+'.log')).exists():
            rows,m,raw=parse(name)
            print(name,len(rows),raw[-70:].strip())
            if len(rows)==12:
                print([[round(gap(v,w),2) for v,w in zip(row,cap)] for row,cap in zip(m,limits)])
