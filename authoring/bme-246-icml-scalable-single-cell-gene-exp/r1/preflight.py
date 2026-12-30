from pathlib import Path
import ast, hashlib, re, json
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
old=a.parents[1]/'easy-pool'/(a.name+'__round-0')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
public=sorted([*list((t/'environment').iterdir()),t/'instruction.md',t/'task.toml'])
assert len(public)==10
manifest=(a/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0]
assert manifest==''.join(f'{sha(f)}  {f.relative_to(t)}\n' for f in public)
for f in t.rglob('*'):
    if not f.is_file(): continue
    s=f.read_text()
    assert not f.is_symlink() and f.suffix in ['','.md','.py','.sh','.toml']
    if f.suffix=='.py': ast.parse(s)
    assert not re.search(r'shiqilong|hongyisen|zhousongtang|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|\bdoi\b|Palla|Sudarshan|Dibaeinia|Pearce|Donghui|Khan|Karaletsos|Tomczak|scldm|ICML|PMLR|2511\.02986|https?://|Scalable Single-Cell Gene Expression',s,re.I), f
for file in ['nnets.py','panel.py','layers.py','counts.py','LICENSE.md']:
    assert sha(t/'environment'/file)==sha(old/'environment'/file)
assert sha(t/'environment/LICENSE.md')==sha(a/'upstream-repo/LICENSE.md')
v=(t/'tests/run_verifier.py').read_text()
for file in ['panel.py','layers.py','counts.py','smoke.py','CONTRACT.md','LICENSE.md']:
    assert sha(t/'environment'/file) in v
assert hashlib.sha256((t/'environment/nnets.py').read_bytes().split(b'    def reconstruct(')[0]).hexdigest() in v
limits=json.loads((a/'r1/limits.json').read_text())
w=(t/'tests/verifier_workloads.py').read_text()
c=(t/'environment/CONTRACT.md').read_text()
for row in limits:
    assert str(row) in w and '| '+' | '.join(map(str,row))+' |' in c
assert all(sum(col)/len(col)>pooled for col, pooled in zip(zip(*limits[:-1]),limits[-1]))
print('PASS. Manifest, leak scan, syntax, frozen prefix and hashes, upstream license, unchanged decoder, contract tables, nonredundant pooled limits.')
