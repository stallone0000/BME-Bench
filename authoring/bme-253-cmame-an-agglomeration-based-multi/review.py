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

Each of eight batches contains 48 independent quartets of cardiac sheet measurements. In each quartet the electrical loss and optical shadow occur on distinct shots and may affect the same contact. All contrast errors use the same two quiet shots as their reference. Intact includes the shadow shot and the quiet pair. Quiet scores just the pair. Exposure integration includes the registered initial voltage on frame zero. Spatial attenuation precedes the translated blur. Only the physical current enters the seven-step replay.

Read `environment/CONTRACT.md` for equations, the submission boundary, repeatability probes, physical checks, resource limits, and both sets of six accuracy limits. Compare each unrounded regime mean and each unweighted pooled mean. Submit only `poly_utils.h` and `estimate.py`. The public smoke is a single blank interface check.

Verified all task files as UTF-8 text. No paper title, author identities, publication venue, DOI, preprint identifier, repository URL, private host or account strings, shared storage paths, or mirror addresses were found. The collective software copyright and license terms are preserved. There are no payload archives, binary caches or links. One public shape-only smoke test is included.

## SHA-256 relative to the task root

```text
'''+hashes+'''```
''')
src=(t/'tests/verify.py').read_text()
limits={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(src).body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id.startswith("LIMITS_")}
contract=(t/'environment/CONTRACT.md').read_text()
table={k:(float(v),float(w)) for k,v,w in re.findall(r'^\| (\w+) \| ([\d.]+) \| ([\d.]+) \|$',contract,re.M)}
assert len(table)==6
for i,key in enumerate(["LIMITS_POOLED","LIMITS_REGIME"]):
    assert limits[key]=={k:v[i] for k,v in table.items()}
solution=(t/"solution/solve.sh").read_text()
ast.parse(solution.split("<<'PYTHON'\n",1)[1].rsplit("\nPYTHON",1)[0])
assert len(pub)==12 and len(files)==15
assert 'B=192' in contract and 'B=192' in src
assert (t/'environment/smoke.py').read_text().count('recover(')==1
assert not any(p.is_symlink() for p in t.rglob('*'))
for p in (t/'solution/solve.sh',t/'tests/test.sh'):
    import subprocess
    subprocess.run(['bash','-n',p],check=True)
print('UTF-8, public manifest, shell and Python syntax, anonymity and all twelve limits checked')
