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

The public task covers eight batches of repeated cardiac pacing. Each batch contains 48 independent quartets. Keep the same four-shot ordering for observations, returned doses and physical replay. Loss compares the failed shot to the intact mean. Intact scores the three intact shots separately. Apply the two sets of six limits in `environment/CONTRACT.md` to unrounded means. The only submission files are `poly_utils.h` and `estimate.py`. The blank smoke exercises just their interfaces.

Verified all task files as UTF-8 text. No paper title, author identities, publication venue, DOI, preprint identifier, repository URL, private host or account strings, shared storage paths, or mirror addresses were found. The collective software copyright and license terms are preserved. There are no payload archives, binary caches or links. One public shape-only smoke test is included.

## SHA-256 relative to the task root

```text
'''+hashes+'''```
''')
src=(t/'tests/bench.py').read_text()
limits=[ast.literal_eval(re.search('^'+key+'=(.*)',src,re.M)[1]) for key in ('POOL','WORST')]
contract=(t/'environment/CONTRACT.md').read_text()
assert list(zip(*limits))==[tuple(map(float,row)) for row in re.findall(r'^\| \w+ \| ([\d.]+) \| ([\d.]+) \|$',contract,re.M)]
assert len(pub)==12 and len(files)==15
assert 'B=192' in contract and 'B=192' in src
assert (t/'environment/smoke.py').read_text().count('recover(')==1
assert not any(p.is_symlink() for p in t.rglob('*'))
for p in (t/'solution/solve.sh',t/'tests/test.sh'):
    import subprocess
    subprocess.run(['bash','-n',p],check=True)
print('UTF-8, public manifest, shell and Python syntax, anonymity and all twelve limits checked')
