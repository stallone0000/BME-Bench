import ast
from hashlib import sha256
from pathlib import Path
from caps import caps,t
env=t/'environment'
text=(env/'CONTRACT.md').read_text()
rows=[x for x in text.splitlines() if x.startswith(('| Pooled |','| Each '))]
for index,row in enumerate(rows):
    vals=[float(s.strip()) for s in row.split('|')[2:7]]
    assert caps[index]==vals
    if index: assert float(row.split('|')[7])==caps[3][0]
for p in t.rglob('*.py'): ast.parse(p.read_text())
def literal(path, name):
    tree = ast.parse(path.read_text())
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and node.targets[0].id == name)

suite = Path('repair/a-suite')
old = Path('validation-61247313')
for file in ('phantom.py', 'grade.py', 'test.sh'):
    assert (old/file).read_text().replace('run(61247313)', 'run(317405)') == (suite/file).read_text()
pins = literal(suite/'integration.py', 'PINS')
verifier = t/'tests/verify_integration.py'
for file, spec in literal(verifier, 'EDITABLE_SPECS').items():
    data = (env/file).read_bytes()
    length = data.index(spec['marker'])
    expected = length, sha256(data[:length]).hexdigest(), sha256(data).hexdigest()
    assert expected == pins[Path(file).stem]
    assert expected == (spec['prefix_len'], spec['prefix_sha256'], spec['starter_sha256'])
for file, digest in literal(verifier, 'IMMUTABLE_SHA256').items():
    data = (env/file).read_bytes()
    assert sha256(data).hexdigest() == digest
    assert pins[Path(file).stem] == (len(data), digest, None)
limits = literal(t/'tests/evaluate.py', 'CEILINGS')
for i, group in enumerate(('pooled', 'standard', 'stress')):
    assert list(limits[group].values()) == caps[i] + (caps[3] if i else [])
for name in ['detector','feature']:
    source=(env/('utils_'+name+'.py')).read_text()
    if name=='detector':
        src=source.split('    def resolve(')[0]+(t/'solution/resolve.inc').read_text()
        assert '\n'.join(Path('upstream-repo/src/utils/utils_detector.py').read_text().splitlines()[47:221]) in src
    else:
        src=source.split('def review(')[0]+(t/'solution/review.inc').read_text()
    ast.parse(src)
print('Contract thresholds, both sets of byte locks, Python syntax and detector reuse verified.')
