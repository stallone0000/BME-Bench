import ast,tomllib,sys,re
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
for n in (3908257,61247313):
    folder=Path('validation-'+str(n))
    for file in (t/'tests').iterdir():
        assert (folder/file.name).read_text()==file.read_text().replace('run(317405)',f'run({n})')
for name in ['detector','feature']:
    source=(env/('utils_'+name+'.py')).read_text()
    if name=='detector':
        src=source.split('    def resolve(')[0]+(t/'solution/resolve.inc').read_text()
        assert '\n'.join(Path('upstream-repo/src/utils/utils_detector.py').read_text().splitlines()[47:221]) in src
    else:
        src=source.split('def review(')[0]+(t/'solution/review.inc').read_text()
    ast.parse(src)
print('Contract thresholds, verifier copies, Python syntax and detector reuse verified.')
