import json, re, ast, subprocess, hashlib
from pathlib import Path
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
def verify_manifest(file):
    subprocess.run(['sha256sum','--check',str(file)],check=True,cwd=t)
verify_manifest(Path.cwd()/'freeze.sha256')
assert not any(p.is_symlink() for p in t.rglob('*'))
s=json.load(open('../seed_spec.json'))
for name,key in [('paper.pdf','local_paper_pdf'),('paper.txt','local_paper_txt'),('upstream-repo','local_repo_dir')]:
    p=a/name
    assert p.is_symlink() and p.samefile(s[key])
repo=(a/'upstream-repo').resolve()
assert subprocess.check_output(['git','-c','safe.directory='+str(repo),'rev-parse','HEAD'],cwd=repo,text=True).strip()==s['head_sha']
for file in (t/'solution').iterdir():
    assert file.read_bytes()==(Path('v6/solution')/file.name).read_bytes()
files=[*(Path(r)/'generator.py' for r in ['unseen_tests','stress_cal','calibration_tests','before/tests']), *[p for x in ['pilot','variance','stress'] for p in Path(x).glob('*_tests/generator.py')]]
seen=set()
for f in files:
    for section in re.findall(r'(?:REGIME|PREP)_SEEDS = ({[^}]+})',f.read_text()):
        for k,b in ast.literal_eval(section).items():
            for i in range(19):
                assert b+i not in seen
                seen.add(b+i)
print('Distinct scored seeds including calibration',len(seen))
for directory in ['dev','unseen']:
    metrics=json.load(open(directory+'/results.json'))['metrics']
    for name,row in metrics.items():
        if '_prep' in name:
            for m,r in row.items():
                assert r['limit']==1.6*metrics['combined_'+name.split('_')[0]][m]['limit']
assert '1.6 times the combined' in (t/'environment/CONTRACT.md').read_text()
print('All primary and additional checks verified')
