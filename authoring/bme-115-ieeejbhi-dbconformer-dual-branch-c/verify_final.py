"""Independent source, metadata, limit and receipt checks for Role A."""
import ast,hashlib,json,re,subprocess,tomllib
from pathlib import Path
a=Path.cwd()
t=a.parent.parent/'tasks'/a.name
d=a/'results/release'
seed=json.loads((a/'seed_spec.json').read_text())
for link,key in [('upstream-repo','local_repo_dir'),('paper.txt','local_paper_txt'),('paper.pdf','local_paper_pdf')]:
    p=a/link
    assert p.is_symlink() and p.resolve(strict=True)==Path(seed[key]).resolve()
def git(*args):
    return subprocess.check_output(['git','-C','upstream-repo',*args],text=True).strip()
assert git('rev-parse','HEAD')==seed['head_sha']
assert git('remote','get-url','origin').lower().removesuffix('.git')==seed['repo_url']
assert not git('status','--porcelain')
def nodes(path):
    return {x.name:x for x in ast.parse(path.read_text()).body if isinstance(x,(ast.ClassDef,ast.FunctionDef))}
def body(n):
    return [ast.dump(x) for x in n.body[int(ast.get_docstring(n)!=None):]]
assert body(nodes(a/'upstream-repo/utils/alg_utils.py')['EA_online'])==body(nodes(t/'environment/alignment.py')['EA_online'])
src=nodes(a/'upstream-repo/models/DBConformer.py')
same=[k for k,v in nodes(t/'environment/blocks.py').items() if k in src and body(src[k])==body(v)]
print('Identical executable class bodies',same)
assert len(same)>=8
toml=tomllib.loads((t/'task.toml').read_text())
assert toml['verifier']=={'timeout_sec':600} and toml['environment']['gpus']==0
assert toml['metadata']==dict(author_name='BME-Bench',difficulty='hard',category='T07_NRE')
for p in [t/'solution/solve.sh',t/'tests/test.sh']:
    assert p.stat().st_mode&0o111
    subprocess.run(['bash','-n',str(p)],check=True)
contract=(t/'environment/CONTRACT.md').read_text()
rows=[list(map(float,line.strip('|').split('|')[1:])) for line in contract.splitlines() if re.match(r'^\| (Pooled|Ordinary session|High-pickup session|Combined session) \|',line)]
assert len(rows)==4
for label in ['oracle1','oracle2','oracle-fresh1','oracle-fresh2','strong_competent_baseline','decoupled_or_static','regularized']:
    r=json.loads((d/label/'results.json').read_text())
    assert r['counts']['total']==418
    scores=[v for v in r['cases'] if 'value' in v]
    assert len(scores)==52
    for c in scores:
        fam=c['family']
        cat=0 if fam=='Pooled' else 3 if fam=='Combined' else 2 if fam in ('Blink','Motion','Pickup') else 1
        assert c['limit']==rows[cat][['Field','Erased','Gain','Weights'].index(c['name'])]
        assert c['pass']==(c['value']<=c['limit'])
    print(label,r['counts'])
for i in (1,2):
    assert (d/f'oracle-fresh{i}/phantom.py').read_text()==(t/'tests/phantom.py').read_text().replace('[97021,f,s]','[8317259,f,s]')
subprocess.run(['sha256sum','-c',str(d/'task.sha256')],cwd=t,check=True)
