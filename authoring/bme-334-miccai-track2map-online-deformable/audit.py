from pathlib import Path
import ast, hashlib, json, subprocess
here = Path(__file__).parent.resolve()
seed=json.loads((here/'seed_spec.json').read_text())
r=here/'upstream-repo'
t=here.parents[1]/'tasks'/here.name
env=t/'environment'
for short,long in [('upstream-repo','local_repo_dir'),('paper.txt','local_paper_txt'),('paper.pdf','local_paper_pdf')]:
    path=here/short
    assert path.is_symlink() and path.resolve()==Path(seed[long]).resolve()
commit = subprocess.check_output(['git','-c','safe.directory='+str(r.resolve()),'rev-parse','HEAD'],cwd=r,text=True).strip()
assert commit==seed['head_sha']
print('Verified symlinks and pinned commit',commit)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def functions(p):
    return [n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef)]
assert digest(r/'src/utils/pose_utils.py')==digest(env/'pose_utils.py')
print('Byte-identical pose utilities',digest(env/'pose_utils.py'))
for upstream,trimmed,names in [('run.py','operators.py',['_estimate_motion_from_flow_components']),
                               ('run.py','run.py',['_solve_rigid']),
                               ('src/scene/deformation.py','operators.py',['interpolate','get_deformed_means'])]:
    src = functions(r/upstream)
    dest = functions(env/trimmed)
    for name in names:
        target=next(node for node in dest if node.name==name)
        ref=next(node for node in src if ast.dump(node)==ast.dump(target))
        print('AST match',upstream,ref.lineno,trimmed,target.lineno,name)
for p in t.rglob('*.py'):
    compile(p.read_text(),str(p),'exec')
for p in [*t.rglob('*.sh'),*(here/'a-controls').rglob('*.sh')]:
    subprocess.run(['bash','-n',str(p)],check=True)
    assert p.stat().st_mode & 0o111
print('Python compilation and shell syntax OK')
for file in sorted(t.rglob('*')):
    if file.is_file():
        print(digest(file),file.relative_to(t))
