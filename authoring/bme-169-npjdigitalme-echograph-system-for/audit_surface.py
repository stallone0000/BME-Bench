from pathlib import Path
import ast, hashlib, re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
up=a/'upstream-repo'/'radgraph'
env=t/'environment'
def code(path, name):
    tree=ast.parse(path.read_text())
    f=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name==name)
    if ast.get_docstring(f) is not None: f.body.pop(0)
    return ast.dump(ast.Module(body=f.body,type_ignores=[]))
for name in ('_compute_span_pair_embeddings','_compute_relation_scores'):
    assert code(env/'relation.py',name)==code(up/'dygie'/'models'/'relation.py',name)
    print(name,'body matches')
for name,local in [('get_entity','get_entity'),('echograph_preprocess_report','tokenize')]:
    if code(env/'utils.py',local)==code(up/'utils.py',name):
        print(name,'body matches')
    else:
        print(name,'adapted, see source correspondence')
assert (env/'LICENSE').read_bytes()==(up.parent/'LICENSE').read_bytes()
frozen=dict(tuple(l.split('  ',1))[::-1] for l in (a/'results/frozen.sha256').read_text().splitlines())
assert set(frozen)==set(str(p.relative_to(t)) for p in t.rglob('*') if p.is_file())
for rel,h in frozen.items():
    p=t/rel
    assert not p.is_symlink()
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    if p.name=='LICENSE': continue
    assert not re.search(r'(/home/|/data/|/root/|zhousong|7873|spark|https?://|doi[.:/]|arxiv|medrxiv|stanford|github|echo.?graph|radgraph|npjdigital|mirror|aimi|s41746|2025\.05\.07)',p.read_text(),re.I),p
print('File set, hashes, notice, identifier scan OK')
for path in t.rglob('*.py'):
    compile(path.read_text(),str(path),'exec')
print('All Python files compile')
