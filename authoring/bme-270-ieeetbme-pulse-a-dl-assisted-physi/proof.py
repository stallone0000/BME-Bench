import ast
from pathlib import Path
d=Path(__file__).parent
t=Path('tasks')/d.name/'environment'
for f,name in [('model_utils.py','DFBlock'),('models.py','normalize_by_axis'),('models.py','denormalize')]:
    def node(path):
        fn=next(n for n in ast.parse((path/f).read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        if ast.get_docstring(fn) is not None:
            fn.body.pop(0)
        return ast.dump(fn)
    assert node(d/'upstream-repo')==node(t)
    print('AST identical after dropping docstrings', f,name)
e=(t/'engine.py').read_text()
assert e.count('DFBlock(')==3
