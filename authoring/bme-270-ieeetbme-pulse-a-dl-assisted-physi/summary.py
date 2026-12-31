import ast,json,sys
from pathlib import Path

d=Path(__file__).resolve().parent
t=d.parents[1]/'tasks'/d.name
def read(name):
    return json.loads((d/'repair'/name/'results.json').read_text())

def assignment(name):
    tree=ast.parse((t/'tests/verifier.py').read_bytes())
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node,ast.Assign) and node.targets[0].id==name)

limits=assignment('CONTRACT_LIMITS')
