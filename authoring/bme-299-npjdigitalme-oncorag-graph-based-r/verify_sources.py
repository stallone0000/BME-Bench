import ast
from pathlib import Path
import hashlib

base=Path(__file__).resolve().parent
up=base/'upstream-repo/oncorag'
out=base.parents[1]/'tasks'/base.name/'environment'
for source,dest,names in [
    ('retrieval/multi_stage.py','graph.py',['_edge_importance','_score_neighbor','structural_expand_subgraph']),
    ('rerank/graphrag_reranker.py','reranker.py',['_build_adjacency','_propagate'])
]:
    def definitions(p):
        tree=ast.parse(p.read_text())
        return {n.name:ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    left,right=definitions(up/source),definitions(out/dest)
    for func in names:
        assert left[func]==right[func]
        print(f'{func} AST match {hashlib.sha256(left[func].encode()).hexdigest()}')
assert (up.parent/'LICENSE').read_bytes()==(out/'LICENSE').read_bytes()
print('License identical')
