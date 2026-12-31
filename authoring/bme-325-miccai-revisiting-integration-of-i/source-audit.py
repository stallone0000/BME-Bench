from pathlib import Path
import ast
base=Path(__file__).parent.resolve()
src=base/'upstream-repo'/'IMC'
env=base.parents[1]/'tasks'/base.name/'environment'
class Clean(ast.NodeTransformer):
    def visit_Expr(self,x):
        if not isinstance(x.value,ast.Constant):return x
    def visit_FunctionDef(self,x):
        if x.name not in ('evidence','assemble'):return self.generic_visit(x)

def classes(p):
    return {x.name:ast.dump(Clean().visit(x)) for x in ast.parse(p.read_text()).body if isinstance(x,ast.ClassDef)}

count=0
for a,b in [('network04.py','fusion.py'),('nn/sparse_metadata_encoder.py','dictionary.py'),('nn/multi_task_head.py','heads.py')]:
    raw,packed=classes(src/a),classes(env/b)
    for k,v in packed.items():
        assert raw[k]==v, k
        print(a,k,'matches',b)
        count+=1
assert count==6
