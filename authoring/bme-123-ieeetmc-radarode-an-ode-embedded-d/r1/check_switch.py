from pathlib import Path
import sys, ast
p=Path(__file__).resolve().parent
task=p.parents[2]/'tasks'/p.parent.name
doc=(task/'environment/CONTRACT.md').read_text()
grade=ast.parse((task/'tests/grade.py').read_text())
limits=next(ast.literal_eval(expr.value) for expr in grade.body if isinstance(expr,ast.Assign) and getattr(expr.targets[0],'id','')=='CEILINGS')
for name,values in zip(['Recovery','Alternans','Reflection','Reposition','Pooled'],limits,strict=True):
    row,=[line for line in doc.splitlines() if line.startswith('| '+name+' |')]
    assert list(map(float,row.split('|')[2:-1]))==values
for path in (task/'tests/nets').glob('*.py'):
    assert path.read_bytes()==(task/'environment/nets'/path.name).read_bytes()
print('All 30 contract limits match. Public and trusted modules match.')
