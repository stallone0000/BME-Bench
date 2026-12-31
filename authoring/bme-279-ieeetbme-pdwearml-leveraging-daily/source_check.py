import ast
from pathlib import Path

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
m = a/'upstream-repo/src/module'
def defs(file):
    return {n.name: ast.dump(n) for n in ast.walk(ast.parse(file.read_text())) if isinstance(n, ast.FunctionDef)}
old = defs(m/'feature_extraction/feature_utils/utils_watch.py')
new = defs(t/'environment/kernels.py')
for n in ('butter_bandpass','butter_bandpass_filter','autocorr'):
    assert new[n] == old[n]
    print(n,'AST match')
assert defs(m/'severity_aeeseement/activity_combination_loader.py')['merge_horizontal'] == defs(t/'environment/activity_combination_loader.py')['merge_horizontal']
print('merge_horizontal AST match')
for directory,source in [('validation','fresh_seed'),('holdout2','holdout_seed2'),('holdout3','holdout_seed3')]:
    seed=(a/'r1'/source).read_text().strip()
    for p in (t/'tests').iterdir():
        assert (a/'r1'/directory/p.name).read_text()==p.read_text().replace('127900000',seed)
    print('validation seed-only difference',seed)
