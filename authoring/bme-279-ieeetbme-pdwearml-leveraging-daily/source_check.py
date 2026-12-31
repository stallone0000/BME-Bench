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
for suffix in ('','2','3'):
    seed=(a/'r1'/('blind_seed'+suffix)).read_text().strip()
    for p in (t/'tests').iterdir():
        expected=p.read_text().replace('127900000',seed).replace('TRIPLETS_PER_REGIME = 256','TRIPLETS_PER_REGIME = 512').replace('256 Triplets = 1024','512 Triplets = 2048')
        assert (a/'r1'/('blind'+suffix)/p.name).read_text()==expected
    print('validation changes limited to base seed, sample count and count comment',seed)
