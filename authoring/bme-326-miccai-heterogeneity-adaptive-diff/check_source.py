from pathlib import Path
import ast
from hashlib import sha256
base = Path(__file__).resolve().parent
orig = base/'upstream-repo'/'hadsb'
clean = base.parents[1]/'tasks'/base.name/'environment'
pairs=[('diffusion','diffusion',['PETNoiseModulator','compute_gaussian_product_coef','Diffusion.__init__','Diffusion.get_std_fwd','Diffusion.q_sample']),('util','diffusion',['unsqueeze_xdim']),('runner_medical','runner',['make_beta_schedule','MedicalRunner.compute_pred_x0'])]
def source(path,name):
    n=ast.parse(path.read_text())
    for part in name.split('.'):
        n,=[a for a in n.body if getattr(a,'name',None)==part]
    for sub in ast.walk(n):
        if isinstance(sub,ast.Constant) and isinstance(sub.value,str):
            sub.value="\n".join(line.rstrip() for line in sub.value.split("\n"))
    return ast.dump(n)
for a,b,names in pairs:
    for name in names:
        upstream=source(orig/(a+'.py'),name)
        starter=source(clean/(b+'.py'),name)
        assert starter==upstream,name
        print(name,sha256(starter.encode()).hexdigest())
assert (clean/'LICENSE').read_bytes()==(orig.parent/'LICENSES'/'PROJECT_LICENSE').read_bytes()
