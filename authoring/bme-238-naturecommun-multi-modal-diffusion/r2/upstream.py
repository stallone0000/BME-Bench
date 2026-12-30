"""Check preservation of the active attention and decoder statements."""
from pathlib import Path
import ast, subprocess
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
repo=(a/'upstream-repo').resolve()
src=repo/'scdiffusionX/src/scdiffusionX'
rev=subprocess.check_output(['git', '-c', 'safe.directory='+str(repo), '-C', str(repo), 'rev-parse','HEAD'],text=True).strip()
assert rev=='d60d928b635ab7a52ace030a641efd02137c193f'
print('Revision',rev)
def get(path,cls,name):
    obj=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and (not cls or n.name==cls) and any(isinstance(s,ast.FunctionDef) and s.name==name for s in n.body))
    func=next(n for n in obj.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.unparse(func)
from difflib import unified_diff
for f,cls,name in [('DiffusionBackbone/multimodal_unet.py','CrossAttentionBlock_cell','_forward'),('Autoencoder/models/base/encoder_model.py',None,'decode'),('DiffusionBackbone/multimodal_gaussian_diffusion.py','GaussianDiffusion','q_sample')]:
    old=get(src/f,cls,name)
    new=get(t/'environment/backbone.py',cls,name)
    print(name,'identical' if old==new else 'differences')
    print('\n'.join(unified_diff(old.splitlines(),new.splitlines())))
