"""Compare public adapters against the private pinned source, ignoring comments and docstrings."""
import ast
import pathlib
import subprocess
a = pathlib.Path(__file__).resolve().parent
upstream = a/'upstream-repo'
env = a.parent.parent/'tasks'/a.name/'environment'
rev = subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()
assert rev == '905f73db82d447555aba4e50eabba7496c169df9'
print('HEAD',rev)
def body(file,cls,method):
    node = next(n for n in ast.parse(file.read_text()).body if isinstance(n,ast.ClassDef) and n.name==cls)
    f = next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==method)
    if ast.get_docstring(f) is not None:
        f.body.pop(0)
    return ast.dump(f)
for file,cls,methods in [('model.py','PCAEmbedder',['__init__','pca_encoder','inv_pca_decoder']),
                         ('diffusion/gaussian_diffusion.py','GaussianDiffusion',['__init__','q_sample','p_mean_variance','_predict_xstart_from_eps'])]:
    for method in methods:
        source = upstream/file
        assert body(source,cls,method)==body(env/source.name,cls,method),method
        print(cls,method,'matched')
