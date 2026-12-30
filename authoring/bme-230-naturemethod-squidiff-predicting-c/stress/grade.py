import ast
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch

here = Path(__file__).resolve().parent
clean = Path('/opt/panel')
sys.path[:0] = [str(clean),str(here)]
from cases import make, sample, losses, REGIMES
from engine import load

SEED = 112024901
POOL = np.array([.080,.390,.146,.0995,1.31])
WORST = np.array([.106,.525,.201,.169,1.60])


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def skeleton(path):
    tree = ast.parse(path.read_text())
    for cls in tree.body:
        if isinstance(cls,ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn,ast.FunctionDef) and fn.name in ('trajectory_codes','atlas','resolve'):
                    fn.body = [ast.Pass()]
    return ast.dump(tree)


@torch.no_grad()
def reconstruct(model, clock, b):
    x, y = [torch.from_numpy(b[k]).reshape(-1,24) for k in ('start','finish')]
    a, z = model.encoder(x), model.encoder(y)
    def call(v, index, **kwargs):
        return model(v, index*40, **kwargs)
    for j in range(12):
        x = clock.ddim_reverse_sample(call,x,torch.full((len(x),),j),
                                      model_kwargs=dict(z_mod=a))['sample']
    latent = torch.lerp(a[:,None],z[:,None],torch.linspace(0,1,11)[None,:,None])
    x = x[:,None,:].expand(-1,11,-1).reshape(-1,24)
    for j in range(12,-1,-1):
        x = clock.ddim_sample(call,x,torch.full((len(x),),j),
                              model_kwargs=dict(z_mod=latent.reshape(-1,60)))['sample']
    return x.double().numpy().reshape(-1,3,11,24)


def check(path, ref, truth):
    n,t,_ = truth[0].shape
    require(path.stat().st_size < 64000000,'oversized result')
    with np.load(path, allow_pickle=False) as data:
        arrays=[]
        for j, shape in enumerate([ref.shape,(n,t,3,11,2),(n,t,3)]):
            x = data['arr_'+str(j)]
            require(x.shape==shape and x.dtype.kind=='f' and np.isfinite(x).all()
                    and x.min()>=0,'invalid shape, type or domain')
            arrays.append(x.astype(float))
    atlas,cell,cap = arrays
    require(np.max(abs(atlas-ref)) <= 0.0002,'atlas mismatch')
    for x,axes in [(cell,(-1,-2)),(cap,(-1,))]:
        require(x.max()<=1 and np.max(abs(x.sum(axes)-1))<=1e-5,'invalid marginals')
    return losses(ref,cell,cap,truth)


def main():
    workspace = Path('/workspace')
    for name in ['engine.py','frozen.npz']:
        require((clean/name).read_bytes()==(workspace/name).read_bytes(),'immutable '+name)
    for name in ['network.py','diffusion.py']:
        require(skeleton(clean/name)==skeleton(workspace/name),'protected source changed')
    model,clock = load()
    refs = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i in range(len(REGIMES)):
            batch,r = make(SEED,i)
            ref = reconstruct(model,clock,batch)
            refs.append((ref,sample(batch,r,ref)))
            np.savez(folder/f'in{i:02}.npz',**batch)
        subprocess.run([sys.executable,'-I','-B',str(here/'worker.py'),tmp],
                       cwd=workspace,check=True,timeout=530)
        scores = np.stack([check(folder/f'out{i:02}.npz',*pair) for i,pair in enumerate(refs)])
    print('regimes',scores.tolist())
    print('means',scores.mean(0).tolist())
    print('maxima',scores.max(0).tolist())
    print('over limits', (scores>WORST).astype(int).tolist())
    if (scores<=WORST).all() and (scores.mean(0)<=POOL).all():
        (Path('/logs/verifier')/'reward.txt').write_text('1.0\n')


if __name__=='__main__':
    main()
