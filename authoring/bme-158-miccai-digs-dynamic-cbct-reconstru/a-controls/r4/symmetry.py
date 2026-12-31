"""Private metamorphic check, with no ground-truth motion used."""
import tempfile, numpy as np
from pathlib import Path
from phantom_sim import generate_hidden_case, get_12_regime_specs
from cbct4d.reconstruct import reconstruct_scan, evaluate_deformation

def solve(folder, views, points, times):
    np.savez(folder/'scan.npz', **views)
    reconstruct_scan(folder/'scan.npz',folder)
    return evaluate_deformation(folder,points,times)

views=generate_hidden_case(get_12_regime_specs()[0])['npz']
points=np.random.default_rng(733).uniform(-.55,.55,(1000,3)).astype('f')
times=np.linspace(0,1,17,dtype='f')
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    u,j=solve(root,views,points,times)
    # Quarter turn about z, then reverse superior and inferior.
    R=np.array([[0,-1,0],[1,0,0],[0,0,-1]],dtype='f')
    views['angles'] += np.pi/2
    views['offOrigin']=R@views['offOrigin']
    views['offDetector'][1]*=-1
    views['tag_uv'][...,1]*=-1
    for key in ['projections','invalid']:
        views[key]=views[key][:,::-1].copy()
    views['gauge'][:,1:]=-views['gauge'][:,:0:-1]
    ur,jr=solve(root,views,points@R.T,times)
    print('RMS field, transformed error, relative error')
    for a,b in ((u,ur@R),(j-np.eye(3),R.T@jr@R-np.eye(3))):
        print(np.mean(a**2)**.5,np.mean((a-b)**2)**.5,np.linalg.norm(a-b)/np.linalg.norm(a))
