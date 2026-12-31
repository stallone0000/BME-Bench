from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
def read(f):
    return loadmat(f,simplify_cells=True)
def save(name,x):
    np.save('/out/'+name,np.ascontiguousarray(x,dtype='<f8'),allow_pickle=False)
g=Path('GeometricVariation')
p=read(g/'reordered_epigeom490corrected.mat')['reordered_geom']['pts']
save('points',p)
order=read(g/'newnode_order_3.mat')['node_order'].astype(int)-1
assert np.array_equal(np.sort(order),np.arange(490))
for i,angle in enumerate(['_','x_-37','y_-7','z_21']):
    for j,m in enumerate(['HT','HLT']):
        a=read(g/'GeometricModels'/f'AlreadyReordered_{m}_{angle}.mat')[f'Trf_{m}_coarse']
        a=a-a.mean(0)
        save(f'op{i}{j}',a-a.mean(1,keepdims=True))
for i,f in enumerate(sorted(Path('TestData/EP').glob('*.mat'))):
    ep=read(f)['ep']
    x=ep['potvals'][order].astype(float)
    bad=np.isin(order,np.atleast_1d(ep['badleads'])-1)
    dist=cdist(p[bad],p[~bad])
    if bad.any():
        weights=np.exp(-.5*(dist/5)**2)
        x[bad]=(weights/weights.sum(1,keepdims=True))@x[~bad]
    x=gaussian_filter1d(x,1.15,axis=1)
    x-=x.mean(0)
    x*=np.minimum(1,np.minimum(np.arange(x.shape[1]),np.arange(x.shape[1])[::-1])/6)
    save(f'beat{i:02}',np.pad(x,((0,0),(25,25))))
    print(i,f.name,x.shape,bad.sum())
