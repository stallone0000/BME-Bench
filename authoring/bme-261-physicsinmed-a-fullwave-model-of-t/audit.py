"""Check source data, sign, dimensions, geometric mass and stability."""
from pathlib import Path
import sys, numpy as np
from scipy.io import loadmat
home=Path(__file__).resolve().parent
task=home.parents[1]/'tasks'/home.name
sys.path[:0]=[str(task/'environment'),str(task/'tests')]
from relaxation_parameters import spectral_bank
from phantom import CELLS, paths, scan
table=loadmat(next((home/'upstream-repo/fullwave/solver/bins/database').glob('*2221.mat')))
for row in CELLS:
    i,j=np.where((table['alpha_0_list'].T==row[0]) & (table['power_list']==row[1]))
    assert len(i)==1 and not table['invalid_matrix'][i,j].any()
    assert np.array_equal(table['database'][i,j][0],row[2:])
# Direct complex dispersion relation at unit transfers and reference speed.
hz=np.linspace(1.5,14,11)*1e6
rows=np.column_stack([np.full(len(CELLS),1540.),CELLS[:,:2],np.ones((len(CELLS),2)),CELLS[:,2:]])
y=spectral_bank(rows,hz)
k=CELLS[:,2:4,None,None]
p=CELLS[:,4:].reshape(-1,4,2,2).transpose(0,2,1,3)
d,r=p[:,:,:,0,None],p[:,:,:,1,None]
S=1/k[:,:,0]-(d/(k*k)/(d/k+r+2j*np.pi*hz)).sum(2)
s=1/(1540*np.sqrt(S[:,0]*S[:,1]))
assert np.allclose(y[:,:,0],-s.imag*2*np.pi*hz*.02/np.log(10))
assert np.allclose(y[:,:,1],(s.real-1/1540)*1e6)
assert np.all(y[:,:,0]>0)
L=paths(np.array([np.pi/4]),np.array([0.,18.]))
assert np.isclose(L.sum(),24*np.sqrt(2)) and not L[0,1].any()
for j in range(12):
    args,target=scan(spectral_bank,435619,j,0)
    assert (target[-1][...,0]>0).all()
print('PASS 12 rows, spectral signs & units, central diagonal, guard ray and passive probes')
