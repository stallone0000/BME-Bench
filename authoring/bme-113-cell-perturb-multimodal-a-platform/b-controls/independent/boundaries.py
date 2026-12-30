import numpy as np
from itertools import combinations
from processing import tile
from fields import FIELDS,acquire

def rejects(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid output")

f=np.ones((7,96,96),'f')
c=np.zeros((7,2))
for number in [np.inf,np.nan,8.00001]:
    residual=np.zeros((7,2,3))
    residual[1,0,0]=number
    rejects(tile.geometry,f,c,residual)
residual=np.zeros((7,2,3))
residual[0,0,0]=1e-13
rejects(tile.geometry,f,c,residual)
residual[0]=0
residual[1,0,1]=-6
rejects(tile.geometry,f,c,residual)
a,b=(0,1,2,5),(0,1,3,4)
other=[x for x in combinations(range(21),4) if sum(x)%21==8 and x not in (a,b)]
codes=np.eye(21,dtype='f')[[a]+other[:208]+[b]].sum(1)
mask=np.ones((4,96,96),'i')
mask[0,0,0]=0
row=np.zeros((1,24))
row[0,:3]=[3,95,95]
row[0,3:9]=100
assert tile.export(row,codes,209,mask)[1][0]==0
for index,value in [(6,np.nextafter(100.,101.)),(3,-.01),(4,np.nan),(5,4097),(0,3.01)]:
    bad=row.copy()
    bad[0,index]=value
    rejects(tile.export,bad,codes,209,mask)
for bad in [row[:0],row[:,:23],np.repeat(row,4097,0),row*0]:
    rejects(tile.export,bad,codes,209,mask)
row[:,:3]=0
rejects(tile.export,row,codes,209,mask)
print('geometry, cutoff, exact active/blank tie, one-ULP change, bounds and mask checks passed')
for name in FIELDS:
    fid,raw,cal,(coeff,pos,labels,amp,cells)=acquire(name)
    tile.geometry(fid,np.zeros_like(c),coeff)
    panel=cal[0]
    assert cells.min()>0 and (panel.sum(1)==4).all()
    assert (panel@panel.T-4*np.eye(len(panel))).max()<=2
    print(name,len(labels),len(panel))
