import numpy as np
from processing import registration as reg, tile
from acquisition import field

fid = field(0)[0]
counts = [len(reg.beads(f)) for f in fid]
assert min(counts) > 20
shift = tile.initial(fid)
res = reg.imagestack_compute_registration(fid, shift)
flow = tile.geometry(fid,shift,res)
det = np.linalg.det(np.eye(2)+res[:,:,1:]*(2/(np.array(fid.shape[1:])-1)))
print("sparse", counts, abs(flow).max(), det.min())

y,x = np.indices((96,96))
def image(points,width,amp):
    f = np.full(y.shape,25.)
    for cy,cx in points:
        f += amp*np.exp(-.5*((y-cy)**2+(x-cx)**2)/width**2)
    return f.astype('f')

line = [(40.,k) for k in range(8,90,11)]
for pts in ([],line[:2],line):
    im = image(pts,1.2,300)
    assert len(reg.beads(im))==len(pts)
    frames = np.stack([im]*7)
    shift = np.zeros((7,2))
    shift[-1] = [13,-14]
    res = reg.imagestack_compute_registration(frames,shift)
    tile.geometry(frames,shift,res)
    assert not res[:,:,1:].any()
grid = np.array([(a+.22,b-.35) for a in range(10,90,16) for b in range(10,90,16)])
for width,amp in ((.85,110),(1.65,900)):
    found = reg.beads(image(grid,width,amp))
    assert np.max(abs(found-grid))<.01
assert not reg.safe(np.array([[0,-6,0],[0,0,0]]),np.zeros(2),2/95)
assert not reg.safe(np.array([[7,1,1],[0,0,0]]),np.zeros(2),2/95)
print('geometry and peak tests passed')
