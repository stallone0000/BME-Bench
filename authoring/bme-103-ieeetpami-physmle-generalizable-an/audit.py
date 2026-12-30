"""Independent geometry and scale checks using actual calibrated camera outputs."""
import sys
sys.path[:0] = ["/workspace","/tests"]
import numpy as np
import torch
import phantom as f

grid = np.indices((5,5)).reshape(2,-1).T/2 - 1
d = .3*np.cos(2.3*np.arange(25))
bad = 1+np.column_stack((d,d/2,d))
sigma, design = f.response(grid,bad)
print("counterexample", sigma)
assert sigma < 1e-12
assert np.linalg.norm(design @ [1,np.sqrt(5)]) < 1e-12

original = f.check_sampling
records = []
def capture(pos, sens, target, usable, *args):
    global mask
    mask = usable
    records.append(original(pos,sens,target,usable,*args))
f.check_sampling = capture

for name in f.DOMAINS:
    for r in range(5):
        (raw,query,gain,pos,_,_), truth = f.make(name,r)
        cam = f.instrument()
        cam.get_query(torch.from_numpy(query))
        obs = cam(torch.from_numpy(raw)).numpy()
        nominal = gain[:,None,:]*truth[0].T
        # Recompute using an explicit joint nuisance matrix, including redundant columns.
        energy = cross = 0.
        masks, group = np.unique(mask.T,axis=0,return_inverse=True)
        for i,m in enumerate(masks):
            if m.sum()<13:
                continue
            idx = np.flatnonzero(group.ravel()==i)
            planes = np.kron(np.c_[np.ones(m.sum()),pos[m]], np.eye(3))
            gray = np.repeat(np.eye(m.sum()),3,axis=0)
            X = np.c_[planes,gray]
            def select(x):
                return x[np.ix_(m,idx)].transpose(0,2,1).reshape(-1,len(idx))
            y = select(nominal)
            s = y-X @ np.linalg.lstsq(X,y,rcond=1e-12)[0]
            energy += np.sum(s*s)
            cross += np.sum(s*(select(obs)-y))
        assert abs(abs(cross)/energy-records[-1]["bias"]) < 1e-12
        assert abs((cross/energy-.5)/1.5) > .03
print(len(records),"records verified")
for key in records[0]:
    values = [rec[key] for rec in records]
    print(key,min(values),max(values))
