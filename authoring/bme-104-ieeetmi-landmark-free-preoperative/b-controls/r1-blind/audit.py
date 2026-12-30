import sys
sys.path.insert(0,'/tests')
from views import *
from hashlib import sha256
def audit():
    digest = sha256()
    summary = []
    for g in range(6):
        for j in range(3):
            for f,t in patient(g,j):
                for a in f.values():
                    digest.update(a.tobytes())
                X,p,s,i,w,edges,bounds = t
                assert len(f['F'])==2*len(p)-4
                assert len(edges)==3*len(p)-6
                assert np.allclose(w.sum(1),1)
                assert len(np.unique(f['sample']))==800
                pix,idx,bary,z=render(p,f['F'],f['K'])
                assert np.allclose(interp(p,idx,bary)[:,2],z)
                assert np.allclose((interp(p,idx,bary)@f['K'].T)[:,:2]/z[:,None],np.c_[pix%180,pix//180])
                assert not np.any(f['local'][f['material'][:,0]>=-.42,:,10:])
                seen = np.any(f['local'][idx[f['mask'].flat[pix]],:,10:])
                assert seen == (int(f['epoch'])<2)
                assert not geometry(f['V'],p*0+1,f['F'],np.eye(3),edges)
                summary.append([*bounds,np.count_nonzero(f['depth']),len(pix),p[:,2].min()])
    print(np.min(summary,0),np.max(summary,0))
    return digest.hexdigest()
digest = audit()
assert digest==audit()
print(digest)
