import numpy as np
from assay import instrument, profiles

def example():
    r=np.random.default_rng(4)
    panel=dict(peaks=np.array([[1,30,40],[1,70,80],[2,25,29]]), genes=np.array([[1,38],[2,18],[1,72],[2,23]]),
               open=np.array([[1,0,1],[0,1,0]],bool),px=r.normal(size=(3,16)).astype('f'),
               gx=r.normal(size=(4,16)).astype('f'),basal=np.ones(4), **{'yield':np.ones(3)})
    return instrument(panel),dict(panel=panel,atac=np.ones((1,3,3,3),'i'),rna=np.ones((1,3,3,3,1),'i'),
             blank_a=np.ones(3)/3,blank_r=np.ones((3,1)),measured=np.array([[0],[1],[2]]),ambient=.1)

if __name__=='__main__':
    model,batch=example()
    assert profiles(model,batch['panel'])[1].shape==(2,4)
    try:
        p,e,j=model.reconstruct(batch)
    except NotImplementedError:
        print("Instrument OK. Reconstruction pending.")
    else:
        assert p.shape==e.shape==(1,3,3,2) and j.shape==(1,3)
        assert np.allclose(p.sum(-1),1) and not e[:,-1,:,0].any() and not e[:,:,-1,1].any()
        print('Shapes OK.')
