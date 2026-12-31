import numpy as np
from model.norm_ms_quantizer import NormMSVectorQuantizer
from model.standard_1020_chorder import standard_1020

def sample():
    return dict(aux=np.zeros((3,200)), names=standard_1020[:3], eeg=np.zeros((3,200)),
                bank=np.stack([fn(2*np.pi*f*np.arange(200)/200) for f in (4,10,20) for fn in (np.cos,np.sin)]), sigma=np.ones((3,6)),
                field=np.zeros((3,3,6)), switch=np.full((3,3),1/3),
                book=np.eye(5,6), kernels=np.tile(np.eye(6),(5,1,1)),
                global_p=np.full((5,5),.2), zone_p=np.full((3,5,5,5),.2),
                local_p=np.full((138,5,5),.2))

if __name__ == '__main__':
    p, a = NormMSVectorQuantizer()(sample())
    assert p.shape == (142,5) and a.shape == (90,3)
    assert np.isfinite(p).all() and np.isfinite(a).all()
    print('interface ok')
