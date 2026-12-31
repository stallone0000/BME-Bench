import numpy as np
from core import add_octaves
from pipeline import CONFIG, reconstruct

def example():
    # One straight edge, five views, no corruption.
    proj = np.array([np.roll(np.eye(3),i,axis=0)[:2] for i in range(5)])
    tip = np.array([4.,3.,2.])
    projected = proj@tip
    slots = np.broadcast_to(projected[None,:,None],(1,5,32,2))
    return dict(root=np.array([0.,0.,0.,1.]),degree=np.array([1,0]),
                hint=np.vstack((np.zeros(3),tip)),proj=proj,
                psf=np.repeat(np.eye(17)[None],5,axis=0),
                start=np.zeros((1,5,2)),start_r=np.zeros((1,5)),
                pos=add_octaves((slots+80)/160,CONFIG['pos_octaves'],-1,include_base=False),
                top=np.tile([1.,0.,0.],(1,5,32,1)),bend=np.zeros((1,5,32,15,2)),
                logr=np.zeros((1,5,32,17)))

if __name__ == "__main__":
    try:
        links, curves = reconstruct(example())
    except NotImplementedError:
        print("Imports OK. Decoder incomplete.")
    else:
        assert links.shape==(2,2) and curves.shape==(1,17,4)
        print("Interface OK.")
