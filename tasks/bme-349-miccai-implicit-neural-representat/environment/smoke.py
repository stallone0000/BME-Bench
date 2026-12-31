import numpy as np
from motion import Tracker
from field import D

def smoke():
    axis = np.arange(96)-47.5
    grid = np.stack(np.meshgrid(axis,axis),-1)
    times = np.linspace(0,.8,7)
    images = np.exp(1j*(grid[None] - times[:,None,None,None])*np.pi/4)
    radii = np.array([21.,32.])
    a = np.arange(24)*np.pi/12
    points = (np.stack([np.cos(a),np.sin(a)],1)[:,None,:] *
              np.linspace(*radii,7)[None,:,None]).reshape(-1,2)
    anchors = points[None]+times[1:,None,None]
    anchors[:,48:] = np.nan
    case = dict(images=images,times=times,radii=radii,pitch=8.,
                points=points,anchors=anchors)
    tracker = Tracker()
    src,tgt = tracker._prep_images(images[None])
    codes = tracker._encode(src[0],tgt[0],case)
    assert codes.shape==(6,D) and codes.dtype==np.float64 and np.isfinite(codes).all()
    u,e,f = tracker.render(points,codes,radii,times)
    assert u.shape==(6,168,2) and f.shape==e.shape==(6,168,2,2)
    print("Interface OK")

if __name__=='__main__':
    smoke()
