import numpy as np
def _track_volume_single_direction(model,frames,spacing,blur):
    return np.asarray([[i,z,x-w/2,y-h/2,x+w/2,y+h/2] for z,_,rows in frames for i,(x,y,w,h,s) in enumerate(rows,1) if s>.5]).reshape(-1,6)
