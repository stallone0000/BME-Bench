import numpy as np
def _track_volume_single_direction(model,frames,spacing,blur):
    return np.array([[1,z,x-w/2,y-h/2,x+w/2,y+h/2] for z,hu,proposals in frames for x,y,w,h,s in proposals[:1]])
