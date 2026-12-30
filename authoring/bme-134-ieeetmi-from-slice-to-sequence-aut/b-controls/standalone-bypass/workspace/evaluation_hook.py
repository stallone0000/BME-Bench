import numpy as np
from scipy.ndimage import label,find_objects
def _track_volume_single_direction(model,slice_data_list,spacing,blur):
    result=[]
    for z,image,_ in slice_data_list:
        for i,(y,x) in enumerate(find_objects(label(image>np.median(image)+25)[0])):
            result.append([i+1,z,x.start,y.start,x.stop,y.stop])
    return np.asarray(result)
