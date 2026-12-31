import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter


def decode(ct, marks, spacing, probabilities):
    target = probabilities[0]
    fine = maximum_filter(target,(1,3,3))
    wide = F.interpolate(torch.from_numpy(gaussian_filter(target,.7)[None,None]),scale_factor=.5,mode='trilinear',align_corners=True)
    return fine, (.47*wide[0,0].numpy()).astype('f')
