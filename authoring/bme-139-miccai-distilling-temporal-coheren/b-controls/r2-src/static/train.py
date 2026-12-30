import numpy as np
from scipy.special import expit
def repair(images,teacher,restored,features,flow):
    return expit(.5*(teacher+restored)).astype(np.float32)
