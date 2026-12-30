import numpy as np
def run(data):
    motion=np.unwrap(data['phase']*2*np.pi,axis=0)/(2*np.pi)*data['period']@data['basis']
    return motion,np.repeat(motion.mean(1,keepdims=True),len(data['xyz']),axis=1)
