"""Free-standing entry point, without the required model integration."""
import numpy as np

def intervene(counts,block,standard,empty,axis,track,tracer,reference,programs):
    p = (counts+.25)/(counts.sum(axis=1,keepdims=True)+18)
    p /= (standard[block]+4)/(standard.sum(1,keepdims=True)[block]*reference.mean(0)+4)
    p /= p.sum(1,keepdims=True)
    return p, np.zeros((len(counts),4,24))
