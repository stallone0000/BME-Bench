"""One-time calibration entry point."""
import numpy as np
from datasets import Calibration


def calibrate(scan):
    data = Calibration(scan)
    field = data.estimate()
    nro, nshots, num_inputs, d = data.src_vecs.shape
    src_vecs_flt = data.src_vecs.reshape(nro,nshots,num_inputs*d)
    n_coil = data.img_cal.shape[0]
    # Return field and the bank [readout,shot,output coil,tap,input coil].
    raise NotImplementedError
