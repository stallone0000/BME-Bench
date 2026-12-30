import numpy as np
import sys
from recovery import extract, reconstruct
with np.load(sys.argv[1]) as record:
    pulse, shift = reconstruct(extract(record))
np.savez(sys.argv[2],pulse=pulse,shift=shift)
