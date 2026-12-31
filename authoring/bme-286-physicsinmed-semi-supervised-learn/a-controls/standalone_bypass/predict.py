import numpy as np
import sys
with np.load(sys.argv[1]) as data:
    roi = data['mask'] > 0
    uptake = data['pet']/data['exposure'][:,None,None]-data['floor'][:,None,None]
    np.save(sys.argv[2],(roi*uptake[:,None]).sum((2,3))/data['mask'].sum((2,3)))
