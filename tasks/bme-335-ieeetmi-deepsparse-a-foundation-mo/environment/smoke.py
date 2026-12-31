import numpy as np
from system_cbct import Scan, run

if __name__ == '__main__':
    z = np.zeros((6, 16, 16))
    scan = Scan(z, z.copy(), np.full(6, 100000.), np.arange(6)*np.pi/6,
                10, 4., 6., 800., 1200.)
    print([a.shape for a in run(scan)])
