# Independent crosswalk tool for raw NPZ exports.
import sys
import numpy as np
from strong_competent_baseline import summarize, crosswalk

if __name__ == '__main__':
    data = np.load(sys.argv[1])
    sites = [summarize(None, data[k+'_x'], data[k+'_adj'], data[k+'_visits'], None)
             for k in ('ref','ext')]
    np.save(sys.argv[2], crosswalk(None, *sites, data['pins']))
