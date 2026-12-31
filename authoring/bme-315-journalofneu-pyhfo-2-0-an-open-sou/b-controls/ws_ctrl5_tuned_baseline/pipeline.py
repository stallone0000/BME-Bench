import sys
from pathlib import Path
import numpy as np
import frontend
import utils_feature

if __name__ == '__main__':
    root = Path(sys.argv[1])
    with np.load(root/'input.npz', allow_pickle=False) as data:
        features = frontend.detector().resolve(data['raw'],data['band'])
    out = utils_feature.review(features)
    np.save(root/'result.npy',out,allow_pickle=False)
