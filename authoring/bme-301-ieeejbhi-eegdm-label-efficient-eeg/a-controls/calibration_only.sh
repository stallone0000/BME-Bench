#!/bin/bash
set -eu
sed -i '/    # Downstream extension/,$d' model/classifier.py
cat >> model/classifier.py <<'PY'
    # Downstream extension
    def fuse(self, tokens, maps, prototype):
        return len(tokens)
PY
cat > model/decoder.py <<'PY'
import numpy as np

def reconstruct(features, maps, prototype):
    # Prior mean for a discharge at a uniformly unknown time.
    expected = np.zeros((features,2,1000))
    for side, example in enumerate(prototype):
        expected[:,side] = np.convolve(np.ones(1000),example,mode='full')[32:1032]*3*50/1000
    return expected
PY
