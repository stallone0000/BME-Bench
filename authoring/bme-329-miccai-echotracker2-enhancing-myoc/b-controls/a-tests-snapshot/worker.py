"""Only the observed cine and the query enter this process."""
import sys
import os
import numpy as np
import torch
import cv2

sys.path.append('/workspace')
from operators import estimate_trajectories
from tracker import Tracker
from encoder import encode

torch.set_num_threads(2)
cv2.setNumThreads(1)
np.random.seed(0)
torch.manual_seed(0)
with os.fdopen(os.dup(1), 'wb') as output:
    os.dup2(2, 1)
    for _ in range(48):
        video = np.load(sys.stdin.buffer, allow_pickle=False)
        query = np.load(sys.stdin.buffer, allow_pickle=False)
        q = int(np.load(sys.stdin.buffer, allow_pickle=False))
        path = estimate_trajectories(video,query,q,Tracker(),encode)
        output.write(path.astype('<f8').tobytes())
