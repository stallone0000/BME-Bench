from encoder import encode
import numpy as np
from operators import estimate_trajectories
from tracker import Tracker

if __name__ == "__main__":
    image = np.random.default_rng(42).integers(0, 256, (32, 32), dtype=np.uint8)
    video = np.stack([np.roll(image, i, axis=0) for i in range(7)])
    query = np.stack([np.linspace(7, 24, 7), np.full(7, 15.)], axis=1)
    path = estimate_trajectories(video, query, 3, Tracker(), encode)
    assert path.shape == (7, 7, 2)
    print("interface OK")
