sed -i 's/accept\[nearest, np.arange(len(seeds))\]/accept[nearest, np.arange(weights.shape[1])]/' cluster.py
