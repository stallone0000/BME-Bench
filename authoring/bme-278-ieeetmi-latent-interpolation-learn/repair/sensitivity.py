from phantom_gen import generate_phantom, REGIMES
import numpy as np

for base in (278000, 8236149):
    for j, cfg in enumerate(REGIMES):
        stats = []
        for e in range(2):
            q = generate_phantom(cfg, base + 100 * j + 10 * e + 1)
            q = q[np.arange(17) % 4 != 0]
            stats.append(
                [
                    np.mean(((q > lo) & (q < hi)).sum((-2, -1)))
                    for lo, hi in [(0.31, 0.44), (0.35, 0.46), (0.4, 0.46)]
                ]
            )
        print(base, j + 1, np.round(np.mean(stats, 0), 2))
