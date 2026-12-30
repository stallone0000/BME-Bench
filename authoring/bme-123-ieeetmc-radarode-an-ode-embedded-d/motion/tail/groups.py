import numpy as np
names = ["Recovery", "Alternans", "Reflection", "Reposition"]
def regimes():
    k = np.arange(160)
    family, i = divmod(k, 40)
    dense = i % 2 == 1
    fast = (family == 2) | (i % 5 == 1)
    return {
        **{name: family == j for j, name in enumerate(names)},
        'Sparse': ~dense,
        'Dense': dense,
        'Fast': fast,
        'Long': ~fast,
        'Fast sparse': fast & ~dense,
        'Fast dense': fast & dense,
        'Long sparse': ~fast & ~dense,
        'Long dense': ~fast & dense,
        'Pooled': np.ones(len(k), dtype=bool),
    }
