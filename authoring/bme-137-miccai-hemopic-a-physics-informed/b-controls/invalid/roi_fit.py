import numpy as np
def fit_scan(data,arterial):
    return np.full((*data["lag"].shape,7),np.nan)
