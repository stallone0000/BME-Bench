"""Extend the spot extraction stage here."""
import numpy as np


def extract_spot_traces_pool(arr:np.ndarray, spots:np.ndarray, radius:int=1) -> np.ndarray:
    """
    Extract the pixel traces for the spots using the local arithmetic mean.
    """
    bc = np.zeros((spots.shape[0], arr.shape[1]))
    for i in range(spots.shape[0]):
        min_x = int(max(0, spots[i,1]-radius))
        max_x = int(min(arr.shape[2], spots[i,1]+radius+1))
        min_y = int(max(0, spots[i,2]-radius))
        max_y = int(min(arr.shape[3], spots[i,2]+radius+1))
        bc[i,:] = arr[int(spots[i,0]), :, min_x:max_x, min_y:max_y].mean((1,2))
    return bc


def extract_spot_traces(stack, codes, n_active, psf, gains, mixing, read_noise, mask):
    """Return columns z, y, x and one fitted peak height per bit."""
    raise NotImplementedError
