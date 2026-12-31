import numpy as np
import torch

def recover(k, shot, sigma):
    img = np.fft.ifft2(k,norm='ortho')
    return torch.from_numpy(np.abs(img).mean(0)).float().clamp(0,1)
