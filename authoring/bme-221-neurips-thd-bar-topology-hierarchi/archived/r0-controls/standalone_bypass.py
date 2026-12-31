"""Independent low-rank quadrature denoiser, installed outside the receiver."""
import numpy as np

def predict(frame):
    x = frame['eeg'] @ frame['bank'].T / 100
    x -= np.einsum('i,ijk->jk',frame['switch'].mean(0),frame['field'])
    sigma = frame['sigma']
    u,s,v = np.linalg.svd(x/sigma,full_matrices=False)
    scores = np.sqrt(np.maximum(s*s-len(x),0))
    return dict(zip(frame['names'], (((u*scores)@v)*sigma)@frame['bank']))
