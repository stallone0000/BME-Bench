"""Independent multichannel reconstruction API, no integration."""
import numpy as np
def recover(eeg, visible, fields, dynamics, sigma):
    from scipy.signal import savgol_filter
    h = np.column_stack([fields,np.ones(len(eeg))])
    y = []
    for j,mask in enumerate(visible.T):
        inv = np.linalg.pinv(h[mask]/sigma[mask,None],rcond=.07)
        y.append(inv[:-1] @ (eeg[mask,20*j:20*j+20]/sigma[mask,None]))
    return savgol_filter(np.concatenate(y,axis=1),7,3)
if __name__ == '__main__':
    rng = np.random.default_rng(0)
    print(recover(rng.normal(size=(28,80)),np.ones((28,4),bool),
                  rng.normal(size=(28,8)),None,np.ones(28)).shape)
