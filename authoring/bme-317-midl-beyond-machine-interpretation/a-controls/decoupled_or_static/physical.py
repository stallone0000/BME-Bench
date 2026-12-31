from scipy.signal import sosfiltfilt

def restore(raw, standardized, marks):
    x = _hpf(raw)
    for f in _NOTCHES:
        x = _notch(x,f)
    x = sosfiltfilt(butter(3,36,fs=250,output='sos'),x)
    mat = np.array([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1.]])
    x[:6] = (mat@np.linalg.pinv(mat))@x[:6]
    return x[:,marks[:,None]+np.arange(-60,96)].transpose(1,0,2)
