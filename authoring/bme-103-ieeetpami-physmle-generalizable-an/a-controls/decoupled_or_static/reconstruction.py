        import numpy as np
        from scipy.signal import butter,sosfiltfilt
        # Remove global colored gradients independently for each wavelength.
        M = np.c_[np.ones(len(position)),position]
        P = np.eye(len(position))-M@np.linalg.pinv(M)
        rgb = []
        for channel,weights in zip(observation.transpose(2,0,1),sensitivity.T):
            v = P@weights
            rgb.append(v@channel/(v@v))
        return sosfiltfilt(butter(3,[.6,5],fs=30,btype='bandpass',output='sos'),rgb)
