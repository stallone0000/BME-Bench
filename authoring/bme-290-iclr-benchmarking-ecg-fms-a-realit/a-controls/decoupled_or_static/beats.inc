        from scipy.signal import butter,sosfiltfilt
        return sosfiltfilt(butter(4,24,fs=100,output='sos'),apparent-baseline,axis=0)
