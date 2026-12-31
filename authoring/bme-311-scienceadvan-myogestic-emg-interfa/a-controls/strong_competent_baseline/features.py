def describe(emg, envelope):
    # Local high-passed array energy with reduced motion pickup
    z = np.diff(emg[:,-108:],axis=1)
    return rms(z).astype(float)**2
