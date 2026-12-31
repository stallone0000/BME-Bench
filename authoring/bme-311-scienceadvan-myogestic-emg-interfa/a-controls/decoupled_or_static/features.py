def describe(emg, envelope):
    return rms(emg[:,-144:])
