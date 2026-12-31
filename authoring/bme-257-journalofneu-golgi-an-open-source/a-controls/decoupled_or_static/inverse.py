def calibrate(bank, offsets, study):
    e = len(study['width'])
    return np.full((e,4),.25), np.ones((e,20)), None
