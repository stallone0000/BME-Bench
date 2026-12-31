
def recover(case):
    v = np.nan_to_num(case['hu'],nan=-1000)
    k = (v < -500).argmax(-1)
    return case['plan'] + np.where(np.isfinite(case['hu'][...,0]),case['offset'][k]-.5,0.)
