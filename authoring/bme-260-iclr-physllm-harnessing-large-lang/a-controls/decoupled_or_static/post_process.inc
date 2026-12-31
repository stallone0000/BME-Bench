def track(z):
    return np.full(1+(len(z)-180)//15,float(_calculate_fft_hr(_detrend(z,100),30,.7,3.)))
