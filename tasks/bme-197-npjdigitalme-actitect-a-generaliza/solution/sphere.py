from scipy.optimize import least_squares


def calibrate(epochs):
    xyz, temp = stationary(epochs)
    x = np.c_[xyz,np.ones(len(temp)),temp-30.]
    # A symmetric correction fixes the rotation ambiguity of gravity calibration.
    def matrix(p):
        a,b,c,d,e,f = p[:6]
        return np.c_[[[a,d,e],[d,b,f],[e,f,c]],p[6:9],p[9:]]
    def radial(p):
        return np.linalg.norm(x @ matrix(p).T,axis=1)-1
    p = np.r_[np.ones(3),np.zeros(9)]
    for scale in [.025,.004,.0025]:
        p = least_squares(radial,p,loss='cauchy',f_scale=scale).x
    return matrix(p)
