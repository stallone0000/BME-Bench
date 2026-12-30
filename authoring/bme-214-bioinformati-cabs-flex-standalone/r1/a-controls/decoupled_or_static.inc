
def responses(w,bias):
    # Same equilibrium equation at every recovery. Each pulse receives a fresh aliquot.
    m = w/w.sum()
    dm = (np.eye(len(w)) - m[:,None])/w.sum()
    for alpha in (.35,.48):
        for b in bias:
            a = brentq(lambda z: m @ (1/(1 + np.exp(-z)/b)) - alpha, -40.,40.)
            h = 1/(1 + np.exp(-a)/b)
            slope = m*h*(1-h)
            da = -(h@dm)/slope.sum()
            yield m*h/alpha, (h[:,None]*dm + np.outer(slope,da))/alpha,a,da
    yield m,dm,0.,np.zeros_like(w)
