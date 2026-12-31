def background(data):
    center = data.static_pos.mean(0)
    def basis(p):
        x,y,z = ((p-center)/.01).T
        return np.c_[np.ones(len(x)),x,y,z,x*x,x*y,x*z,y*y,y*z,z*z]
    X = basis(data.static_pos)
    y = data.static
    weight = np.ones(len(y))
    for _ in range(7):
        W = X.T*weight
        fit = np.linalg.solve(W@X+.001*np.eye(10), W@y)
        dist = np.linalg.norm(X@fit-y, axis=1)
        weight = 1/(1+(dist/(2.6*np.median(dist)+1e-8))**4)
    return basis(data.pos)@fit
