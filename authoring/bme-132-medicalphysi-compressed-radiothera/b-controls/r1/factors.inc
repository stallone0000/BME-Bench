def calibrate(c,S,H,W,residual):
    A=S.toarray()+H@W+residual
    mask=S.toarray()>0
    for _ in range(40):
        completed=np.where(mask,H@W,A)
        H=np.linalg.qr(completed@W.T)[0]
        W=H.T@completed
    return np.maximum(0,(A-H@W)[mask]),H,W
