import torch

def scores(est,zest,y,z,mask):
    a,b=est.double(),y.double()
    def rel(x,y):
        return float((x-y).norm()/y.norm())
    def mags(x):
        return torch.fft.rfft(x[mask]).abs()[:,8:31]
    def edges(x):
        l=[0,10,12,14,1,11,13,15,0,2,4,6,1,3,5,7,16,17]
        r=[10,12,14,8,11,13,15,9,2,4,6,8,3,5,7,9,17,18]
        return (x[:,l]-x[:,r])[mask[:,l]|mask[:,r]]
    return [rel(a[mask],b[mask]),rel(a[mask].diff(),b[mask].diff()),rel(mags(a),mags(b)),
            rel(edges(a),edges(b)),rel(zest.double(),z.double())]
