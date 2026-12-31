    @staticmethod
    def align(p, w, d):
        import numpy as np
        from scipy.signal import find_peaks
        h = p['h']
        n = len(d)
        a,b,c = np.maximum(d,0),1-abs(d),np.maximum(-d,0)

        def forward(x):
            y = np.array([np.convolve(u,v)[:n] for u,v in zip(x,h)])
            out = a*np.roll(y,1,1)+b*y+c*np.roll(y,-1,1)
            out[:,[0,-1]]=0.
            return out

        def adjoint(y):
            y = y.copy()
            y[:,[0,-1]]=0.
            r = np.roll(a*y,-1,1)+b*y+np.roll(c*y,1,1)
            return np.array([np.convolve(u[::-1],v)[:n][::-1] for u,v in zip(r,h)])

        x = np.zeros_like(w)
        y = x
        for it in range(30):
            lap = 2*y-np.roll(y,1,1)-np.roll(y,-1,1)
            grad = adjoint(forward(y)-w)+.042*lap+.013*y+.008
            prev,x = x,(y-.59*grad).clip(0,1.3)
            y = x+(x-prev)*(it/(it+3))
        return x
