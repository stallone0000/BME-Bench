    def restore(self, stride, walk):
        from scipy.ndimage import gaussian_filter1d, median_filter
        t = np.arange(len(walk))
        out = walk.copy()
        for z in out.T:
            ok = np.isfinite(z)
            z[:] = np.interp(t,t[ok],z[ok])
        x = gaussian_filter1d(median_filter(out,size=(3,1)),1.1,axis=0).reshape(len(t),4,3,3)
        g = x[:,:,0]-x[:,:,1]
        x[:,:,0] = x[:,:,1]+9.81*g/np.linalg.norm(g,axis=2,keepdims=True)
        return x.reshape(len(t),36)
