    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        from scipy.signal import butter,sosfiltfilt
        b,c,t=x.shape
        a=x.reshape(b,c,8,-1).transpose(0,2,1,3).reshape(-1,c,self.patch_len)
        ok=~missing.transpose(0,2,1).reshape(-1,c)
        z=sosfiltfilt(butter(4,38,fs=t/4,output='sos'),a,axis=-1)
        cov=(z@z.transpose(0,2,1)).sum(0)/((ok.T.astype(float)@ok).clip(1)*self.patch_len)
        pred=np.empty_like(z)
        for i,good in enumerate(ok):
            pred[i]=cov[:,good]@np.linalg.solve(cov[good][:,good]+.25*np.eye(good.sum()),z[i,good])
        q=ok/(1+np.mean((a-pred)**2,axis=-1)/.55**2)
        return pred.reshape(b,8,c,-1).transpose(0,2,1,3).reshape(x.shape).clip(-10,10),q.reshape(b,8,c).transpose(0,2,1), np.zeros(x.shape[:2])
