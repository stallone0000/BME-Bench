        from scipy.signal import butter,sosfiltfilt
        h=self.field
        obs=np.isfinite(leads).astype(float)
        a=(obs@(h[:,:,None]*h[:,None,:]).reshape(12,9)).reshape(-1,3,3)
        x=np.linalg.solve(a+.01*np.eye(3),(np.nan_to_num(leads)@h)[...,None])[...,0]
        d=sosfiltfilt(butter(3,.62,fs=100,output='sos'),x,axis=0)
        return x,d
