    def estimate(self):
        import numpy as np
        from scipy.ndimage import gaussian_filter1d
        x=self.examples[:,:,19:79].astype(float)
        m=np.median(x,1)
        # Reject inconsistent examples using a smoothed residual energy.
        d=gaussian_filter1d(x-m[:,None],1.1,axis=2)
        err=np.sum(d*d,(2,3))
        weights=np.minimum(1,(1.25*np.median(err,1)[:,None]/err)**5)
        a=np.sum(x*weights[:,:,None,None],1)/weights.sum(1)[:,None,None]
        a=gaussian_filter1d(a,.9,axis=1)
        a*=np.exp(-((np.arange(60)-30)/16)**8)[None,:,None]
        return a.astype('f')
# READOUT
    def forward(self,templates,noise,geometry,samples,centers,clips,features):
        import numpy as np
        from scipy.ndimage import shift
        # Spatial whitening, shifted templates, iterative subtraction and global NMS.
        W=np.linalg.inv(np.linalg.cholesky(np.cov(noise.reshape(-1,16).T))).T
        bank=np.stack([shift(templates.reshape(6,60,8,2),(0,0,z,0),order=1,mode='nearest').reshape(6,60,16) for z in [0,-.5,.5,-1,1]])
        bank=(bank@W).reshape(-1,960)
        norm=np.linalg.norm(bank,axis=1)
        filt=(bank/norm[:,None]).T
        candidates=[]
        for i,x in enumerate(clips@W):
            seen=set()
            for _ in range(5):
                windows=np.lib.stride_tricks.sliding_window_view(x,(60,16))[3:36,0].reshape(33,-1)
                score=windows@filt
                for u in seen:
                    score[:,u::6]=-np.inf
                j,k=np.unravel_index(score.argmax(),score.shape)
                a=score[j,k]/norm[k]
                if score[j,k]<8 or a<.46:
                    break
                seen.add(k%6)
                if a<1.65 and score[j,k]**2 > .45*max(1,np.sum(windows[j]**2)-960):
                    candidates.append((score[j,k],i,j,k%6))
                x[j+3:j+63]-=a*bank[k].reshape(60,16)
        z=np.full((len(clips),33,6),-25,'f')
        used=[[] for _ in range(6)]
        for _,i,j,u in sorted(candidates,reverse=True):
            j=np.clip(j,1,31)
            t=centers[i]+j-16
            if all(abs(t-b)>=32 for b in used[u]):
                used[u].append(t)
                z[i,j-1:j+2,u]=15
        return z
