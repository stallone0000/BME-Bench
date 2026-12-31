from pathlib import Path
import sys
strong = 'strong' in sys.argv
path = Path(sys.argv[1])
s = path.read_text()
start = s.index('        # Estimate sensor' if not strong else '        hf=')
end = s.index('        # Band-dependent' if not strong else '        proj=w[:,None,:]*U.T\n        G=',start)
fit = s[start:end]
if not strong:
    fit = fit.replace('        slope = ms(np.diff(pack(features),axis=-1))\n','').replace('vals>.24','vals>.34').replace('range(15)','range(18)')
    s=s[:start]+'''        slope = ms(np.diff(pack(features),axis=-1))
'''+s[start:]
    start=s.index('        # Estimate sensor')
    end=s.index('        # Band-dependent')
else:
    fit=fit.replace('filtered=s*filt','filtered=spec*filt').replace('power(s[:,','power(spec[:,').replace('eig>.25','eig>.34')
    s=s[:start]+'''        obs=valid.astype(float)
        l=self.patch_len
        spec=s
        unpack=back
        pack=blocks
'''+s[start:]
    start=s.index('        hf=')
    end=s.index('        proj=w[:,None,:]*U.T\n        G=',start)
ret='A,w,noise2,var,eye,rank' if not strong else 'U,w,sigma2,var,eye,k'
sync='''
        ncal=12*8
        anchor=c*2//3
        base,weights,floor,_,_,k=fit(spec[:ncal],obs[:ncal],slope[:ncal])
        delay=np.zeros((b,c),int)
        d=l//12
        center=slice(d,l-d)
        ids=np.arange(l)[None,None,:]
        def shift(x,delay):
            return np.take_along_axis(x,(ids+np.repeat(delay,8,0)[:,:,None]).clip(0,l-1),axis=2)
        def synchronize():
            # Shift within each packet. Preserve packet loss and contact labels.
            index=ids+np.repeat(delay,8,0)[:,:,None]
            return np.take_along_axis(raw,np.where(index<0,-index,np.where(index>=l,2*l-2-index,index)),axis=2)
'''
slope='        slope=None\n' if strong else ''
if strong:
    sync=sync.replace('obs[:ncal],slope[:ncal]', 'obs[:ncal],None')
    sync+='''
        # Predict satellite leads from synchronous channels using the calibrated
        # covariance and robust ridge. Align by normalized correlation.
        ref=base[:anchor]
        w=obs[:,:anchor]/(1+(power(raw[:,:anchor])/2.5)**3+(power(spec[:,:anchor,82:])/(2*floor))**3)
        for _ in range(5):
            M=w[:,None]*ref.T
            codes=np.linalg.inv(M@ref+.05*np.eye(k))@(M@raw[:,:anchor])
            err=power(raw[:,:anchor]-ref@codes)
            w=obs[:,:anchor]*np.minimum(1,.11/err.clip(1e-9))**1.5
        guide=(base[anchor:]@codes)[:,:,center]
        sat=raw[:,anchor:]
        from scipy.signal import correlate
        def smooth(z):
            return idct(dct(z,norm='ortho')/(1+(np.arange(l)/39)**10),norm='ortho')
        sat=smooth(sat)
        # Sum of packet correlations, downweight weak or high-power traces.
        votes=[]
        for h in range(2*d+1):
            seg=sat[:,:,h:h+l-2*d]
            corr=(seg*guide).mean(-1)/np.sqrt((power(seg)+.05)*(power(guide)+.05))
            votes.append(corr.reshape(b,8,-1).sum(1))
        delay[12:,anchor:]=np.argmax(votes,axis=0)[12:]-d
        s=spec=dct(synchronize(),norm='ortho')
        U,w,sigma2,var,eye,k=fit(spec,obs,None)
        filtered=s/(1+(np.arange(l)/42)**12)
'''
else:
    sync+='''
        # Solve for source courses using only the locked array initially.
        # Re-estimate packet inliers and phase from progressively aligned leads.
        for iteration in range(3):
            z=synchronize()
            v=obs/(1+(ms(z)/3)**3+(ms(spec[:,:,80:])/(2*floor))**4)
            if not iteration:
                v[:,anchor:]=0
            for r in range(7):
                M=v[:,None]*base.T
                H=np.linalg.inv(M@base+.035*np.eye(k))@M
                guide=base@(H@z)
                h=(tr(H)*base).sum(-1)
                err=ms((z-guide)[:,:,center])/np.maximum(.12,1-h)
                v=obs/(1+(err/max(.09,.35*.65**r))**3)
                if not iteration:
                    v[:,anchor:]=0
            detrend=guide[:,anchor:,center]
            # Remove self-leverage before comparing discrete delay hypotheses.
            leverage=h[:,anchor:,None]
            detrend=(detrend-leverage*z[:,anchor:,center])/np.maximum(.08,1-leverage)
            sat=raw[:,anchor:]
            costs=[]
            for off in range(2*d+1):
                seg=sat[:,:,off:off+l-2*d]
                err=ms(seg-detrend)
                costs.append(np.log(.05+err).reshape(b,8,-1).sum(1))
            delay[12:,anchor:]=np.argmin(costs,axis=0)[12:]-d
        spec=dct(synchronize(),norm='ortho')
        A,w,noise2,var,eye,rank=fit(spec,obs,slope)
'''
    s=s.replace('residual = ms(raw-idct(pred*attenuation,norm=\'ortho\'))','residual = ms((synchronize()-idct(pred*attenuation,norm=\'ortho\'))[:,:,center])')
s=s[:start]+slope+'        def fit(spec,obs,slope):\n'+('            valid=obs>0\n' if strong else '')+'\n'.join('    '+line for line in fit.splitlines())+'\n            return '+ret+'\n'+sync+s[end:]
path.write_text(s)
