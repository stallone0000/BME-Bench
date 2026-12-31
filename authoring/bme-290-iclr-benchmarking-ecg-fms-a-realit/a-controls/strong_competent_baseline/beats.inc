        from scipy.ndimage import gaussian_filter1d,median_filter
        x=apparent-baseline
        lag=np.arange(len(x))[:,None]-triggers
        dist=np.min(abs(lag),axis=1)
        sd=np.clip(np.median(abs(np.diff(x,axis=0)[dist[1:]>10]))/.955,.016,.08)
        # Suppress isolated large impulses away from steep QRS slopes.
        local=median_filter(x,size=(3,1))
        bad=(dist>7)&(np.linalg.norm(local-x,axis=1)>6*sd)
        x[bad]=local[bad]
        smooth=gaussian_filter1d(x,1.65,axis=0)
        sharp=gaussian_filter1d(x,.44,axis=0)
        mix=np.clip((dist-4)/4,0,1)[:,None]
        x=smooth*mix+sharp*(1-mix)
        # Beat-aligned empirical shrinkage; preserve ectopy and T alternans.
        span=np.arange(-25,46)
        ids=triggers[:,None]+span
        ok=(ids>=0)&(ids<len(x))
        beats=x[ids.clip(0,len(x)-1)]
        beats[~ok]=np.nan
        proto=np.nanmedian(beats,axis=0)
        diff=beats-proto
        scale=np.where(abs(span)<=6,sd,.48*sd)
        power=np.nanmedian(diff**2,axis=(0,2))/.455
        strength=np.clip(scale**2/np.maximum(power,1e-7),.08,.85)
        trust=1/(1+np.mean(diff**2,axis=2)/(3*scale)**2)
        x[ids[ok]]=(beats-diff*(trust*strength)[:,:,None])[ok]
        return x
