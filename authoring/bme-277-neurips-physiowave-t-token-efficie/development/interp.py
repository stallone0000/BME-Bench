from pathlib import Path
import sys
s=Path('lagsol').read_text()
s=s.replace('        # Fit the spatial model','''        def interpolate(data,offset):
            idx=(np.arange(t)+offset[...,None]).clip(0,t-1)
            lo=idx.astype(int)
            f=idx-lo
            return pack((1-f)*np.take_along_axis(data,lo,axis=2)
                       + f*np.take_along_axis(data,np.minimum(lo+1,t-1),axis=2))
        z=interpolate(x,lag)
        # Fit the spatial model''').replace('inner=synchronize()[:,:,center]','inner=z[:,:,center]').replace('        z=remap(x.astype(float))','''        # Reject interpolation across differing packet support.
        taper=np.repeat((lag-delay),8,0)[:,:,None]
        crossed=((index%l==0)&((lag-delay)[...,None]<0))|((index%l==l-1)&((lag-delay)[...,None]>0))
        z=np.where(pack(crossed),remap(x),z)''').replace('        taper=np.repeat((lag-delay),8,0)[:,:,None]\n','')
s=s.replace('        idx = np.arange(t)[None,None,:]-delay[...,None]\n        recon = pack(np.take_along_axis(mapped,idx.clip(0,t-1),axis=2))','        recon = interpolate(mapped,-lag)')
s=s.replace('        contamination = (residual-noise2-var_local*(1-h)).clip(0)','        contamination = (residual-noise2-1.35*var_local*(1-h)).clip(0)')
s=s.replace('        contamination = np.where(contamination<.024,0,contamination)','        contamination = np.where(contamination<.044,0,contamination)')
Path(sys.argv[1]).write_text(s)
