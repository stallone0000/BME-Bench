from pathlib import Path
r0=Path(__file__).resolve().parents[1]/'r0-history'
s=(r0/'inverse.py').read_text()
s=s.replace("    # Real Fourier",'''    padded = np.pad(filt, ((0,0),(1,1)),mode="edge")
    speed = (padded[:,2:] - padded[:,:-2])*.5
    load = padded[:,2:] + padded[:,:-2] - 2.45*filt
    template = getattr(model, '_template', np.zeros_like(received)).reshape(-1,200)
    # Real Fourier''')
s=s.replace('        projection = filt[missing].transpose(0,2,1).copy()', '''        # Two local nuisance directions per second. Eliminate them before
        # coupling all four blocks through the whole-epoch Fourier basis.
        theta = np.zeros((n,2),dtype='f')
        transfer = np.stack([mat[missing].transpose(0,2,1) for mat in (filt,speed,load)])
        prior = np.array([25.,90.],dtype='f')
        center = np.array([0.,.065],dtype='f')''')
s=s.replace('            filtered = x@filt','''            nuisance = np.stack((x@speed,x@load),axis=-1)
            filtered = x@filt + (nuisance@theta[:,:,None])[...,0] - template[part]
            projection = np.empty((n,200,82),dtype='f')
            projection[:,:,:80] = transfer[0]+sum(theta[:,k,None,None]*transfer[k+1] for k in range(2))
            projection[:,:,80:] = nuisance''')
s=s.replace('            A = P.copy()','''            A = np.zeros((n,82,82),dtype='f')
            A[:,:80,:80] = P
            A[:,80:,80:] = np.diag(prior)''')
s=s.replace('            linear = []','''            b = np.column_stack((b,(theta-center)*prior))
            linear = []''')
s=s.replace('packet.p,80','packet.p,82').replace('reshape(n,-1,80','reshape(n,-1,82').replace('reshape(n,80,-1)','reshape(n,82,-1)')
s=s.replace('basis.reshape(n,82,-1)','basis.reshape(n,80,-1)')
s=s[:s.index('            delta = constrained_step(A,b)')] + '''            cross = A[:,:80,80:]
            cond = np.linalg.solve(A[:,80:,80:], A[:,80:,:80])
            offset = np.linalg.solve(A[:,80:,80:], b[:,80:,None])
            delta = constrained_step(A[:,:80,:80]-cross@cond, b[:,:80]-(cross@offset)[...,0])
            step = .78 if cutoff > .004 else 1.
            theta -= step*(offset-cond@delta[:,:,None])[...,0]
            theta[:] = np.clip(theta,[-.2,0],[.2,.175])
            x[ii,missing] -= step*delta
    result = out.reshape(received.shape)
    ref = result.astype('d')
    spec = np.fft.rfft(ref-ref.mean(axis=1,keepdims=True))
    spec[...,:16] = spec[...,65:] = 0
    model._template = .62*template.reshape(received.shape)+.19*np.fft.irfft(spec,n=800)
    return result
'''
Path('solution/inverse.py').write_text(s)
