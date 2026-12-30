from pathlib import Path
p=Path("reduced/motion.py")
s=p.read_text()
s=s.replace('    prior = np.zeros((2,T,T))','''    modes = np.zeros((2,T,2))
    mode_scale = np.array([[.005,.055],[.016,.18]])
    # Parameter scales reflect observed support of common and regional modes.
    bulk_scale = .042''')
s=s.replace('        z[1:] = (L@x[N+T:].reshape(T-1,M,5))*units','''        if not ready:
            z[1:] = (L@x[N+T:].reshape(T-1,M,5))*units
        else:
            fields, bulk, dt = split(x[N+T:])
            patterns = (L@fields)*units
            patterns[:,:,:3] = proj@patterns[:,:,:3]
            for k,sl in enumerate([slice(0,3),slice(3,5)]):
                clock = modes[k,1:]+dt[k]*mode_scale[k]
                z[1:,:,sl] = np.einsum("tk,kmj->tmj",clock,patterns[:,:,sl])
            z[1:,:,:3] += bulk_scale*bulk[:,None]''')
s=s.replace('    def update_phase(z):','''    def split(v):
        bulk_end = 10*M+3*(T-1)
        return (v[:10*M].reshape(2,M,5),v[10*M:bulk_end].reshape(T-1,3),
                v[bulk_end:].reshape(2,T-1,2))

    def reduce(x):
        z = unpack(x)[0]
        fields = np.zeros((2,M,5))''')
s=s.replace('            prior[k] = np.eye(T)-np.outer(f,f)-.98*np.outer(lag,lag)','''            modes[k] = np.column_stack((f,lag))
            sl = slice(0,3) if k==0 else slice(3,5)
            fields[:,:,sl] = np.einsum('tk,tmj->kmj',modes[k],u)
        return np.r_[x[:N+T], (np.linalg.inv(L)@(fields/units)).ravel(),
                     (z[1:,:,:3].mean(1)/bulk_scale).ravel(), np.zeros(4*(T-1))]''')
i=s.index('            small =')
s=s[:i]+'''            rg[:,:,:3] += proj@np.einsum('mij,tmi->tmj',frame,penalty)
            rg[:,:,3:] += (tensile@z[:,:,3:])*[350.,1200.]
'''+s[s.index('        ra =',i):]
s=s.replace('        return loss,np.r_[.08*(ga+ra),.009*(gb+rb),((L.T@(gz+reg*rg)[1:])*units).ravel()]','''        v = (gz+reg*rg)[1:]
        if ready:
            fields, bulk, dt = split(x[N+T:])
            patterns = (L@fields)*units
            patterns[:,:,:3] = proj@patterns[:,:,:3]
            gf = np.empty_like(fields)
            gt = np.empty_like(dt)
            for k,sl in enumerate([slice(0,3),slice(3,5)]):
                clock = modes[k,1:]+dt[k]*mode_scale[k]
                gf[:,:,sl] = np.einsum('tk,tmj->kmj',clock,v[:,:,sl])
                gt[k] = np.einsum('tmj,kmj->tk',v[:,:,sl],patterns[:,:,sl])*mode_scale[k]
            gf[:,:,:3] = proj@gf[:,:,:3]
            extra = sigma**2*dt*(mode_scale/np.array([[.012,.045],[.023,.07]]))[:,None,:]**2
            loss += .5*np.sum(dt*extra)
            # Spatially regularize the delayed component more strongly.
            rp = sigma**2*(space@patterns[1])*[7.,6.,6.,2000.,4300.]
            loss += .5*np.sum(rp*patterns[1])
            rp[:,:3] = proj@rp[:,:3]
            gf[1] += rp
            tail = np.r_[((L.T@gf)*units).ravel(), (bulk_scale*v[:,:,:3].sum(1)).ravel(),
                         (gt+extra).ravel()]
        else:
            tail = ((L.T@v)*units).ravel()
        return loss,np.r_[.08*(ga+ra),.009*(gb+rb),tail]''')
s=s.replace('            update_phase(unpack(x)[0])','''            if not ready:
                x = reduce(x)
                bounds = bounds[:len(x)]''')
s=s.replace('1.,72','1.,95').replace('1.,68','1.,78')
p.write_text(s)
