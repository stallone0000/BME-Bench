from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
t=root/'tasks'/a.name
src=root/'easy-pool'/(a.name+'__round-1')
s=(src/'solution/inverse.py').read_text()
s=s.replace('ct.c_double, ct.c_double]', 'ct.c_double, ct.c_double, ct.c_double, ct.c_double]').replace(']*10',']*12')
s=s.replace('    apparent = (count-last*r)/((1-r)*scale)','''    instant = (count-last*r)/(1-r)
    z = np.zeros((h,1))
    for n, plane in enumerate(np.split(instant,2)):
        if n:
            z *= opt['survival']
        for x in (range(w) if not n else reversed(range(w))):
            plane[:,x] -= z*opt['glow']
            m = plane[:,x,:46].clip(0,600).mean(1,keepdims=True)
            z = opt['lag']*z + (1-opt['lag'])*m/(1+m/400)
    instant[h:] /= np.exp(opt['pilot'][:,None]*opt['filter'])
    apparent = instant/scale''')
s=s.replace('    drive = np.ascontiguousarray(scale*(1-decay))','''    drift0 = gaussian_filter1d(opt['pilot'],.85)
    d0 = np.stack([d0, gaussian_filter1d(opt['strain'],1.)])
    drive = np.ascontiguousarray(scale)
    drive[h:] *= np.exp(drift0[:,None]*opt['filter'])''').replace("opt['times'][:,None,:,None]-.5","opt['times'][:,None,:]**opt['power']-.5")
s=s.replace('np.zeros(6*w)','np.zeros(8*w)').replace('    shift_scale = .008','''    shift_scale = np.array([[.008],[.014]])
    filter_scale = .00033''')
s=s.replace('vector[:-6*w]', 'vector[:-8*w]').replace('vector[-6*w:-w]', 'vector[-8*w:-3*w]')
p=s.index('        d = d0+')
q=s.index('        for axis in (0,1):',p)
s=s[:p]+'''        drift = vector[-3*w:-2*w]*filter_scale
        flux[h:] *= np.exp(drift[:,None]*opt['filter'])
        d = d0+shift_scale*vector[-2*w:].reshape(2,w)
        # At half dose let M be oxygen and L the instantaneous loss per dose.
        # O(u)=M exp(-(u-.5)L/M). Continue smoothly near unphysical trials.
        M = pars[...,2]
        denom = np.maximum(M,.045)
        rate = pars[...,5]/denom
        arg = times*rate
        ratio = np.exp(-np.clip(arg,-2,2))
        timed = pars[None,...,:5] + (M*(1-ratio))[...,None]*direction
        od = timed@B.T
        image = np.exp(np.clip(-od,-7.,1.))
        adj = np.zeros_like(image)
        motion = np.zeros_like(d)
        lamp = np.zeros((2,w,100))
        loss = evaluate(h,w,float(opt['turn']),width,float(opt['lag']),float(opt['survival']),
                        image,d,flux,data,weight,kernels,decay,opt['glow'],opt['offset'],
                        adj,motion,lamp)
        gtime = -(adj*image*((od<7)&(od>-1)))@B
        g = np.empty_like(pars)
        g[...,:5] = gtime.sum(0)
        gd = gtime@direction
        active = ratio*(np.abs(arg)<2)
        g[...,2] += (gd*(1-ratio-active*arg*(M>.045))).sum(0)
        g[...,5] = (gd*active*times*(M/denom)).sum(0)
''' +s[q:]
s=s.replace('bend,.65','bend,.88')
p=s.index("        dr = d-opt")
q=s.index("    for width,steps",p)
s=s[:p]+'''        for i,(name,rough) in enumerate((('track',.15),('strain',.075))):
            dr = (d[i]-opt[name])/opt[name+'_sd']
            penalty = np.sqrt(1+(dr/2.5)**2)
            loss += 6.25*penalty.sum()
            motion[i] += dr/penalty/opt[name+'_sd']
            dd = np.diff(d[i],n=2)/rough
            norm = np.sqrt(1+dd**2)
            loss += 2*norm.sum()
            motion[i] += np.diff(2*dd/norm/rough,n=2,prepend=[0.,0.],append=[0.,0.])
        dq = (drift+drift0-opt['pilot'])/opt['pilot_sd']
        loss += .5*dq@dq
        gf = (lamp[1]@opt['filter'] + dq/opt['pilot_sd'])*filter_scale
        loss += .5*np.sum((beta/lamp_sd)**2)
        glamp = (lamp.sum(0)@modes + beta/lamp_sd**2)*lamp_scale
        return loss, np.r_[(g@transform.T).ravel(), glamp.ravel(),gf,(motion*shift_scale).ravel()]

''' +s[q:]
s=s.replace('(28.,27),(8.,34),(4.7,49)','(28.,34),(9.,40),(4.9,61)').replace('x0[-6*w:-w]','x0[-8*w:-3*w]').replace('x0[:-6*w]','x0[:-8*w]')
p=s.index('    delta = np.clip')
s=s[:p]+'''    rate = np.clip(p[...,5:]/np.maximum(p[...,2:3],.045),0.,3.)
    def at(s):
        oxygen = np.minimum(mid[...,2:3]*np.exp(s*rate),mid[...,2:4].sum(-1,keepdims=True))
        return mid+(mid[...,2:3]-oxygen)*direction
    return np.concatenate([at(.5),at(-.5)]).clip(0,1)
'''
(t/'solution/inverse.py').write_text(s)
