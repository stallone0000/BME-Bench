
from calibration import template


def recover(images, current, ref, coefficient, gain):
    # A local nuisance subspace for broad background, gradient and curvature.
    live = current.reshape(-1,6).copy()
    old = ref.reshape(-1,6).copy()
    live[:,5] *= gain
    old[:,5] *= np.sign(coefficient)*max(.22,abs(coefficient)/.78)
    prior = np.column_stack([live,old])
    p = prior.copy()
    length = 23
    origin = (np.rint(live[:,:2]).astype(int)-11).clip(0,64-length)
    dy,dx = np.mgrid[:length,:length].reshape(2,-1)
    x,y = dx+origin[:,:1],dy+origin[:,1:2]
    studies = np.arange(len(p))[:,None]//4
    signal = images[studies,y,x].astype(float)
    base = np.cos(np.pi*(np.arange(length)[:,None]+.5)*np.arange(4)/length)
    U = np.linalg.qr(np.stack([base[dx,i]*base[dy,j]
                              for i in range(4) for j in range(4-i)],1))[0]

    def residual(z):
        return z-(z@U)@U.T

    scales = np.ones_like(p)*[1.12,1.12,.14,.14,.18,.23,.45,.45,.065,.065,.085,.16]
    cols = [2,3,5,8,9,11]
    scales[:,cols] *= abs(prior[:,cols])
    scales[:,5] = scales[:,5].clip(.012)
    scales[:,11] = scales[:,11].clip(.004)
    prob = np.full(len(p),.65)
    for it in range(8):
        if it in (0,3,6):
            # Conditional residuals after accounting for all competing rows.
            maps = render(p[:,:6])*prob.reshape(-1,4,1,1) + render(p[:,6:])
            others = (maps.sum(1,keepdims=True)-maps).reshape(-1,64,64)
            data = residual(signal-others[np.arange(len(p))[:,None],y,x])
        curr,J = template(p[:,:6],x,y,True)
        past,K = template(p[:,6:],x,y,True)
        J = residual(np.concatenate([J,K],axis=1))
        curr,past = residual(curr),residual(past)
        e = data-curr-past
        sig = (1.48*np.median(abs(e),axis=1)).clip(.009,.035)
        wt = 1/np.sqrt(1+(e/(2*sig[:,None]))**2)
        # Shrink the reference to its archive prediction. Initially permit
        # broad amplitude deviations to cover both hypotheses for the live row.
        damping = (1.65*sig[:,None]/scales)**2
        damping[:,5] *= .025 if it < 5 else .075
        damping[:,11] *= .012 if it < 5 else .035
        H = (J*wt[:,None])@J.transpose(0,2,1) + np.eye(12)*damping[:,None]
        b = np.einsum('nki,ni->nk',J,e*wt) - damping*(p-prior)
        delta = np.linalg.solve(H,b[...,None])[...,0]
        limit = scales*1.35
        limit[:,5] *= 4
        p += .91*np.clip(delta,-limit,limit)
        old_amp = p[:,11].copy()
        p = prior+np.clip(p-prior,-3.5*scales,3.5*scales)
        p[:,11] = np.sign(old[:,5])*np.clip(old_amp*np.sign(old[:,5]),0,.3)
        p[:,5] = p[:,5].clip(.002,.38)
        p[:,[2,3,8,9]] = p[:,[2,3,8,9]].clip(.56,8)
        amp = p[:,5]/live[:,5]
        z = ((p-prior)/scales)[:,:5]
        prob = expit(10*(amp-.53)-.24*np.sum(z*z,axis=1))
    # Partial pooling of gain estimates across well localized opacities.
    use = (prob>.72)&(amp<1.7)
    if use.sum()>8:
        gain *= np.median(amp[use]).clip(.85,1.2)
    p[:,5] /= gain
    return p[:,:6].reshape(current.shape),prob.reshape(current.shape[:2])


def propose(cal_images,cal_reports,images,reports):
    prior = predict(reports,calibrate(cal_images,cal_reports))
    current,ghost,gain = register(images,prior)
    return encode(*recover(images,current,prior,ghost,gain))
