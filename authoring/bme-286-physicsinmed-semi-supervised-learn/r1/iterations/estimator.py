from pathlib import Path
t=Path('../../tasks')/Path.cwd().name/'solution'
orig=Path('r1/original/task/solution/recovery').read_text()
common=orig[:orig.index('    # Estimate conditional')].replace('    return np.maximum(result, .03)','    return np.maximum(result, [.32, 1., .5, .65, 1.2, 1., .1])').replace('def separate(fields, signal, floor):','def register(fields, signal):').replace('                signal = self.pet[j]/self.exposure[j,None,None] - self.floor[j,None,None]','                signal = self.pet[j]/self.exposure[j,None,None]').replace('signal, self.floor[j])','signal, self.floor[j], self.exposure[j])')+'''    return A, coef


def blocks(a):
    return a.reshape(*a.shape[:-1],14,4,10,4).sum((-3,-1))


def pixels(a):
    return a.repeat(4,-2).repeat(4,-1).reshape(len(a),-1)


def marginal(observed, expected):
    # Median polish the block log residuals. Each axis has its own gauge.
    z = np.log((blocks(observed)+.1)/(blocks(expected)+.1))
    col = 0
    for _ in range(3):
        row = np.median(z-col, axis=2, keepdims=True)
        col = np.median(z-row, axis=1, keepdims=True)
    return (row-row.mean(1,keepdims=True)).clip(-1,1), (col-col.mean(2,keepdims=True)).clip(-1,1)


def separate(fields, signal, floor, exposure):
    n = len(fields)
    f = floor[:,None]
    y = signal.reshape(n,-1)
    A, coef = register(fields, signal-floor[:,None,None])
    for _ in range(2):
        model = np.einsum('nk,nkp->np',coef,A)+f
        row,col = marginal(y,model)
        gain = pixels(np.exp(row+col))
        net = y/gain-f
        suspect = blocks(y) < .62*blocks(model*gain)
        net = np.where(pixels(suspect), model-f, net)
        A, coef = register(fields, net.reshape(signal.shape).astype(np.float32))
'''
base=common+'''    # Alternate robust flat field estimates and count-weighted organ updates.
    for _ in range(5):
        model = np.einsum('nk,nkp->np',coef,A)+f
        row,col = marginal(y,model)
        gain = pixels(np.exp(row+col))
        residual = (y-model*gain)*np.sqrt(exposure[:,None]/(model*gain))
        weights = gain/(model*(1+(residual/3)**2))
        W = A*weights[:,None]
        lhs = W @ A.transpose(0,2,1)+np.eye(7)*1e-5
        coef = np.linalg.solve(lhs, W @ (y/gain-f)[...,None])[...,0].clip(.03,None)
    return coef
'''
d=Path('a-controls/strong_competent_baseline')
(d/'recovery').write_text(base)
(t/'recovery').write_text(common+'''    # Joint Fisher scoring in activity and log sensitivity. Accumulate the
    # sparse detector part in block space instead of expanding the Jacobian.
    count = exposure[:,None,None]
    ix = np.arange(24)
    constraints = np.zeros((2,24))
    constraints[0,:14] = 1
    constraints[1,14:] = 1
    for step in range(5):
        model = np.einsum('nk,nkp->np',coef,A)+f
        gain = pixels(np.exp(row+col))
        mean = gain*model
        total = blocks(mean)
        err = blocks(y)-total
        z = err*np.sqrt(count/(total+1))
        # Initially allow for errors in organ intensities and strip gains.
        cold = (err < -.30*total) & (z < -4)
        scale = (9,6,4,3,3)[step]
        robust = np.where(cold,.001,1/(1+(z/scale)**2))
        w = pixels(robust)
        residual = w*(y-mean)
        wa = A*(w*gain)[:,None]
        cross = blocks(wa)
        cross = np.concatenate([cross.sum(3),cross.sum(2)],2)
        g = total*robust
        info = np.zeros((n,24,24))
        info[:,ix,ix] = np.concatenate([g.sum(2),g.sum(1)],1)+.1
        info[:,:14,14:] = g
        info[:,14:,:14] = g.transpose(0,2,1)
        info += 1e5*(constraints.T@constraints)
        lhs = np.empty((n,31,31))
        lhs[:,:7,:7] = (wa/model[:,None]) @ A.transpose(0,2,1)+np.eye(7)*1e-5
        lhs[:,:7,7:] = cross
        lhs[:,7:,:7] = cross.transpose(0,2,1)
        lhs[:,7:,7:] = info
        grad = err*robust
        rhs = np.concatenate([np.einsum('nkp,np->nk',A,residual/model),
                              grad.sum(2),grad.sum(1)],1)
        delta = np.linalg.solve(lhs,rhs[...,None])[...,0]
        coef = (coef+delta[:,:7]).clip(.03,None)
        row += delta[:,7:21,None].clip(-.4,.4)
        col += delta[:,None,21:].clip(-.4,.4)
        if step == 1:
            corrected = y/pixels(np.exp(row+col))-f
            corrected = np.where(pixels(cold),model-f,corrected)
            A, coef = register(fields,corrected.reshape(signal.shape).astype(np.float32))
    return coef
''')
