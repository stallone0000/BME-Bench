"""Inference on the observation and source clocks of the EEG receiver."""
import itertools
import numpy as np
from numba import njit
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.linalg.lapack import dtbtrs
from threadpoolctl import threadpool_limits

GAIN = np.array([.62, 1., 1.46])
TIMINGS = np.array(list(itertools.product(range(-2, 3), repeat=3)))
RANGES = np.array(list(itertools.product(range(3), repeat=4)))


@njit
def smooth_contacts(logp, pi, refresh, packet_reset=False):
    n, channels, states = logp.shape
    posterior = np.empty_like(logp)
    likelihood = np.empty((n,states))
    for c in range(channels):
        for t in range(n):
            top = -np.inf
            for s in range(states):
                if pi[s] > 0:
                    top = max(top,logp[t,c,s])
            total = 0.
            for s in range(states):
                p = pi[s] if t == 0 or (packet_reset and t%32 == 0) else ((1-refresh)*posterior[t-1,c,s] + refresh*pi[s])
                likelihood[t,s] = np.exp(logp[t,c,s]-top) if pi[s] > 0 else 0.
                p *= likelihood[t,s]
                posterior[t,c,s] = p
                total += p
            posterior[t,c] /= total
        backward = np.ones(states)
        for t in range(n-1, -1, -1):
            refresh_mass = 0.
            for s in range(states):
                backward[s] *= likelihood[t,s]
                refresh_mass += pi[s]*backward[s]
                posterior[t,c,s] *= backward[s]
            posterior[t,c] /= np.sum(posterior[t,c])
            for s in range(states):
                backward[s] = (1-refresh)*backward[s]/refresh_mass + refresh
            if packet_reset and t%32 == 0:
                backward[:] = 1.
    return posterior


@njit
def emissions(y, lead, sigma, source, reference, u, index, gain, temper=0.):
    n, channels = y.shape
    result = np.zeros((n, channels, 8))
    var = sigma*sigma+temper*temper
    inverse = 1/var
    normalization = -.5*np.log(var)
    for t in range(n):
        for c in range(channels):
            if not np.isfinite(y[t,c]):
                continue
            b = c//16
            x = source[index[t,b]]
            g = gain[t//32,b]
            z = (y[t,c] - u[c]*reference[t,b])/g
            for s in range(8):
                v = 0.
                for d in range(10):
                    v += lead[s,c,d]*x[d]
                result[t,c,s] = normalization[s]-.5*(z-v)**2*inverse[s]
    return result


def marginal_scale(ar, sd):
    variance = np.empty_like(sd)
    v = w = cross = np.zeros(sd.shape[1])
    a, b = ar.T
    for t in range(len(sd)):
        new = a*a*v + b*b*w + 2*a*b*cross + sd[t]**2
        cross = a*v + b*cross
        w, v = v, new
        variance[t] = v
    return np.sqrt(variance)


def initial_bank(y, lead, sigma, scale, pi, refresh):
    n = len(y)
    seen = np.isfinite(y)
    response = np.where(seen, y, 0.)
    # The bank average is a high-SNR proxy for common pickup. Refit it
    # with the estimated coupling to account for the changing loss mask.
    u = np.ones(16)
    for _ in range(5):
        reference = (response @ u)/np.maximum(seen @ (u*u), 1e-12)
        reference -= reference.mean()
        centered = response - np.sum(response, axis=0)/np.maximum(seen.sum(0),1)
        u = np.sum(seen*centered*reference[:,None],axis=0)/np.maximum(seen.T @ (reference**2),1e-12)
        u = np.clip(u,.43,1.57)
        u /= u.mean()
    base = np.zeros((n,11,11))
    diag = np.arange(10)
    base[:,diag,diag] = .6/scale**2
    base[:,10,10] = .025
    design = np.empty((8,16,11))
    design[:,:,:10] = lead
    weights = np.broadcast_to(pi, (n,16,8)).copy()
    intact = .8*lead[0]
    for iteration in range(7):
        if iteration < 3:
            # A robust intact fit gives the mixture a starting point.
            basis = np.column_stack((intact, u))
            noise = np.maximum(1.6*sigma[0], .12)
            if iteration == 0:
                w = seen / noise**2
            else:
                error = response - fit @ basis.T
                w = seen / np.maximum(noise**2, (error/2.2)**2)
        else:
            design[:,:,10] = u
            basis = design.transpose(1,0,2).reshape(-1,11)
            w = (weights*seen[:,:,None]/sigma**2).reshape(n,-1)
        target = response if iteration < 3 else np.repeat(response, 8, axis=1)
        mat = base + (w @ (basis[:,:,None]*basis[:,None,:]).reshape(len(basis),121)).reshape(n,11,11)
        rhs = (w*target) @ basis
        fit = np.linalg.solve(mat, rhs[:,:,None])[:,:,0]
        reference = fit[:,10]
        if iteration >= 2:
            pred = np.einsum('td,scd->tcs', fit[:,:10], lead)
            residual = response-reference[:,None]*u
            err = (residual[:,:,None]-pred)/sigma
            logp = np.where(seen[:,:,None], -.5*err**2-np.log(sigma), 0.)
            weights = smooth_contacts(logp, pi, refresh)
    return fit[:,:10], reference, u


def initial_timing(local, scale):
    n = len(scale)
    normalized = local / scale[:,None,:]
    # Compare overlapping packet interiors at each relative displacement.
    n_packets = n//32
    rows = np.arange(n_packets)[:,None]*32 + np.arange(4,28)
    scores = np.zeros((n_packets,len(TIMINGS)))
    offsets = np.column_stack((np.zeros(len(TIMINGS), dtype=int), TIMINGS))
    for a in range(4):
        x = normalized[rows,a]
        center_x = x - x.mean(axis=1,keepdims=True)
        for b in range(a+1,4):
            lag_score = []
            for lag in range(-4,5):
                z = normalized[rows+lag,b]
                center_z = z-z.mean(axis=1,keepdims=True)
                dot = (center_x*center_z).sum((1,2))
                norm = np.sqrt((center_x**2).sum((1,2))*(center_z**2).sum((1,2)))
                lag_score.append(dot/np.maximum(norm, 1e-12))
            scores += np.array(lag_score).T[:,4+offsets[:,a]-offsets[:,b]]
    return offsets[np.argsort(-scores,axis=1)[:,:3]]


@njit
def source_prior(ar, sd, rho, scales, packet_reset=False):
    n = len(sd)
    band = np.zeros((42,14*n))
    for t in range(n):
        for d in range(10):
            j = t*14+d
            a, b = ar[d]
            w = 1/sd[t,d]**2
            band[0,j] += w
            if t >= 1 and (not packet_reset or t%32 >= 1):
                band[14,j-14] -= w*a
                band[0,j-14] += w*a*a
            if t >= 2 and (not packet_reset or t%32 >= 2):
                band[28,j-28] -= w*b
                band[14,j-28] += w*a*b
                band[0,j-28] += w*b*b
        for b in range(4):
            j = t*14+10+b
            s = scales[t//128,b]
            if t == 0 or (packet_reset and t%32 == 0):
                band[0,j] += 1/s**2
            else:
                last = scales[(t-1)//128,b]
                w = 1/(1-rho*rho)
                band[0,j] += w/s**2
                band[0,j-14] += w*(rho/last)**2
                band[14,j-14] -= w*rho/(s*last)
    return band


@njit
def add_observations(band, rhs, xx, xr, rr, hx, hr, index, omit):
    for t in range(len(index)):
        for b in range(4):
            if b == omit:
                continue
            j = 14*index[t,b]
            k = 14*t + 10+b
            band[0,k] += rr[t,b]
            rhs[k] += hr[t,b]
            for d in range(10):
                rhs[j+d] += hx[t,b,d]
                for e in range(d,10):
                    band[e-d,j+d] += xx[t,b,d,e]
                low = min(j+d,k)
                band[abs(j+d-k),low] += xr[t,b,d]


def solve(prior, stats, index, omit=-1, prior_rhs=None):
    band = prior.copy()
    rhs = np.zeros(band.shape[1]) if prior_rhs is None else prior_rhs.copy()
    add_observations(band, rhs, *stats, index, omit)
    factor = cholesky_banded(band, lower=True, check_finite=False, overwrite_ab=True)
    fit = cho_solve_banded((factor,True), rhs, check_finite=False).reshape(-1,14)
    return fit, factor


@njit
def sufficient(y, lead, products, sigma, posterior, gain, u):
    n = len(y)
    xx = np.zeros((n,4,10,10))
    xr = np.zeros((n,4,10))
    rr = np.zeros((n,4))
    hx = np.zeros_like(xr)
    hr = np.zeros_like(rr)
    for t in range(n):
        for c in range(64):
            if not np.isfinite(y[t,c]):
                continue
            b = c//16
            g = gain[t//32,b]
            rg = u[c]/g
            z = y[t,c]/g
            weight = 0.
            for s in range(8):
                w = posterior[t,c,s]/sigma[s]**2
                weight += w
                if posterior[t,c,s] < 0.00002:
                    continue
                for d in range(10):
                    wl = w*lead[s,c,d]
                    xr[t,b,d] += wl*rg
                    hx[t,b,d] += wl*z
                    for e in range(d,10):
                        xx[t,b,d,e] += w*products[s,c,d,e]
            rr[t,b] += weight*rg**2
            hr[t,b] += weight*rg*z
    return xx,xr,rr,hx,hr


@njit
def update_coupling(y, lead, sigma, posterior, fit, index, gain, u):
    result = np.empty(64)
    for c in range(64):
        b = c//16
        num = 0.
        den = 0.
        for t in range(len(y)):
            if not np.isfinite(y[t,c]):
                continue
            g = gain[t//32,b]
            r = fit[t,10+b]/g
            for s in range(8):
                x = fit[index[t,b],:10]
                v = 0.
                for d in range(10):
                    v += lead[s,c,d]*x[d]
                w = posterior[t,c,s]/sigma[s]**2
                num += w*r*(y[t,c]/g-v)
                den += w*r*r
        result[c] = (num+20)/(den+20)
    for b in range(4):
        block = result[16*b:16*b+16]
        block /= np.mean(block)
        block[:] = np.clip(block, .42, 1.58)
        block /= np.mean(block)
    return .75*result + .25*u


def pickup_prior(reference, old_rho=None):
    blocks = reference.reshape(-1,128,4)
    power = np.mean(blocks**2, axis=1)
    scales = np.clip(np.sqrt(.85*power+4), 3., 8.25)
    z = (blocks/scales[:,None,:]).reshape(-1,4)
    rho = np.clip(np.sum(z[1:]*z[:-1])/max(np.sum(z[:-1]**2), 1e-12), .10,.95)
    if old_rho is not None:
        rho = .65*rho+.35*old_rho
    return rho, scales


@njit
def packet_candidates(y, lead, sigma, x, u, pi, gains, current_offset, search_offset):
    """Profile a reference value per row and score each packet hypothesis."""
    packets = len(y)//32
    result = np.zeros((packets, 5, gains.shape[2]))
    for j in range(packets):
        for offset in range(-2,3):
            if not search_offset and offset != current_offset[j]:
                continue
            for gidx in range(gains.shape[2]):
                g = gains[j,0,gidx]
                score = 0.
                precision = 1/((g*sigma)**2+.18**2)
                log_weight = np.log(np.maximum(pi,1e-15)*np.sqrt(precision))
                logs = np.empty(8)
                predictions = np.empty((16,8))
                for t in range(j*32, j*32+32):
                    if t+offset < 0 or t+offset >= len(y):
                        continue
                    r = 0.
                    count = 0
                    for c in range(16):
                        if not np.isfinite(y[t,c]):
                            continue
                        for s in range(8):
                            value = 0.
                            for d in range(10):
                                value += lead[s,c,d]*x[t+offset,d]
                            predictions[c,s] = (y[t,c]-g*value)/u[c]
                        r += predictions[c,0]
                        count += 1
                    if count == 0:
                        continue
                    r /= count
                    # The likelihood here is tempered against fit error and
                    # errors in the current source alignment.
                    for iteration in range(3):
                        numerator = 0.
                        denominator = 0.
                        score_here = 0.
                        for c in range(16):
                            if not np.isfinite(y[t,c]):
                                continue
                            best = -1e300
                            for s in range(8):
                                err = (predictions[c,s]-r)*u[c]
                                logs[s] = log_weight[s]-.5*err*err*precision[s]
                                best = max(best, logs[s])
                            mass = 0.
                            num = 0.
                            den = 0.
                            for s in range(8):
                                p = np.exp(logs[s]-best)
                                w = p*u[c]**2*precision[s]
                                mass += p
                                num += w*predictions[c,s]
                                den += w
                            score_here += best + np.log(mass)
                            numerator += num/mass
                            denominator += den/mass
                        if iteration == 2:
                            score += score_here-.5*(r/7)**2
                        else:
                            r = numerator/(denominator+.02)
                result[j,offset+2,gidx] = score
    return result


@njit
def gain_moments(y, lead, sigma, posterior, fit, index, u):
    n = len(y)
    moments = np.zeros((n//32,4,4))
    for t in range(n):
        for c in range(64):
            if not np.isfinite(y[t,c]):
                continue
            b = c//16
            z = y[t,c]-u[c]*fit[t,10+b]
            x = fit[index[t,b],:10]
            for s in range(8):
                p = posterior[t,c,s]
                if p < .00002:
                    continue
                w = p/sigma[s]**2
                v = 0.
                for d in range(10):
                    v += lead[s,c,d]*x[d]
                moments[t//32,b,0] += w*z*z
                moments[t//32,b,1] += w*z*v
                moments[t//32,b,2] += p
                moments[t//32,b,3] += w*v*v
    return moments


@njit
def relative_gain_step(stats, fit, index, factor):
    """Profile the linearized gain fit over cortical and pickup changes."""
    xx, xr, _, hx, _ = stats
    n = len(fit)
    steps = np.zeros((n//32,4))
    contrasts = np.empty((4,3))
    for b in range(4):
        for d in range(3):
            contrasts[b,d] = (1. if b == d else 0.) if b < 3 else -1.
    for j in range(n//32):
        first = max(0,j*32-12)*14
        last = min(n,(j+1)*32+12)*14
        jacobian = np.zeros((last-first,4))
        hessian = np.zeros((4,4))
        score = np.zeros(4)
        for t in range(j*32,(j+1)*32):
            for b in range(4):
                source_t = index[t,b]
                reference = fit[t,10+b]
                for d in range(10):
                    value = 0.
                    for e in range(10):
                        value += xx[t,b,min(d,e),max(d,e)]*fit[source_t,e]
                    component = fit[source_t,d]
                    hessian[b,b] += component*value
                    score[b] += component*(hx[t,b,d]-value-xr[t,b,d]*reference)
                    jacobian[source_t*14+d-first,b] += value
                    jacobian[t*14+10+b-first,b] += xr[t,b,d]*component
        for i in range(last-first):
            for m in range(max(0,i-factor.shape[0]+1),i):
                f = factor[i-m,first+m]
                for b in range(4):
                    jacobian[i,b] -= f*jacobian[m,b]
            jacobian[i] /= factor[0,first+i]
        ridge = .015*np.trace(hessian)/4+5.
        hessian -= jacobian.T @ jacobian
        for b in range(4):
            hessian[b,b] += ridge
        reduced = contrasts.T @ hessian @ contrasts
        steps[j] = contrasts @ np.linalg.solve(reduced,contrasts.T @ score)
    return steps


def gain_update(moments):
    a, b, count, _ = moments.transpose(2,0,1)
    return np.maximum((np.sqrt(b*b+4*a*count)-b)/(2*np.maximum(count,1)), .05)


def gain_shortlist(gain, moments, x, ar, sd):
    log_gain = np.log(gain)
    log_ranges = np.log(GAIN[RANGES])
    energy = x.copy()
    energy[1:] -= ar[:,0]*x[:-1]
    energy[2:] -= ar[:,1]*x[:-2]
    innovations = (energy/sd).reshape(-1,32,10)
    # Leave boundary innovations out when comparing common packet scalings.
    cost = (innovations[:,3:-3]**2).sum((1,2))
    relative_weight = np.maximum(moments[:,:,3], 1)
    errors = log_gain[:,None,:]-log_ranges[None,:,:]
    scale = (errors*relative_weight[:,None,:]).sum(2)/relative_weight.sum(1)[:,None]
    relative = .36*((errors-scale[:,:,None])**2*relative_weight[:,None,:]).sum(2)
    # Account for the missing innovation energy in a conditional mean.
    strength = relative_weight.sum(1)/260
    missing = 260*np.clip(2/(strength+2), .025,.65)
    absolute = .5*(cost+missing)[:,None]*np.exp(2*scale)-260*scale
    selected = np.argsort(relative+.30*absolute,axis=1)[:,:6]
    return GAIN[RANGES[selected]]



@njit
def packet_evidence(logp, y, pi, refresh, fit, factor, prior, gain, prior_rhs):
    result = np.zeros(len(fit)//32)
    for j in range(len(result)):
        start = j*32
        for c in range(64):
            probabilities = pi.copy()
            for t in range(start,start+32):
                if np.isfinite(y[t,c]):
                    row = logp[t,c]
                    top = np.max(row)
                    mass = 0.
                    for s in range(8):
                        probabilities[s] *= np.exp(row[s]-top)
                        mass += probabilities[s]
                    result[j] += top+np.log(mass)-np.log(gain[j,c//16])
                    probabilities /= mass
                probabilities = (1-refresh)*probabilities+refresh*pi
        x = fit.reshape(-1)
        for k in range(start*14,(start+32)*14):
            result[j] += prior_rhs[k]*x[k]-np.log(factor[0,k])-.5*prior[0,k]*x[k]**2
            for d in range(1,min(prior.shape[0],(start+32)*14-k)):
                result[j] -= prior[d,k]*x[k]*x[k+d]
    return result


def boundary_prior(prior, ar, sd, local_sd, x):
    """Use neighboring packets to constrain the common gain scale."""
    rhs = np.zeros(prior.shape[1])
    dims = np.arange(10)
    a, b = ar.T
    for t in range(32,len(x),32):
        first = t*14+dims
        last = first-14
        prev = last-14
        second = first+14
        # Replace the local warm-start distribution by noisy AR boundary links.
        w0 = .45/sd[t]**2
        w1 = .45/sd[t+1]**2
        prediction = a*x[t-1]+b*x[t-2]
        prior[0,first] += w0-1/local_sd[t]**2
        rhs[first] += w0*prediction
        adjustment = w1-1/sd[t+1]**2
        prior[0,first] += adjustment*a*a
        prior[0,second] += adjustment
        prior[14,first] -= adjustment*a
        rhs[second] += w1*b*x[t-1]
        rhs[first] -= w1*a*b*x[t-1]
        prior[0,last] += w0*a*a+w1*b*b
        prior[0,prev] += w0*b*b
        prior[14,prev] += w0*a*b
        rhs[last] += w0*a*x[t]+w1*b*(x[t+1]-a*x[t])
        rhs[prev] += w0*b*x[t]
    return rhs


def select_ranges(y, lead, products, sigma, fit, u, index, continuous,
                  shortlist, ar, sd, rho, scales, pi, refresh, use_boundary=False,
                  alternate_index=None, range_prior=None):
    rows = np.arange(len(y))[:,None]
    packet = rows//32
    packet_y = y.copy()
    packet_y[(rows[:,0]%32 < 2) | (rows[:,0]%32 >= 30)] = np.nan
    local_index = np.clip(index,packet*32,packet*32+31)
    local_sd = sd.copy()
    local_sd[::32] = marginal_scale(ar,sd)[::32]
    prior = source_prior(ar,local_sd,rho,scales,True)
    prior_rhs = (boundary_prior(prior,ar,sd,local_sd,fit[:,:10]) if use_boundary
                 else np.zeros(prior.shape[1]))
    chosen = np.zeros(len(shortlist),dtype=int)
    best = np.full(len(chosen),-np.inf)
    for rank in range(shortlist.shape[1]):
        gain = shortlist[:,rank].copy()
        local_y = packet_y
        if alternate_index is not None:
            local_index = np.clip(alternate_index[rank],packet*32,packet*32+31)
        if rank >= 3 and alternate_index is not None:
            changed = np.any(alternate_index[rank] != index,axis=1).reshape(-1,32).any(1)
            local_y = packet_y.copy()
            local_y[~changed.repeat(32)] = np.nan
        weight = np.log(continuous/gain).mean(1)
        start = fit.copy()
        start[:,:10] *= np.exp(weight.repeat(32))[:,None]
        for step in range(4):
            logp = emissions(local_y,lead,sigma,start[:,:10],start[:,10:],u,
                             local_index,gain,.14 if step < 2 else 0.)
            posterior = smooth_contacts(logp,pi,refresh,True)
            stats = sufficient(local_y,lead,products,sigma,posterior,gain,u)
            start, factor = solve(prior,stats,local_index,prior_rhs=prior_rhs)
        logp = emissions(local_y,lead,sigma,start[:,:10],start[:,10:],u,local_index,gain)
        confidence = packet_evidence(logp,local_y,pi,refresh,start,factor,prior,gain,prior_rhs)
        if range_prior is not None:
            ids = np.argmin(abs(gain[:,:,None]-GAIN),axis=2)
            confidence += np.log(range_prior[ids]).sum(1)
        if rank >= 3 and alternate_index is not None:
            confidence[~changed] = -np.inf
            confidence[changed] -= 5
        improve = confidence > best
        best[improve] = confidence[improve]
        chosen[improve] = rank
    return chosen

@njit
def selected_inverse(factor):
    width, size = factor.shape
    cov = np.zeros_like(factor)
    for i in range(size-1,-1,-1):
        last = min(size,i+width)
        for j in range(last-1,i-1,-1):
            value = 0.
            for k in range(i+1,last):
                value += factor[k-i,i]*cov[abs(j-k),min(j,k)]
            cov[j-i,i] = ((1/factor[0,i] if j == i else 0.)-value)/factor[0,i]
    return cov


@njit
def refined_emissions(y, lead, sigma, fit, covariance, index, gain, u, probs, site_correction, keep_cavity=False):
    """Remove the dominant local likelihood term before classifying contact."""
    n = len(y)
    logp = np.zeros((n,64,8))
    size = n if keep_cavity else 0
    cavity_error = np.zeros((size,64,8))
    cavity_cov = np.zeros((size,64,8,8))
    for t in range(n):
        for b in range(4):
            row = index[t,b]
            g = gain[t//32,b]
            ids = np.empty(11,np.int64)
            for d in range(10):
                ids[d] = 14*row+d
            ids[10] = 14*t+10+b
            cov = np.empty((11,11))
            for d in range(11):
                for e in range(11):
                    cov[d,e] = covariance[abs(ids[d]-ids[e]),min(ids[d],ids[e])]
            for c in range(16*b,16*b+16):
                if not np.isfinite(y[t,c]):
                    continue
                rg = u[c]/g
                designs = np.empty((8,11))
                hats = np.empty(8)
                for s in range(8):
                    value = rg*fit[t,10+b]
                    for d in range(10):
                        a = lead[s,c,d]
                        designs[s,d] = a
                        value += a*fit[row,d]
                    designs[s,10] = rg
                    hats[s] = value
                predicted_cov = np.zeros((8,8))
                projected = np.zeros((8,11))
                for s in range(8):
                    for d in range(11):
                        for e in range(11):
                            projected[s,d] += cov[d,e]*designs[s,e]
                residual = y[t,c]/g-hats
                for s in range(8):
                    for q in range(s,8):
                        value = 0.
                        for d in range(11):
                            value += projected[s,d]*designs[q,d]
                        predicted_cov[s,q] = value
                        predicted_cov[q,s] = value
                if len(site_correction):
                    for s in range(8):
                        for q in range(8):
                            residual[s] += predicted_cov[s,q]*site_correction[t,c,q]
                # Remove this observation's fitted precision one contact
                # state at a time, keeping all 8 predictive directions.
                for s in range(8):
                    p = probs[t,c,s]
                    if p < .00002:
                        continue
                    noise = sigma[s]**2/p
                    denom = max(noise-predicted_cov[s,s], .10*noise)
                    direction = predicted_cov[s].copy()
                    displacement = residual[s]/denom
                    for q in range(8):
                        residual[q] += direction[q]*displacement
                        for k in range(8):
                            predicted_cov[q,k] += direction[q]*direction[k]/denom
                if keep_cavity:
                    cavity_error[t,c] = residual
                    cavity_cov[t,c] = predicted_cov
                for s in range(8):
                    var = sigma[s]**2+predicted_cov[s,s]
                    logp[t,c,s] = -.5*(residual[s]**2/var+np.log(var))
    return logp, cavity_error, cavity_cov



@njit
def moment_correction(stats, y, lead, sigma, posterior, error, covariance, u, gain, old):
    """Match the mean of the local contact mixture at fixed site precision."""
    hx, hr = stats[-2],stats[-1]
    result = np.zeros_like(posterior)
    for t in range(len(y)):
        for c in range(64):
            if not np.isfinite(y[t,c]):
                continue
            b = c//16
            multiplier = u[c]/gain[t//32,b]
            local = covariance[t,c]
            resid = error[t,c]
            score = np.empty(8)
            for s in range(8):
                score[s] = posterior[t,c,s]*resid[s]/(sigma[s]**2+local[s,s])
            for s in range(8):
                shifted = resid[s]
                for q in range(8):
                    shifted -= local[s,q]*score[q]
                correction = score[s]-posterior[t,c,s]*shifted/sigma[s]**2
                previous = old[t,c,s] if len(old) else 0.
                correction = .65*correction+.35*previous
                result[t,c,s] = correction
                hr[t,b] += correction*multiplier
                for d in range(10):
                    hx[t,b,d] += correction*lead[s,c,d]
    return result

def restore(record):
    with threadpool_limits(limits=2, user_api='blas'):
        return restore_record(record)



def refine_packets(y, lead, sigma, prior, stats, index, offset, gain, ranges, u,
                   pi, penalty):
    """Re-evaluate each bank against the other three banks' reconstruction."""
    tested_gain = ranges.copy()
    tested_offset = offset.copy()
    packets = np.arange(len(offset))
    candidates = np.broadcast_to(GAIN,(len(offset),1,3)).copy()
    for b in range(4):
        holdout, _ = solve(prior,stats,index,omit=b)
        block = slice(b*16,b*16+16)
        scores = packet_candidates(y[:,block],lead[:,block],sigma,holdout[:,:10],
                                   u[block],pi,candidates,offset[:,b],b != 0)
        if b == 0:
            scores[:,[0,1,3,4],:] = -np.inf
        incumbent = np.argmin(abs(ranges[:,b,None]-GAIN),axis=1)
        scores[packets,offset[:,b]+2,incumbent] += penalty
        selected = scores.reshape(len(offset),-1).argmax(1)
        tested_offset[:,b] = selected//3-2
        tested_gain[:,b] = GAIN[selected%3]
    return tested_offset, tested_gain, np.where(tested_gain == ranges,gain,tested_gain)

def restore_record(record):
    y, lead, sigma = (record[key] for key in ('y','lead','sigma'))
    ar, sd = record['ar'], record['sd']
    refresh, *pi = record['contact']
    pi = np.array(pi)
    n = len(y)
    t = np.arange(n)[:,None]
    scale = marginal_scale(ar,sd)
    local = np.empty((n,4,10))
    refs = np.empty((n,4))
    u = np.empty(64)
    for b in range(4):
        block = slice(b*16,b*16+16)
        local[:,b], refs[:,b], u[block] = initial_bank(y[:,block],lead[:,block],sigma,scale,pi,refresh)
    timing_shortlist = initial_timing(local, scale)
    offset = timing_shortlist[:,0].copy()
    index = np.clip(t+offset.repeat(32,axis=0),0,n-1)
    gain = np.ones((n//32,4))
    source = np.zeros((n,10))
    counts = np.zeros((n,1))
    for b in range(4):
        np.add.at(source,index[:,b],local[:,b])
        np.add.at(counts,index[:,b],1)
    source /= np.maximum(counts,1)
    fit = np.column_stack((source,refs))
    products = lead[:,:,:,None]*lead[:,:,None,:]
    rho, scales = pickup_prior(refs)
    prior = source_prior(ar, sd, rho, scales)
    for iteration in range(31):
        current = emissions(y,lead,sigma,fit[:,:10],fit[:,10:],u,index,gain,.30*max(0,1-iteration/10))
        posterior = smooth_contacts(current,pi,refresh)
        stats = sufficient(y,lead,products,sigma,posterior,gain,u)
        fit, factor = solve(prior,stats,index)
        u = update_coupling(y,lead,sigma,posterior,fit,index,gain,u)
        if iteration in (3,8,14,19):
            rho, scales = pickup_prior(fit[:,10:],rho)
            prior = source_prior(ar,sd,rho,scales)
        fit_index = index
        if iteration == 7:
            # Test timing against the joint source. Free pickup profiling
            # prevents a reference error from becoming a timing error.
            for b in range(1,4):
                block = slice(b*16,b*16+16)
                scores = packet_candidates(y[:,block],lead[:,block],sigma,fit[:,:10],
                                           u[block],pi,gain[:,b,None,None],
                                           offset[:,b],True)[:,:,0]
                scores[np.arange(len(offset)),offset[:,b]+2] += 8
                offset[:,b] = scores.argmax(1)-2
            index = np.clip(t+offset.repeat(32,axis=0),0,n-1)
        moments = gain_moments(y,lead,sigma,posterior,fit,index,u)
        proposed = gain_update(moments)
        if iteration < 10:
            correction = np.clip(relative_gain_step(stats,fit,fit_index,factor),-.30,.30)
            # The relative gains are identifiable even before the packet's
            # absolute scale has been assigned a discrete range.
            log_g = np.log(gain) + .85*correction
            log_g -= log_g.mean(axis=1,keepdims=True)
            gain = np.exp(np.clip(log_g,-.85,.85))
        elif iteration == 10:
            shortlist = gain_shortlist(gain,moments,fit[:,:10],ar,sd)
            selected = select_ranges(y,lead,products,sigma,fit,u,index,gain,
                                     shortlist,ar,sd,rho,scales,pi,refresh)
            ranges = shortlist[np.arange(len(gain)),selected]
            shift = np.log(gain/ranges).mean(1)
            fit[:,:10] *= np.exp(shift.repeat(32))[:,None]
            gain = ranges.copy()
        elif iteration in (15, 25):
            offset, ranges, gain = refine_packets(
                y,lead,sigma,prior,stats,index,offset,gain,ranges,u,pi,
                30 if iteration == 15 else 40)
            index = np.clip(t+offset.repeat(32,axis=0),0,n-1)
        elif iteration == 22:
            errors = np.log(gain[:,None,:]/GAIN[RANGES][None,:,:])
            relative = (errors-errors.mean(2,keepdims=True))**2
            candidates = GAIN[RANGES[np.argsort(relative.sum(2),axis=1)[:,:3]]]
            # Do not revisit a timing or gain decision on the basis of
            # the old source scale alone. Fit the coupled alternatives.
            holdout, _ = solve(prior,stats,index,omit=0)
            master = packet_candidates(y[:,:16],lead[:,:16],sigma,holdout[:,:10],
                                       u[:16],pi,gain[:,0,None,None],offset[:,0],True)[:,:,0]
            master[:,2] += 10
            correction = master.argmax(1)-2
            shifted = offset.copy()
            shifted[:,1:] -= correction[:,None]
            shifted[np.any(abs(shifted)>2,axis=1)] = offset[np.any(abs(shifted)>2,axis=1)]
            alternatives = [shifted]
            for option in range(timing_shortlist.shape[1]):
                alternative = timing_shortlist[:,option].copy()
                duplicate = np.all(alternative == offset,axis=1)
                for previous in alternatives:
                    duplicate |= np.all(alternative == previous,axis=1)
                alternative[duplicate] = offset[duplicate]
                if np.any(alternative != offset):
                    alternatives.append(alternative)
            candidate_offsets = [offset,offset,offset]
            for alternative in alternatives:
                if np.any(alternative != offset):
                    candidate_offsets.append(alternative)
                    candidates = np.concatenate((candidates,ranges[:,None,:]),axis=1)
            candidate_indices = [
                np.clip(t+alternative.repeat(32,axis=0),0,n-1)
                for alternative in candidate_offsets
            ]
            rate = np.mean(ranges[:,:,None] == GAIN,axis=(0,1))
            range_prior = np.clip((rate+.05)/1.15,.15,.55)
            selected = select_ranges(y,lead,products,sigma,fit,u,index,gain,
                                     candidates,ar,sd,rho,scales,pi,refresh,True,
                                     alternate_index=candidate_indices,range_prior=range_prior)
            offset = np.stack(candidate_offsets,axis=1)[np.arange(len(gain)),selected]
            index = np.clip(t+offset.repeat(32,axis=0),0,n-1)
            revised = candidates[np.arange(len(gain)),selected]
            shift = np.log(gain/revised).mean(1)
            fit[:,:10] *= np.exp(shift.repeat(32))[:,None]
            gain = np.where(revised == ranges,gain,revised)
            ranges = revised
        else:
            gain = np.clip(.30*proposed+.70*gain,.98*ranges,1.02*ranges)
    correction = np.empty((0,64,8))
    for step in range(6):
        covariance = selected_inverse(factor)
        refined, error, local_cov = refined_emissions(y,lead,sigma,fit,covariance,index,gain,u,
                                                       posterior,correction,step >= 2)
        posterior = smooth_contacts(refined,pi,refresh)
        stats = sufficient(y,lead,products,sigma,posterior,gain,u)
        if step >= 2:
            correction = moment_correction(stats,y,lead,sigma,posterior,error,local_cov,u,gain,
                                           correction)
        fit, factor = solve(prior,stats,index)
    mean = np.clip(fit[:,:8],-32,32).copy()
    # Equal class weighting gives a single compromise for the two cost profiles.
    p = posterior[:,:,0].clip(0,1)
    intact = np.clip(pi[0],1e-9,1-1e-9)
    healthy = p*(1-intact)/(p*(1-intact)+(1-p)*intact)
    variance = selected_inverse(factor)[0].reshape(n,14)[:,:8].copy()
    return mean, healthy, (factor,variance)


def propagate(mean, state):
    factor, variance = state
    rng = np.random.default_rng(172953)
    noise = rng.standard_normal((factor.shape[1],4))
    draws, info = dtbtrs(factor,noise,uplo='L',trans='T')
    if info:
        raise RuntimeError('Could not solve for posterior histories')
    delta = draws.reshape(len(mean),14,4)[:,:8].transpose(2,0,1)
    # Four antithetic pairs, stratified in the one-dimensional marginals.
    magnitude = np.abs(delta)
    ranking = np.argsort(np.argsort(magnitude,axis=0),axis=0)
    std = np.sqrt(np.maximum(variance,0.))
    delta = np.sign(delta)*np.array([.158,.491,.896,1.647])[ranking]*std
    headroom = 32-np.abs(mean)
    delta = np.clip(delta,-headroom,headroom)
    return np.concatenate((mean+delta,mean-delta),axis=0)
