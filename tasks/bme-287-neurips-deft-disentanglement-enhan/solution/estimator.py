"""Inference for a cap with contact telemetry and reference pickup."""
import numpy as np
from itertools import permutations
from scipy.linalg import hadamard

REF = np.repeat([8.,5.],3)
r,c = np.divmod(np.arange(16), 4)
i,j = np.nonzero(np.triu(abs(r[:,None]-r)+abs(c[:,None]-c)==1))
code = hadamard(8)[(r+2*c)%5] / np.sqrt(8.)
edge = np.eye(16)[i] - np.eye(16)[j]


def transfer(p, good, sigma):
    # Symmetric neighbor transfer. Estimate the axis of the two-channel
    # pilot response for each edge, pooling endpoints over a common epoch.
    u = (p @ code.T) * good[...,None]
    d = u.diagonal(axis1=2,axis2=3)
    a,b = d[...,i], d[...,j]
    x,y = u[...,i,j], u[...,j,i]
    moments = np.stack([a*a+b*b-x*x-y*y, 2*(a*x+b*y)], -1)
    cum = moments.cumsum(1)
    blocks = np.stack([cum[:,3:12],cum[:,-1:]-cum[:,3:12]],2)
    cos,sin = np.moveaxis(blocks,-1,0)
    angle = np.clip(.5*np.arctan2(sin,cos),0,.55)
    gain = .5*(np.hypot(cos,sin)-cos)
    h = np.tan(angle)/(1+np.tan(angle))
    evidence = np.where((h>.078)&(sin>0),np.maximum(gain-12*sigma,0.),0.)
    best = evidence.sum((2,3)).argmax(1)
    idx = np.arange(len(p)),best
    strength = np.where(evidence[idx]>0, np.clip(h[idx],.115,.37),0.)
    # Drop weaker candidates that would share a contact.
    scores = evidence[idx]
    incident = np.max(scores[...,None]*abs(edge),axis=2)
    strength *= scores>=np.maximum(incident[...,i],incident[...,j])
    mat = np.eye(16) - (edge.T*strength[...,None,:]) @ edge
    return np.where((np.arange(16)<best[:,None]+4)[...,None,None],mat[:,:1],mat[:,1:])


def unmix(x):
    """Profile a shared change in the two nuisance fields.

    A different weighting per band is essential when cortical power falls.
    Use the distribution of residual energy over the ten quadratures, then
    refit conditional on the inferred boundary and propagate leverage.
    """
    n = len(x)
    data = x[:,:,:5].reshape(n,16,5,2,10).swapaxes(2,3)
    data = data / np.array([8.,5.])[None,None,:,None,None]
    source, art = data[:,:,:,:3],data[:,:,:,3:]
    transpose = art.swapaxes(-1,-2)
    gram = art @ transpose
    cross = source @ transpose
    # Reject isolated gross failures of the sensor fit.
    base = 1 / np.maximum(1.,np.trace(gram,axis1=-2,axis2=-1)/180.)
    weight = base[...,None]*np.ones(3)
    ridge = np.eye(2)*1.7
    def split(total):
        acc = total.cumsum(1)
        return np.stack([acc[:,3:12],acc[:,-1:]-acc[:,3:12]],2)

    for step in range(3):
        a = split((weight[...,None,None]*gram[:,:,:,None]).sum(2))
        b = split((weight[...,None]*cross).sum(2))
        inverse = np.linalg.inv(a+ridge)
        coef = (inverse @ b[...,None])[...,0].clip(-.56,.56)
        # Compare hypotheses after profiling cortical energy. The same
        # posture should explain all three projections and both bands.
        score = np.sum(coef*b,axis=(2,3,4))
        cut = np.argmax(score,axis=1)
        def expand(v):
            sides = v[np.arange(n),cut]
            return sides[np.arange(n)[:,None],(np.arange(16)>=cut[:,None]+4).astype(int)]
        field = expand(coef)
        cleaned = source-field[:,:,None]@art
        energy = np.sum(cleaned**2,-1)
        if step<2:
            typical = np.median(energy,axis=1,keepdims=True)
            weight = base[...,None]/(.13 + .66*energy + .21*typical)
    h = expand(inverse)
    influence = np.einsum('nwbij,nwdij->nwbd',gram,h)
    # First-order loss in neural degrees of freedom and residual field drift.
    dof = np.minimum(.24,weight*influence/10)
    power = energy/(1-dof)
    variance = (.0006*gram.trace(axis1=-2,axis2=-1)[...,None] + .058*influence)
    return power.reshape(n,16,6)*REF**2, variance.reshape(n,16,6)*REF**2


def transient(obs,var):
    """Marginalize over transient spectral imbalance and preserve focal changes."""
    n = len(obs)
    delta = .5*(obs[:,:,:3]-obs[:,:,3:])
    v = .25*(var[:,:,:3]+var[:,:,3:])+.00015
    mid = np.arange(.09,.291,.01)
    levels = np.r_[0.,mid,-mid]
    dist = (delta[...,None]-levels)**2/v[...,None]
    # Heavy tails prevent a single lateralized event from masquerading
    # as a trial-wide equalizer shift when the other channels agree.
    score = (-1.15*np.log1p(dist/.7)).sum(2)
    step = np.arange(11)
    events = np.array([(step>=a)&(step<b) for a in range(11)
                       for b in range(a+2,min(11,a+6)+1)],float)
    gain = events @ (score[:,:,1:]-score[:,:,:1])
    logprob = gain.reshape(n,-1)-np.log(gain.shape[1]*gain.shape[2]/4)
    logprob = np.column_stack((np.zeros(n),logprob))
    prob = np.exp(logprob-logprob.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    marginal = events.T @ prob[:,1:].reshape(gain.shape)
    mean = marginal @ levels[1:]
    unc = marginal @ levels[1:]**2 - mean**2
    return mean[...,None]*np.r_[1.,1.,1.,-1.,-1.,-1.], unc[...,None]


def contact_mask(eeg, pilot, power, noise):
    """Require amplifier noise and a positive matched response to this contact."""
    # An abrupt step leaks into both noise and pilot bins. A constant with
    # one jump has at most one transition, even after float32 conversion.
    varying = np.count_nonzero(eeg[..., 1:] != eeg[..., :-1], axis=-1) > 1
    # Neighbour codes are orthogonal. Even at maximum bridging the expected
    # own response is at least exp(-1) * (1 - .36) of the injected RMS.
    own = np.sum(pilot * code, axis=-1) / 2.25
    return varying & (own > .12) & (power > .1*noise) & (power < 3*noise)


def estimate(eeg,maps):
    n,w,m,_ = eeg.shape
    spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2)/200)
    def quad(bins):
        z = spec[...,bins]
        return np.stack([z.real,-z.imag],-1).reshape(n,w,m,-1).astype(float)
    y = quad(np.r_[8:13,18:23])
    pilot = quad([31,37,43,49])
    power = np.mean(abs(spec[...,54:98])**2,-1)/2
    noise = max(np.median(power),1.e-5)
    good = contact_mask(eeg, pilot, power, noise)
    mix = transfer(pilot,good,noise)
    model = mix @ maps[:,None]
    pattern = 2.25*(mix @ code)
    precision = (pattern**2).sum(-1)
    initial = ((pattern*pilot).sum(-1)/precision).clip(.28,3)
    g = initial.copy()
    # Project out the five fields and a free common reference. Profile
    # their amplitudes out again for every linearization of the gains.
    eye = np.eye(16)
    pen = np.diag([.002]*3+[.0003]*2+[.002])
    weights = good.astype(float)
    for step in range(6):
        design = np.concatenate([g[...,None]*model,np.ones_like(g[...,None])],-1)
        right = (design*weights[...,None]).swapaxes(-1,-2)
        filt = np.linalg.solve(right@design + pen*noise,right)
        x = filt@y
        resid = y-design@x
        if step==5:
            break
        proj = weights[...,None]*(eye-design@filt)
        if step==0:
            # Studentized leave-one-electrode residual localizes spectrally
            # silent contact pops even when the channel has high leverage.
            score = np.sum(resid**2,-1)*good/np.maximum(proj.diagonal(axis1=-2,axis2=-1),.01)
            peak = score.max(2,keepdims=True)
            weights *= ~((score==peak)&(peak>15.))
            continue
        signal = model @ x[...,:5,:]
        gram = signal @ signal.swapaxes(-1,-2)
        delta = np.sum(signal*resid,-1)*weights + precision*(initial-g)
        system = proj*gram + eye*precision[...,None]
        g = (g+np.linalg.solve(system,delta[...,None])[...,0]).clip(.3,2.95)
    p, field_noise = unmix(x)
    v = noise*np.tile((filt[:,:,:3]**2).sum(-1),(1,1,2))
    z = .5*np.log(np.maximum(p-8*v-.10*field_noise,.16)/REF**2)
    err = np.mean((resid*weights[...,None])**2,(-2,-1))
    inflation = np.clip(err/noise,1,18)
    var = (.0011+(1.5*v+.14*field_noise)/np.maximum(p-8*v-.10*field_noise,.25))*inflation[...,None]
    return z,var


def prepare(eeg,maps,calibration):
    z,var = estimate(eeg,maps)
    ez,ev = estimate(*calibration[:2])
    c,s = (x.astype(float) for x in calibration[2:])
    residual = (ez-s[:,None]-np.exp(.5*s[:,None])*c).reshape(len(c),16,2,3)
    wt = 1/ev.reshape(residual.shape)
    bias = np.median(residual,(0,3),keepdims=True)
    wt /= 1+((residual-bias)/.15)**2
    bias += ((residual-bias)*wt).sum((0,3),keepdims=True)/wt.sum((0,3),keepdims=True)
    # Calibrators can have private excursions too. A paired contrast
    # estimates that nuisance without subtracting true cortical changes.
    centered = residual - bias
    vcal = ev[:,3:14]
    tilt,_ = transient(centered[:,3:14].reshape(len(c),11,6),vcal)
    residual[:,3:14] -= tilt.reshape(len(c),11,2,3)
    wt = 1/(ev.reshape(residual.shape)+.001)
    for _ in range(2):
        robust = wt / (1+((residual-bias)/.10)**2)
        bias += ((residual-bias)*robust).sum((0,3),keepdims=True)/robust.sum((0,3),keepdims=True)
    z -= np.repeat(bias.reshape(1,16,2),3,-1)
    ref = calibration[2].astype(float)
    # Fit a population covariance in response coordinates with paired spatial
    # permutations, onset jitter and independent source noise.
    ref = np.concatenate([ref[:,:,[*idx,*(j+3 for j in idx)]] for idx in permutations(range(3))])
    ref = np.concatenate([ref, ref, np.roll(ref,1,1), np.roll(ref,-1,1)])
    examples = ref[:,3:14].reshape(len(ref),-1)
    mu = examples.mean(0)
    cov = 1.10*np.cov(examples.T)+.0007*np.eye(66)
    rest = np.r_[:3,14:16]
    r = z[:,rest]
    rvar = var[:,rest]
    s = np.median(r,1)
    for _ in range(3):
        # A high-power artifact can make the plug-in log variance too
        # optimistic. Limit leverage in both tails, especially for spikes.
        delta = r - s[:, None]
        tail = 4 * delta**4 + 2 * np.maximum(delta, 0.)**4
        wr = 1 / (rvar + .16*delta**2 + tail)
        s = (r*wr).sum(1)/wr.sum(1)
    vs = 1/wr.sum(1)
    active = z[:,3:14]-s[:,None]
    correction,unc = transient(active,var[:,3:14]+vs[:,None])
    z[:,3:14] -= correction
    var[:,3:14] += unc
    scale = np.exp(.5*s[:,None])
    obs = ((z[:,3:14]-s[:,None])/scale).reshape(len(s),-1)
    v = (var[:,3:14]/scale**2).reshape(len(s),-1)
    # In gross motion failures several otherwise precise channels can jump
    # together. Positive excursions far beyond calibration rebounds get
    # bounded influence before allowing them to move the baseline.
    upper = np.percentile(examples,99.5,axis=0)
    excess = np.maximum(obs-upper-.12,0)
    shock = np.mean(excess.reshape(len(s),11,6)**2,axis=2)
    v += 5*excess**2 + np.repeat(.4*shock,6,axis=1)
    eye = np.eye(66)
    col = np.tile(np.eye(6),(11,1))
    offset = (col*(vs/scale[:,0]**2)[:,None]) @ col.T
    for k in range(2):
        system = cov + offset + eye*v[...,None]
        alpha = np.linalg.solve(system,(obs-mu)[...,None])
        content = mu + (cov@alpha)[...,0]
        v = v + .05*(obs-content)**2
    # Condition a second prior on the local strength of the event. Quiet
    # regions need stronger shrinkage than short focal suppressions. Share
    # support in time but let the two bands separate.
    amplitude = abs(content.reshape(len(s),11,6))
    nearby = np.pad(amplitude,((0,0),(1,1),(0,0)))
    support = np.maximum(amplitude,.65*np.maximum(nearby[:,2:],nearby[:,:-2]))
    support = np.maximum(support,.42*np.roll(support,3,axis=-1))
    stretch = np.clip(.21+4.1*support.reshape(len(s),-1),.32,1.8)
    local = stretch[:,:,None]*cov*stretch[:,None,:] + eye*.00055
    center = stretch*mu
    alpha = np.linalg.solve(local+offset+eye*v[...,None],(obs-center)[...,None])
    selected = center + (local@alpha)[...,0]
    content = .22*content + .78*selected
    style = s + vs/scale[:,0] * (col.T@alpha)[...,0]
    # Compensate attenuation in large suppressions. Apply smooth shrinkage
    # near rest without a hard cutoff for weak or short motor responses.
    content += .07*np.minimum(content+.13,0.)
    content *= 1 - .5*np.exp(-(content/.14)**2)
    style = style.clip(-1.45,1.45)
    content = content.clip(-1.55,1.0)
    clean = np.broadcast_to(style[:,None],z.shape).copy()
    clean[:,3:14] += content.reshape(len(s),11,6)*np.exp(.5*style[:,None])
    # Partial phase lead for the downstream recurrent filter.
    clean[:,1:] += .12*np.diff(clean,axis=1)
    logp = np.log(np.clip(1/(.007+var*.09),65,150))
    return np.clip(clean[:,None],-5,5), np.clip(style,-2,2),logp
