"""Rapid visual events in independent runs, sampled on the scanner clock."""
import numpy as np

# mean delay, spread, undershoot, gain variation, ISI, temporal correlation,
# white innovation scale, physiological load, modes, motion, local variation
SETTINGS = [
    (5.0,.65,.16,.16,3.2,.25,.26,.54,2,.025,.13),
    (6.6,.85,.22,.17,3.4,.25,.28,.58,3,.020,.12),
    (4.2,.55,.12,.23,2.6,.35,.29,.52,2,.025,.14),
    (5.2,1.25,.30,.20,3.1,.38,.26,.62,3,.030,.13),
    (5.8,.85,.14,.30,2.9,.28,.28,.52,2,.050,.12),
    (5.1,.90,.15,.15,2.5,.30,.28,.59,3,.035,.14),
    (5.6,.80,.32,.23,3.0,.20,.25,.70,4,.025,.12),
    (4.8,.65,.19,.26,3.3,.58,.26,.49,2,.045,.13),
    (5.3,.75,.13,.19,3.0,.32,.29,.55,3,.080,.12),
    (6.0,.70,.26,.21,3.2,.42,.27,.61,3,.045,.16),
    (4.6,.75,.21,.21,2.8,.35,.28,.67,4,.040,.12),
    (5.5,1.05,.22,.26,2.7,.40,.30,.58,3,.055,.14),
]


def pulse(peak, width):
    x = np.arange(30) / peak
    return x**width * np.exp(width*(1-x))


def case(seed, regime, subject):
    rng = np.random.default_rng([seed, regime, subject])
    rand = rng.standard_normal
    delay, spread, dip, gain, gap, ar, sig, phys, k, motion, local = SETTINGS[regime]
    local *= .72
    phys *= 1.32
    R, P, W, S, A, L = 3, 4, 24, 40, 16, 320
    V, E, D = P*W, S+A, 10
    parcel = np.repeat(np.arange(P), W)
    # Localizer and test stimuli excite shared and private voxel preferences.
    weights = rand((D, V))
    weights[6:, :2*W] *= .44
    weights[:6, 2*W:] *= .48
    weights *= rng.uniform(.72,1.2,V) / np.linalg.norm(weights, axis=0)
    z = rand((L+E, D))
    b = z @ weights + local*rand((L+E,V))
    prior, beta, anchor = np.split(b, [L, L+S])
    label = rng.permutation(np.tile(np.arange(L), 3))
    struct = np.tanh(z[:L,:6] @ rand((6,16)) / 2)
    tokens = np.stack([z[:L,4:] @ rand((6,16)), z[:L,6:] @ rand((4,16))],1)
    data = dict(local=prior[label]+.10*rand((len(label),V)), label=label,
                parcel=parcel, anchor=anchor, structure=struct, tokens=tokens)
    onset = np.cumsum(2+rng.binomial(3,(gap-2)/3,size=(R,E)),1)
    T = int(onset.max()+32)
    event = np.stack([rng.permutation(np.arange(-A,S)) for _ in range(R)])
    Y = np.empty((R,T,V))
    H = np.empty((R,P,30))
    x = np.linspace(-1,1,T)
    parcel_peak = delay + spread*rng.uniform(-1,1,P)
    for r in range(R):
        drive = np.zeros((T,V))
        drive[onset[r]] = np.vstack([beta, anchor[::-1]])[event[r]]
        for p in range(P):
            cols = parcel == p
            peak = np.clip(parcel_peak[p]+rng.uniform(-.65,.65),3.4,7.6)
            h = pulse(peak,rng.uniform(4.6,7.4))-dip*rng.uniform(.72,1.25)*pulse(rng.uniform(13,18),11)
            H[r,p] = h * (1 + gain*rng.uniform(-1,1)) / h.max()
            signal = np.stack([np.convolve(col,H[r,p])[:T] for col in drive[:,cols].T],1)
            drift = np.column_stack([x**j for j in range(3)]) @ rand((3,W))
            white = rand((T,W))
            for j in range(1,T):
                white[j] = ar*white[j-1]+np.sqrt(1-ar*ar)*white[j]
            # Compartment-specific pulsatility, low-frequency vasomotion and respiration.
            phase = rng.uniform(0,6.28,k) + np.cumsum(
                rng.uniform(.18,1.8,k)+.09*rand((T,k)),0)
            modes = np.sin(phase) + .5*rand((T,k))
            modes[:,0] = np.convolve(rand(T),np.ones(8)/np.sqrt(8),'same')
            spatial = rand((k,W)) + .65 * rand((k,D)) @ weights[:,cols]
            burst = (rng.random(T)<motion)[:,None]*rng.uniform(1.7,3.8)*rand((T,W))
            Y[r][:,cols] = signal+drift+sig*white+phys*modes@spatial/np.sqrt(k)+burst
    order = rng.permutation(V)
    data.update(onset=onset, event=event, bold=Y[:,:,order], parcel=parcel[order],
                local=data['local'][:,order], anchor=anchor[:,order])
    return data, H, beta[:,order]
