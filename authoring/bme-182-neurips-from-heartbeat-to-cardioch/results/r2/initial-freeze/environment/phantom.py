"""Fixed instrument calibration and forward model. All leading axes are beats."""
import numpy as np
import torch

N_RING, N_AZ = 8, 24
ANGLE = np.array([0., 1., 2., 4., 5., 1.5, 2.6, 3.2, 3.8, 4.4, 5., 5.6])
SIGN = np.array([1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1.])
SCALE = np.array([4., 10., .18, .25, 1.])


def basis(a):
    return np.stack([np.ones_like(a), np.cos(a), np.sin(a),
                     .72*np.cos(2*a), .72*np.sin(2*a)], -1) / np.sqrt(2+.72**2)


H = basis(ANGLE)
AZ = np.tile(np.arange(N_AZ)*2*np.pi/N_AZ, N_RING)
Z = np.repeat(np.linspace(.12, 1., N_RING), N_AZ)
U = basis(AZ)
W = np.exp(5*np.cos(AZ[:, None]-ANGLE))
W /= W.sum(1, keepdims=True)


def fields(x):
    return (H @ x.swapaxes(-1, -2)) * SCALE


def pulse(t, wave):
    """Voltage template with unit gain, unwrapped time in samples."""
    if wave == 0:
        return (np.exp(-.5*(t/4.6)**2) - .23*np.exp(-.5*((t+10)/3.2)**2)
                - .36*np.exp(-.5*((t-12)/4.7)**2))
    return .31*np.exp(-.5*(t/21.)**2) + .055*np.exp(-.5*((t+24)/14.)**2)


def voltage(f, cal):
    t = np.arange(600)
    y = (.11*np.exp(-.5*((t-512)/12.)**2)
         + np.exp(f[..., 2, None])*pulse((t+300)%600-300-f[..., 0, None], 0)
         + np.exp(f[..., 3, None])*pulse(t-cal['tp']-f[..., 1, None], 1))
    return y * (SIGN*cal['mv'])[..., None]


def encode(model, y):
    with torch.no_grad():
        lag, phase = model.condition(torch.as_tensor(y, dtype=torch.float32),
                                     torch.as_tensor(SIGN, dtype=torch.float32))
    return lag.numpy().astype(float), phase.numpy().astype(float)


def rest(radii):
    r = np.sqrt(1-(1-Z)**2)
    return np.stack((r*radii[0]*np.cos(AZ), r*radii[1]*np.sin(AZ), radii[2]*Z), -1)


def drive(x, phase):
    # Readout of the measured phase and morphology at the lead locations.
    f = fields(x)
    dep = .5*(phase[..., 0, 0]+phase[..., 1, 0])
    rep = phase[..., 2, 0]
    return np.stack([.044*dep+.015*phase[..., 1, 1]+.002*f[..., 0],
                     .067*rep+.024*phase[..., 2, 1]+.0025*f[..., 1],
                     .35*f[..., 2]+.50*f[..., 3],
                     .10*phase[..., 2, 1]-.12*dep], -1)


def positions(x, phase, radii, vertex, frame):
    """Indexed geometry, vertex and frame shaped (B,M), or (1,M) for broadcast."""
    signal = W[vertex] @ drive(x, phase)
    reserve = (U[vertex]*x[:, None, 4, :]).sum(-1)
    early, late, power, shear = np.moveaxis(signal, -1, 0)
    onset = .071 + .048*np.tanh(early/.048)
    peak = .373 + .124*np.tanh((late+.48*early)/.124)
    end = .82 + .09*np.tanh(late/.12)
    t = frame/50.
    active = np.sin(.5*np.pi*np.clip((t-onset)/(peak-onset), 0., 1.))**2
    active *= np.cos(.5*np.pi*np.clip((t-peak)/(end-peak), 0., 1.))**2
    a = active*(1+.37*np.tanh(.74*reserve+2*power))
    z = Z[vertex]
    theta = AZ[vertex]+a*((.24+.18*np.tanh(shear*5))*(.57-z))
    radius = np.sqrt(1-(1-z)**2)*(1-a*(.26-.065*z))
    return np.stack([radii[0]*radius*np.cos(theta), radii[1]*radius*np.sin(theta),
                     radii[2]*z*(1-.135*a)], -1)


def tracks(x, phase, study):
    v = study['vertex']
    disp = positions(x, phase, study['radii'], v, study['frame'])-rest(study['radii'])[v]
    return (disp*study['beam']).sum(-1)


def render(model, x, study):
    clean = voltage(fields(x), study)
    lag, phase = encode(model, clean)
    i = np.arange(50*len(Z))[None]
    xyz = positions(x, phase, study['radii'], i % len(Z), i // len(Z))
    return clean, lag, phase, xyz.reshape(len(x), 50, len(Z), 3)
