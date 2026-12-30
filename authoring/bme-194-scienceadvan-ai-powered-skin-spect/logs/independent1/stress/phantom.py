"""Synthetic calibration bench. No clinical measurements."""
import numpy as np
from scipy.ndimage import gaussian_filter
from hsi import tivita_wavelengths

# blur, lateral color, detector noise, spikes, dead width, gain, reference noise,
# oxygen, haemoglobin, water, mottling scale, surface modulation
REGIMES = [
    (.63, .64, 3.8, .018, 5, .08, .010, .67, .56, .55, 1., .10),
    (.87, .82, 4.1, .022, 4, .07, .013, .61, .49, .58, .85, .08),
    (.58, 1.09, 3.6, .016, 7, .09, .011, .72, .50, .52, .88, .11),
    (.70, .82, 6.2, .026, 4, .08, .016, .59, .54, .59, 1.2, .12),
    (.67, .51, 4.4, .046, 6, .11, .017, .62, .61, .66, .96, .14),
    (.76, .79, 4.9, .019, 9, .08, .012, .65, .43, .55, 1.1, .11),
    (.68, .72, 4.3, .020, 6, .14, .022, .53, .64, .65, 1.2, .12),
    (.74, .94, 4.5, .028, 5, .10, .014, .52, .56, .71, 1., .13),
    (.59, .85, 3.9, .025, 4, .10, .013, .74, .35, .46, .78, .09),
    (.81, .68, 4.7, .020, 7, .09, .014, .68, .52, .60, .72, .12),
    (.72, .83, 4.8, .030, 5, .08, .013, .56, .61, .69, 1., .21),
    (.83, .97, 5.5, .035, 7, .12, .019, .51, .47, .67, .89, .16),
]


def sample(d, seed, regime, rep):
    rng = np.random.default_rng([seed, regime, rep])
    blur, color, noise, spikes, gap, amp, ref, sat, hb, wet, scale, depth = REGIMES[regime]
    h, w, radius = 48, 52, 21
    y, x = np.mgrid[:h, :w]
    mask = (y-24)**2 + (x-25)**2 <= radius**2
    def field(s):
        z = gaussian_filter(rng.standard_normal((h, w)), s)
        return (z-z.mean()) / z.std()

    # Fine branching vessels, compact hypoxic regions and slowly varying tissue.
    angle = (rep + rng.uniform(-.12,.12))*np.pi/4 + rng.integers(2)*np.pi
    u = np.cos(angle)*x + np.sin(angle)*y
    v = -np.sin(angle)*x + np.cos(angle)*y
    phase = rng.uniform(0, 6.28, 6)
    vessel = np.exp(-(np.sin(.36*v/scale + .83*np.sin(.37*u + phase[0])+phase[1])/.32)**2)
    vessel = np.maximum(vessel, .74*np.exp(-(np.sin(.27*u+.8*np.cos(.46*v)+phase[2])/.25)**2))
    foci = np.zeros((h,w))
    for theta in np.arange(8)*np.pi/4+angle:
        rr = rng.uniform(7,17)
        dist = np.hypot(x-25-rr*np.cos(theta),y-24-rr*np.sin(theta))
        foci = np.maximum(foci, 1/(1+np.exp((dist-rng.uniform(2.2,3.65)*scale)*3.6)))
    mottled = np.tanh(field(1.55*scale))
    oxy = (sat+.06*np.tanh(field(5))-.16*foci-.115*vessel+.072*mottled).clip(.13,.94)
    total = (hb+.09*np.tanh(field(4))+.155*vessel+.066*foci+.033*mottled).clip(.19,.94)
    water = wet+.10*np.tanh(field(4))+.105*foci+.026*mottled
    scatter = .32+.095*np.tanh(field(6))+.038*vessel
    shade = .42+depth*np.tanh(field(4))+.022*field(.8)+.055*vessel
    p = np.stack([shade, scatter, oxy*total, (1-oxy)*total, water], axis=-1)
    lam = tivita_wavelengths()
    z = (lam-750)/250
    def bump(center, width):
        return np.exp(-.5*((lam-center)/width)**2)
    # Dimensionless effective optical densities for simulated skin.
    basis = np.array([np.ones(100), (500/lam)**2.7,
        .64*bump(505,34)+.83*bump(542,10)+1.04*bump(577,10)+.13*bump(900,115),
        .73*bump(505,30)+1.03*bump(555,21)+.21*bump(650,55)+.26*bump(758,17)+.08*bump(910,98),
        .085*bump(740,17)+.13*bump(838,28)+.73*bump(972,31)]).T
    tissue = np.exp(-p@basis.T)
    # Wavelength-dependent line spread with subpixel scan wobble
    t = np.arange(w)[:,None]
    shift = color*z[None]*np.cos(.19*t+phase[3]) + .34*np.sin(.43*t+phase[4])
    sigma = blur*(1+.14*np.cos(.21*t+phase[4])+.08*z[None])
    offsets = np.arange(-2,3)
    psf = np.exp(-.5*((offsets[None,:,None]-shift[:,None])/sigma[:,None])**2)
    psf /= psf.sum(1, keepdims=True)
    mixed = sum(tissue[:, (np.arange(w)+j).clip(0,w-1)]*psf[:,j+2] for j in offsets)
    modes = np.stack([np.ones(100),z,np.cos(4*z),bump(555,29)-bump(758,36),bump(963,42)],axis=1)
    a = amp*(.57*np.sin(t*rng.uniform(.08,.44,5)+phase[:5])+
             .23*np.cos(t*rng.uniform(.4,.9,5)+phase[1:])+.12*rng.normal(size=(w,5)))
    a[w//2:] += amp*.28*rng.choice([-1,1],size=5)
    gain = np.exp(a@modes.T)
    witness = gain*np.exp(ref*rng.standard_normal((3,w,100)))
    bad = rng.random(witness.shape)<spikes*2
    witness[bad] *= np.exp(rng.normal(0,.26,bad.sum()))
    dark = rng.uniform(14,24,(h,100))
    white = (785+122*np.cos(2.8*z))*(1+.043*field(6)[...,None]+.022*rng.normal(size=tissue.shape))
    white = white.clip(490,990).astype('f')
    sd = noise*(1+.31*z**2)
    raw = dark[:,None]+white*gain*mixed+sd*rng.normal(size=tissue.shape)
    bad = rng.random(raw.shape)<spikes
    raw[bad] += rng.normal(0,128,bad.sum())
    for j in range(5):
        c = rng.integers(0,w-7)
        b = rng.choice([7,13,48,86,91])
        raw[:,c:c+7,b:b+gap] = 1023
    raw = np.rint(raw).clip(0,1023)
    def write(name, data, dtype):
        with (d/name).open("wb") as f:
            np.asarray(data.shape, dtype=">i4").tofile(f)
            data.astype(dtype).tofile(f)
    for filename, img in (("scan.dat",raw),("white.dat",white)):
        write(filename,img[::-1].swapaxes(0,1),">f4")
    write("dark.dpic",dark,">f8")
    np.savez(d/"optics.npz",basis=basis, psf=psf, modes=modes, witness=witness,
             sd=sd, ref=np.array(ref), mask=mask)
    return gain, p, basis, mask
