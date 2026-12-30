"""Deterministic binocular reflectance and inertial test rig."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

# fs, rate at rest, excursion, cadence, inertial gain, pulse contrast,
# shot/read floor, tilt, blink rate factor, light modulation, mount creep
SETTINGS = [
    (30, 56,  9, .96, .6, .78,  8,  .10, 1.8, .009, .16),
    (10, 81,-17, 1.8, .8, .94, 12, -.38, 1.1, .003, .25),
    (30, 93, 24, 1.7, 1.3, .98, 10, .34, 1.3, .006, .3),
    (30,117, 38, 2.3, 1.6, 1.12, 11,-.17, .7, .003, .26),
    (10,126,-35, 1.7, 1.2, .89, 9, .23, 1.2, .005, .4),
    (30, 84, 10, 1.0, .95, .61, 13,-.29, 1.6, .004, .14),
    (10, 71, 33, 1.3, 1.4, 1.16, 8, .0, 1.7, .011, .25),
    (30,104,-42, 1.5, 1.6, 1.0,  8, .43, .9, .007, .48),
    (30, 70, 32, 2.5, 1.1, .87, 11,-.46, 2., .012, .25),
    (10,143, 12, 2.6, 1.2, 1.05, 11,.31, 1., .004, .21),
    (10, 59, -7, 1.1, .73, .85, 11,-.27, 2.2,.006, .34),
    (30, 95, 41, 1.9, 1.8, 1.1, 10, .19, 1.5, .008, .35),
]


def record(index, repeat):
    fs, base, step, stride, gain, contrast, noise, tilt, blink, ripple, creep = SETTINGS[index]
    rng = np.random.default_rng(714821 + index * 8311 + repeat * 429)
    n = 60 * fs
    t = np.arange(n) / fs
    tau = 2 * np.pi
    def random_curve(seconds):
        raw = gaussian_filter1d(rng.normal(size=n), seconds*fs)
        return (raw - raw.mean()) / raw.std()
    def phase(freq):
        return rng.uniform(0, tau) + tau / fs * np.r_[0., np.cumsum(freq[:-1])]
    resp = phase(.27 + .033 * random_curve(4))
    ramp = .5 * (np.tanh((t-rng.uniform(10,21))/rng.uniform(3,7))
                 - np.tanh((t-rng.uniform(39,51))/rng.uniform(4,9)))
    hr = np.clip(base + rng.uniform(-4,4) + step*ramp + 3.7*random_curve(2.1)
                 + 2.1*np.sin(resp) + 1.3*random_curve(.64), 44, 164)
    p = phase(hr/60)
    wave = (np.cos(p) + rng.uniform(.17,.32)*np.cos(2*p+.8)
            + .09*np.cos(3*p+1.2)) * (1+.13*np.cos(resp+.4)+.06*random_curve(5))

    cadence = phase(stride + .115*random_curve(3))
    activity = np.clip(.76 + .26*random_curve(3.1), .2, 1.4)
    # Footfalls, smooth translation and isolated head turns.
    acc = []
    for j in range(3):
        a = (.72*np.sin(cadence+2*j) + .31*np.cos(2*cadence+j)
             + .48*random_curve(.06) + .25*random_curve(.47))*activity
        for center in rng.uniform(1,59,7):
            a += rng.normal(0,1.6)*np.exp(-((t-center)/.14)**2)
        acc.append(gain*a)
    acc = np.stack(acc, axis=1)
    imu = acc + rng.normal(0,.026,acc.shape) + [0,0,9.81]
    lag = rng.uniform(.018,.105)
    shear = np.stack([np.interp(t-lag, t, v) for v in acc.T], axis=1)
    # Hysteresis, secondary mount response and pressure drift.
    smear = rng.uniform(.06,.35)
    shear = (1-smear)*shear + smear*gaussian_filter1d(shear,.08*fs,axis=0)
    slip = 1 + creep*np.tanh((t-rng.uniform(18,45))/rng.uniform(.62,3.5))
    slip += .06*random_curve(5.5)
    coupling = rng.normal(size=3)
    coupling /= np.linalg.norm(coupling)
    shift = shear @ coupling * slip
    lighting = (1 + .018*random_curve(2) + ripple*np.sin(phase(1.45+.35*random_curve(5)))
                + .005*random_curve(.15))
    shut = np.zeros(n)
    for b in rng.uniform(.2,59.8,int(15*blink)):
        shut = np.maximum(shut, np.exp(-((t-b)/rng.uniform(.06,.13))**2))
    gaze = np.tanh(random_curve(.22))
    y,x = np.mgrid[-1:1:16j,-1:1:20j]
    def col(z):
        return z[:,None,None]
    eyes = []
    for side in [-1,1]:
        v = y - tilt*x - rng.uniform(-.36,.36)
        dx = x[None] - col(.23*gaze + .04*shear[:,0])
        dy = v[None] - col(.10*np.tanh(random_curve(.26)) + .03*shear[:,1])
        aperture = ((dx/.71)**2 + (dy/.43)**2)
        lid = np.clip(3*(1-aperture),0,1)*(1-col(shut))
        iris = np.exp(-3*(dx**2+dy**2)/.23**2)
        diffuse = rng.uniform(1640,2440)*(1+.12*y+.06*x*side-.13*x**2+rng.normal(0,.025,x.shape))
        sensitivity = (1 + .33*side*x + .20*y + .16*np.sin(4*v))
        perfusion = .0053 * contrast * sensitivity * rng.uniform(.84,1.17)
        shading = (.0068*col(shift) + .005*col(shear[:,0])*x
                   + .004*col(shear[:,1])*v + .002*side*col(shear[:,2])
                   + .0011*col(shift**2))
        pulse = np.interp(t-rng.uniform(-.009,.009),t,wave)
        skin = diffuse*(1 + shading - col(pulse)*perfusion)
        glint = np.exp(-((dx-.16)**2+(dy+.13)**2)/.008)
        reflection = skin*(1-lid) + (2730 - 1830*iris + 2100*glint)*lid
        # Intermittent flare near a lens edge.
        flare = np.exp(-((x-side*.71)**2 + (y-rng.uniform(-.8,.8))**2)/.042)
        reflection += col(np.maximum(0,random_curve(.42)-.6)**2)*230*flare
        reflection[:,:,[0,-1]] = rng.uniform(1580,2170,(16,2))
        light = reflection * col(lighting)
        captured = light + rng.normal(size=light.shape)*noise*np.sqrt(.3+light/2800)
        eyes.append(np.clip(np.rint(captured),0,4095).astype(np.uint16))
    video = np.concatenate(eyes,axis=2)
    ref = sosfiltfilt(butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos'),wave)
    rate = np.array([hr[(k-2)*fs:(k+2)*fs].mean() for k in range(4,57,2)])
    return video, imu, fs, ref, rate
