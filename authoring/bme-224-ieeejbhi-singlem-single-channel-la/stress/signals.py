"""Offline single-electrode surrogates on the receiver clock."""
import numpy as np

# delta/theta/alpha/beta/fast, alpha center, tilt, noise, event
PROFILES = [
    (2,3,10,4,1,10,1.2,4,'erd'),
    (3,3,6,8,2,11,.9,5,'rebound'),
    (6,9,4,3,2,9,1.5,5,'theta'),
    (3,4,12,3,1,10.5,1.1,4,'blocking'),
    (9,3,3,5,1,9,1.7,6,'slow'),
    (3,5,7,4,3,12,1.,6,'spindle'),
    (4,3,6,3,2,9,1.3,5,'blink'),
    (3,3,8,4,3,11,.8,5,'muscle'),
    (3,5,5,4,2,10,1.2,6,'contact'),
    (4,6,3,4,2,9,1.,5,'evoked'),
    (3,4,4,5,4,11,.7,6,'drive'),
    (4,4,5,5,2,10,1.1,5,'mixed'),
]


def suite(seed):
    rng = np.random.default_rng(seed)
    rand = rng.uniform
    n = 976
    t = (np.arange(n)-256)/128
    f = np.fft.rfftfreq(n, 1/128)
    passed = (f >= .5) & (f < 50)

    def noise(psd):
        z = np.fft.irfft(np.fft.rfft(rng.normal(size=n))*np.sqrt(psd)*passed)
        return z/z.std()

    def burst(c, width):
        return np.exp(-.5*((t-c)/width)**2)

    def osc(hz, spread=.5):
        inst = hz + spread*noise(np.exp(-f**2/3))
        return np.sin(rand(0,2*np.pi)+np.cumsum(inst)*np.pi/64)

    def record(p):
        d,h,a,b,g,mu,slope,level,event = p
        c = rand(1.1,2.5)
        env = burst(c,rand(.36,.64))
        x = level*noise(np.maximum(.8,f)**-slope)
        x += d*osc(rand(1.3,3),.3)+h*osc(rand(4.5,7))*(1+env*(event=='theta'))
        x += a*osc(mu+rand(-.55,.55),.4)*(1+rand(.15,.5)*osc(.8,.12)
                                           -.85*env*(event in ('erd','blocking','mixed')))
        x += b*osc(rand(16,24),1.4)*(.7+env*(event in ('rebound','mixed')))
        x += g*noise(burst_spectrum)*(0.45+env)
        if event == 'slow':
            x += 18*osc(.9,.18)*env
        elif event == 'spindle':
            x += 17*osc(13.8,.5)*env
        elif event == 'blink':
            x += 52*burst(c,.085)-14*burst(c+.19,.12)
        elif event == 'muscle':
            x += 14*noise((f>23).astype(float))*burst(c,.21)
        elif event == 'contact':
            x += 40*(t>c)*np.exp(np.minimum(0,(c-t)/.19))
        elif event == 'evoked':
            for k in range(4):
                u = c-1+k*.65+rand(-.05,.05)
                x += 19*burst(u,.053)-13*burst(u-.115,.036)
        elif event == 'drive':
            x += env*(9*osc(15,.1)+5*osc(30,.2)+3*osc(45,.3))
        elif event == 'mixed':
            x += 11*burst(c-.4,.09)*noise((f>19).astype(float))
        x = np.fft.irfft(np.fft.rfft(x)*passed)[256:-256]
        return x*min(rand(8,12)/np.sqrt(np.mean(x*x)),75/abs(x).max())

    burst_spectrum = np.exp(-((f-36)/10)**2)
    return np.array([record(p) for p in PROFILES for _ in range(16)],dtype=np.float32)
