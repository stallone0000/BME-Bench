    @staticmethod
    def align(p, w, d):
        import numpy as np
        n = len(d)
        time = np.arange(n)
        clock = time[1:-1]-d[1:-1]
        order = np.argsort(clock)
        u = np.array([np.interp(time, clock[order], band[1:-1][order], left=0., right=0.)
                      for band in w])
        size = 1 << (n + p['h'].shape[1] - 2).bit_length()
        h = np.fft.rfft(p['h'], size)
        power = abs(h)**2
        bend = (2*np.sin(np.pi*np.fft.rfftfreq(size)))**4
        penalty = power.max(axis=1, keepdims=True)*(.0003 + .004*bend)
        filt = h.conj()/np.maximum(power+penalty, 1e-24)
        return np.fft.irfft(filt*np.fft.rfft(u, size), size)[:, :n].clip(0., 1.3)
