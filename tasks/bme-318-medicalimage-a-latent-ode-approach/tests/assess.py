import numpy as np
import torch
from modules import decode, N, A, R
from cohort import FACES, GRID, volume, valid
from measures import reconstruction_metric_sums, _polyline_length_bvtc


def metrics(case, clean, clock, z, pred_clock):
    x = decode(case['ed'], case['fields'], case['bank'], z, GRID)
    ok = (np.isfinite(x).all() and valid(x) and
          np.max(abs(pred_clock)) <= .15 and np.max(abs(pred_clock.mean(0))) < 1e-6)
    def layout(a):
        return np.ascontiguousarray(a.transpose(1, 2, 0, 3))
    sums = reconstruction_metric_sums(torch.from_numpy(layout(x)),
                                      torch.from_numpy(layout(clean)),
                                      torch.from_numpy(FACES))
    errs = [sums[s+'_sum']/sums[s+'_count'] for s in ('euclid', 'normal', 'accel')]
    errs.append(np.abs(volume(x)-volume(clean)).mean())
    def strain(a):
        path = np.r_[N, np.arange(R)*A, N+1]
        length = _polyline_length_bvtc(layout(a), path).astype(float)
        return 100*(length/length[:, :1]-1)
    errs.append(np.abs(strain(x)-strain(clean)).mean())
    delta = pred_clock-clock
    errs.append(1000*np.abs(delta[:, :1]+delta[:, 1:]*np.sin(GRID*2*np.pi)).mean())
    return np.array(errs), bool(ok)
