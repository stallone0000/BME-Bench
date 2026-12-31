"""Fixed acquisition and registration boundary."""
import numpy as np
from scipy.signal import find_peaks
from .preprocessing import apply_bandpass_filter
from .detection import extract_waveforms
from .alignment import simulate_drift
from . import _core, registration


def bandpass(raw):
    result = np.empty(raw.shape, np.float32)
    apply_bandpass_filter(raw_data=np.ascontiguousarray(np.pad(raw, ((16,16),(0,0)))),
                          filtered_data=result, narrow=2, wide=4, detection_polarity=-1)
    return result


def translate(waves, sites, delta):
    return simulate_drift(waves.reshape(-1, len(sites)), probe_geometry=sites,
                          step=-float(delta)).reshape(waves.shape)


def sort_epoch(raw, reference, sites):
    x = bandpass(raw)
    waves = np.stack([bandpass(w) for w in reference])
    level = -x.min(axis=1)
    candidates = find_peaks(level)[0]
    blocked = np.zeros(len(x), bool)
    selected = []
    for t in candidates[np.argsort(-level[candidates],kind='stable')]:
        if not blocked[t]:
            selected.append(t)
            blocked[max(t-15,0):t+16] = True
    p = np.sort(np.asarray(selected, dtype=np.intp))
    p = p[(p >= 20) & (p < len(x)-20)]
    p = np.sort(p[np.argsort(-level[p], kind='stable')[:240]])
    data = x.reshape(-1,20,len(sites)).transpose(0,2,1).copy()
    snippets = extract_waveforms(data, spike_positions=p,
                                 channels=np.arange(len(sites))).reshape(len(p),len(sites),40)
    delta = float(registration.register(x.copy(), waves.copy(), sites.copy(), p,
                                        snippets.transpose(0,2,1).copy()))
    if not -30 <= delta <= 30:
        raise ValueError("displacement outside physical range")
    aligned = translate(waves, sites, delta)
    events = _core.detect_and_cluster_spikes(x, aligned, sites)
    validate(events, len(x), len(waves))
    return delta, events


def validate(events, length, units):
    if type(events) is not np.ndarray or events.dtype != np.float64 or events.ndim != 2 or events.shape[1] != 3:
        raise ValueError("expected float64 event matrix")
    if len(events) > units * ((length-81)//30+1) or not np.isfinite(events).all():
        raise ValueError("invalid event count or numeric values")
    t, u, a = events.T
    if not ((t == np.floor(t)) & (t >= 40) & (t < length-40) &
            (u == np.floor(u)) & (u >= 0) & (u < units) & (a >= .2) & (a <= 2)).all():
        raise ValueError("event outside physical range")
    if len(t) and (np.any(np.diff(t)<0) or np.any((np.diff(t)==0)&(np.diff(u)<=0))):
        raise ValueError("events must be strictly ordered by (sample, unit)")
    if any(np.any(np.diff(t[u==j])<30) for j in range(units)):
        raise ValueError("refractory violation")
