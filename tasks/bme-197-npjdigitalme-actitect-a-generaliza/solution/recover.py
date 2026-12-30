from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt


def deglitch(t, x):
    # Cross-predict each axis from samples on both sides using actual time.
    out = x.copy()
    for j in range(3):
        y = out[:,j]
        for threshold in (.20, .14):
            c = np.arange(2,len(y)-2)
            near = c[:,None] + [-2,-1,1,2]
            offsets = t[near]-t[c,None]
            pred = np.zeros(len(c))
            noise = np.ones(len(c))
            for k in range(4):
                w = 1.
                for l in range(4):
                    if k!=l:
                        w = w*offsets[:,l]/(offsets[:,l]-offsets[:,k])
                pred += y[near[:,k]]*w
                noise += w*w
            badness = np.abs(pred-y[c])/np.sqrt(noise)
            spikes = c[(badness>threshold)&(badness==maximum_filter1d(badness,5))]
            keep = np.ones(len(y),bool)
            keep[spikes] = False
            y[spikes] = CubicSpline(t[keep], y[keep])(t[spikes])
    return out


def smooth(x, width):
    # Three successive boxes, with approximately Gaussian impulse response.
    for _ in range(3):
        x = uniform_filter1d(x, size=width*2+1, axis=0)
    return x


def contact_gain(ref, target, trust, previous):
    # Weighted local projection onto the transmitted vibration. Estimate
    # contact only around quiet, excited ticks. Time-stamp each estimate at
    # its energy centroid so motion near a window edge cannot bias its time.
    ticks = np.arange(len(ref))
    quiet = smooth(trust, 12)
    w = trust * np.minimum(1, (quiet / .44)**4)
    energy = w * np.sum(ref * ref, axis=1)
    power = smooth(energy, 160)
    cross = smooth(w * np.sum(ref * target, axis=1), 160)
    anchors = (quiet > .35) & (power > 1e-5) & (cross > 0)
    if not anchors.any():
        return previous
    centers = smooth(ticks * energy, 160)[anchors] / power[anchors]
    # Interpolate through entire bouts, extending the nearest anchor at
    # each record boundary. There is no fixed prior on contact strength.
    return np.interp(ticks, centers, cross[anchors] / power[anchors])


def cancel(wrist, bed):
    # The 150 ms causal memory includes the current sample and lag 15.
    lags = np.lib.stride_tricks.sliding_window_view(np.pad(bed, (15, 0)), 16)
    gravity = sosfiltfilt(butter(4, .65, fs=100, output='sos'), wrist, axis=0)
    up = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), .4)
    frame = np.column_stack((np.ones(len(wrist)), up))
    design = (lags[:, :, None] * frame[:, None, :]).reshape(len(wrist), -1)

    # Remove slow posture from both sides of the regression. Keep the
    # physical design for subtraction, including its low-frequency response.
    high = butter(3, 1.55, fs=100, btype='highpass', output='sos')
    target = sosfiltfilt(high, wrist, axis=0)
    filtered = np.ascontiguousarray(sosfiltfilt(high, design, axis=0))
    z = filtered[::3].copy()
    reg = .001 * np.eye(z.shape[1])
    trust = gain = np.ones(len(wrist))
    for scale in (.055, .031, .024, .020) + (.018,) * 8:
        h = z * gain[::3, None]
        wt = h.T * trust[::3]
        coeff = np.linalg.solve(wt @ h + reg, wt @ target[::3])
        ref = filtered @ coeff
        residual = target - ref * gain[:, None]
        trust = 1 / (1 + np.sum(residual**2, axis=1) / scale**2)
        gain = contact_gain(ref, target, trust, gain)
        # Resolve scale ambiguity without changing the predicted waveform.
        mean = gain.mean()
        coeff *= mean
        gain = gain / mean
    return wrist - (design @ coeff) * gain[:, None]


def restore(time, calibrated, bed):
    clean = deglitch(time,calibrated)
    ticks = np.arange(len(bed))/100
    wrist = CubicSpline(time,clean)(ticks)
    # Remove the estimated disturbance at the actual observation times.
    # Otherwise the spline must predict the missing bed motion inside gaps.
    vibration = wrist - cancel(wrist, bed)
    observed = clean - CubicSpline(ticks, vibration)(time)
    result = CubicSpline(time, observed)(ticks)
    # A second spline interpolation is not the inverse of sampling. Correct
    # the round-trip residual in the motion band to reduce amplitude bias.
    band = butter(8, 23, fs=100, output='sos')
    result = sosfiltfilt(band, result, axis=0)
    residual = observed - CubicSpline(ticks, result)(time)
    correction = CubicSpline(time, residual)(ticks)
    result += sosfiltfilt(band, correction, axis=0)
    # Preserve ballistic strokes, suppress sensor noise in quiescence.
    drift = smooth(result,13)
    fast = result-drift
    level = smooth(np.sum(fast**2,axis=1),6)
    keep = np.clip((level-.00078)/.0015, 0,1)
    strokes = denoise(fast, 128, True)
    quiet = denoise(fast, 256, False)
    return drift + keep[:, None] * strokes + (1 - keep[:, None]) * quiet


def denoise(fast, width, active):
    # Recover weak coherent oscillations at rest. Estimate background power
    # separately in each frequency bin because interpolation colors ADC noise.
    # Overlapping Hann frames with 75% overlap give constant squared-window sum.
    hop = width//4
    n = len(fast)
    padded = np.pad(fast, ((width,width),(0,0)),mode='reflect')
    window = np.hanning(width+1)[:-1,None]
    frames = np.lib.stride_tricks.sliding_window_view(padded,width,axis=0)[::hop].transpose(0,2,1)
    spec = np.fft.rfft(frames*window,axis=1)
    power = np.sum(np.abs(spec)**2,axis=2)
    # Select a representative set of quiet frames for estimating noise.
    total = power.sum(axis=1)
    quiet = total<=np.quantile(total,.62)
    floor = np.median(power[quiet],axis=0)
    floor = np.minimum(floor, np.median(floor[width//32:width//5])*1.4)
    ratio = floor / (power + 1e-15)
    # Preserve high-SNR bins of broad transients with a gentler roll-off.
    shrink = np.clip(1 - ((1.3 * ratio)**2 if active else 2.3 * ratio), 0, 1)
    out = np.zeros_like(padded)
    recovered = window*np.fft.irfft(spec*shrink[:,:,None],axis=1)
    for i in range(4):
        block = recovered[i::4].reshape(-1,3)
        out[i*hop:i*hop+len(block)] += block/1.5
    return out[width:width+n]
