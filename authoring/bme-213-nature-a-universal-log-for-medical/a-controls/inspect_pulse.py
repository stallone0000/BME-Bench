"""Diagnose occasional landmark count and phase errors."""
import numpy as np
import hidden_workload as hw
from audit import Archive
from waveforms import PPGRecording
from beat_overlay import detect
from verify import timing_loss

hw.MASTER_SEED = 103472925
rows = []
for a in range(9):
    for i, (s, y) in enumerate(hw.generate_admission_bundle(8, a)[-1].values()):
        x = PPGRecording(s).recover()
        p, q = detect(x), hw.reference_peaks(y)
        arc = Archive({0:(x,p), 1:(y,q)})
        contour = np.std(arc.window_median_beat(0)-arc.window_median_beat(1))
        trace = (2 - 2 * np.corrcoef(x[150:-150], y[150:-150])[0,1])**.5
        rows.append([contour, trace, timing_loss(p,q), len(p), len(q), a, i])
print(np.array(sorted(rows,reverse=True)[:10]))
print('Mean', np.mean(rows,axis=0))
