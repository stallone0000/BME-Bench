"""Private regression for optical unit changes, including low absolute magnitudes."""
import numpy as np
from hidden_workload import generate_admission_bundle
from waveforms import PPGRecording, phase_lock
from beat_overlay import detect

tone = np.cos(2 * np.pi * 1.5 * np.arange(3000) / 100)
np.testing.assert_allclose(phase_lock(tone * 1e-7), phase_lock(tone), atol=1e-9)
worst = 0.
count = 0
for regime in (3, 7, 8, 9):
    windows = generate_admission_bundle(regime, 30)[-1]
    for samples, _ in list(windows.values())[:4]:
        expected = PPGRecording(samples).recover()
        for scale in (1e-8, 1e-5, 1e5, 1e9):
            data = samples.copy()
            data[:, 0] *= scale
            data.flags.writeable = False
            signal = PPGRecording(data).recover()
            np.testing.assert_allclose(signal, expected, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(detect(signal), detect(expected))
            worst = max(worst, np.max(np.abs(signal - expected)))
            count += 1
print(f'{count} rescalings, identical landmarks, max absolute difference {worst:.10g}')
