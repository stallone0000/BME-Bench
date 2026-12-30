"""Interface check only."""
import numpy as np
import sensor
import model
import post_process

fs = 10
n = 60 * fs
rng = np.random.default_rng(31)
video = rng.integers(1490, 1510, (n,16,40), dtype=np.uint16)
imu = rng.normal(size=(n,3))
args = sensor.acquire(video, imu)
try:
    delta = model.forward(*args, imu, fs)
    assert delta.shape == (n,) and np.isfinite(delta).all() and delta[-1] == 0
    bpm = post_process.track(sensor.integrate(delta, fs), fs)
    assert bpm.shape == (27,) and np.all((bpm >= 40) & (bpm <= 170))
    print("Interface OK")
except NotImplementedError:
    print("Sensor OK. Reconstruction or tracking still pending.")
