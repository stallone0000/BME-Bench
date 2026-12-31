"""Interface check for the first two passive samples only."""
import numpy as np
from exo_policy import Controller, ExoPolicy

ctl, actor = Controller(), ExoPolicy()
for k in range(2):
    z = np.array([.2 + .02*k,.17 - .02*k,1.,-1.])
    f = dict(k=k, enc=z.copy(), optic=z.copy(), u=np.zeros(2),
             limit=0, d=2, g=.6, imu=z.copy(), emg=np.full(2,.55))
    obs = np.asarray(ctl.estimate(f), dtype=float)
    assert obs.shape == (4,) and np.isfinite(obs).all()
    cmd = np.asarray(ctl.drive(f, obs.copy(), actor.step(*obs).astype(float)), dtype=float)
    assert cmd.shape == (2,) and np.isfinite(cmd).all()
print("Passive interface OK")
