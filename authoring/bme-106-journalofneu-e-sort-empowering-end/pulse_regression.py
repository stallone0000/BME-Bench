"""Run inside the installed oracle workspace with PYTHONPATH=/workspace."""
import numpy as np
from model import suppress_common

t = np.arange(96)[:, None]
noise = np.random.default_rng(8).normal(0, 7, (128, 96, 16)).astype('f')
def pulse(at):
    return np.exp(-0.5*((t-at)/2)**2)

positive = 95*pulse(22)*np.linspace(.8, 1.2, 16)
negative = -76*pulse(72)*np.linspace(1.2, .8, 16)
local = -95*pulse(49)*np.exp(-.5*((np.arange(16)-7)/1.5)**2)
clips = np.array([positive, negative, positive+negative, local, positive+local,
                  positive-95*pulse(30)*np.linspace(.8,1.2,16)], dtype='f')
clips.flags.writeable = False
out = suppress_common(clips, noise)
np.testing.assert_allclose(out[:3], 0, atol=1e-4)
# The finite regression window leaves a small tail on the second lobe.
assert np.linalg.norm(out[5]) < .001 * np.linalg.norm(clips[5])
np.testing.assert_allclose(out[3:5], np.broadcast_to(local, (2,96,16)), atol=1e-4)
print('Pulse regression passed')
