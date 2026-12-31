"""Measure optical difficulty before running any estimator."""
import json
import numpy as np
import phantom


def ideal_noise(camera):
    # The unit-gain, exact-null, minimum-variance projection in a
    # known, static camera. No exposure, oracle or score is used.
    a = camera['a'] / camera['sigma']
    q = np.linalg.qr(camera['U'] / camera['sigma'][:, None])[0]
    return 1. / np.linalg.norm(a - q @ (q.T @ a))


if __name__ == '__main__':
    targets = []
    generate = phantom.gen_setup
    def record(*args, **kwargs):
        camera = generate(*args, **kwargs)
        targets.append(ideal_noise(camera))
        return camera
    phantom.gen_setup = record
    for index, spec in enumerate(phantom.REGIME_SPECS):
        rng = np.random.default_rng(741900 + index * 1009)
        for _ in range(phantom.N_STREAMS_PER_REGIME):
            phantom.generate_stream(rng, spec)
    print(json.dumps(targets))
