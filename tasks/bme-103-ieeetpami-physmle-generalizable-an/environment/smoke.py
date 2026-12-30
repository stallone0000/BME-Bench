import numpy as np
import camera


def fixture():
    frames = np.arange(900)
    raw = np.zeros((25, frames.size, 6))
    raw[:, :, :3] = np.cos(2*np.pi*frames[:, None]/24)*[.003, .008, .004]
    sensitivity = np.random.default_rng(8).uniform(.65, 1.35, (25, 3))
    raw[:, :, :3] *= sensitivity[:, None, :]
    query = np.zeros_like(raw)
    position = np.indices((5, 5)).reshape(2, -1).T / 2. - 1
    return (raw, query, sensitivity, position, np.array([1.4, .6]),
            np.arange(300, 601, 60))


if __name__ == '__main__':
    args = fixture()
    rgb, peaks, hr, rr, sat = camera.run(*args)
    for value, shape in zip((rgb, peaks, hr, rr, sat),
                            ((3, 900), (len(peaks),), (6,), (6,), (6,))):
        assert value.shape == shape and value.dtype == np.float64
        assert np.isfinite(value).all()
    print("Interface OK")
