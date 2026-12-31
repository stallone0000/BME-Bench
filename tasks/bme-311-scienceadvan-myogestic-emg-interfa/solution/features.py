def _geometry():
    x = np.eye(32).reshape(2,16,32)
    blur = (.5*x + x[::-1] + np.roll(x,1,1) + np.roll(x,-1,1))/4
    return np.linalg.inv(blur.reshape(32,32))


_unmix = _geometry()


def describe(emg, envelope):
    # Separate the physical electrodes before evaluating contact quality.
    z = np.diff(_unmix@emg[:, -72:], axis=1)
    return (z@z.T/71).ravel()
