def encode(beats):
    x = beats.mean(axis=1)
    # The primary force is better localized by the fiducial than by
    # the area of the whole complex when late forces are discordant.
    v = x[:, [0, 5], 58:63].mean(axis=2)
    v[:, 1] /= np.sqrt(.75)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), .01)
    c, s = v.T
    angle = np.column_stack((c, s, c*c-s*s, 2*c*s,
                             np.tanh(8*c), np.tanh(4*(c + np.sqrt(3)*s))))

    # Normalize both signs by the same precordial QRS envelope. Keep
    # polarity and magnitude separately to distinguish both broad patterns.
    chest = x[:, 6:]
    peak = np.maximum(.2, np.abs(chest[:, :, 42:81]).max(axis=(1, 2)))
    contrast = chest[:, :2].mean(1) - chest[:, -2:].mean(1)
    forces = contrast[:, 60:80] / peak[:, None]
    conduction = np.column_stack((forces, np.abs(forces)))
    return np.clip(angle, -10., 10.), np.clip(conduction, -10., 10.)
