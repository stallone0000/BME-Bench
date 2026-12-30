from pathlib import Path
w=Path(__file__).resolve().parent
s=(w/'legacy/reconstruction.py').read_text().replace('def measure',(w/'lines.py').read_text()+'def measure')
s=s.replace('            light = fit(surf[pad], w[:, pad], (y - nuisance)[:, pad], [.006]*6) @ surf.T','''            lamps = fit(surf[pad], w[:, pad], (y - nuisance)[:, pad], [.006]*6)
            light = lamps @ surf.T''')
s=s.replace('    front.state = q[-1]', '''    if e == 1:
        # Under compression the weak pulse is particularly sensitive to
        # extrapolated pad noise. Measure how much of the fitted AC response
        # depends on incoherent light, in physical (uncentered) coordinates.
        lamps[:, 0] -= .43 * (lamps[:, 4] + lamps[:, 5])
        narrow = coherent(lamps, camera, drift, w[:, pad].mean(1))
        narrow[:, 0] += .43 * (narrow[:, 4] + narrow[:, 5])
        change = fit(local, w.T, (light - narrow @ surf.T).T,
                     [.04]*7 + [9., 1.])[:, -1]
        # Soft threshold the correction to preserve genuine broadband changes.
        adjustment = np.sign(change) * np.maximum(np.abs(change) - .075, 0)
        L = np.minimum(B, np.maximum(.01, L + adjustment)) * skin
    front.state = q[-1]''')
Path('solution/reconstruction.py').write_text(s)
