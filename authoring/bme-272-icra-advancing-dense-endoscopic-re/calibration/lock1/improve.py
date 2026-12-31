from pathlib import Path
import sys
p=Path('../../tasks')/Path.cwd().name/'solution/tracking.py'
s=Path('calibration/grad/tracking.py').read_text()
s=s.replace('(.78, 4)', '(.78, 4), (.55, 3)')
s=s.replace('    for _ in range(count):','''    # Use the denoised reference slope for the depth warp in the
    # fine stages. Differentiating noisy stereo introduces a self-bias.
    for _ in range(count):''')
s=s.replace('        J[:6] = A*dx+B*dy','''        if sig < .6:
            # Rotate anchor tangent planes into this camera. n dot P is
            # constant locally, so dz/dx = -z n_x / (fx n dot ray).
            n = normal @ pose[:3, :3].T
            den = np.sum(n*p, axis=1) / p[:, 2]
            slope = -p[:, 2] / np.minimum(den, -.2)
            dx = slope * n[:, 0] / K[0, 0]
            dy = slope * n[:, 1] / K[1, 1]
        J[:6] = A*dx+B*dy''')
s=s.replace('return points, incidence, ref','return points, normal, incidence, ref').replace('points, incidence, ref, tx','points, normal, incidence, ref, tx')
s=s.replace('        wc = inside*clean/', '        wc = inside*clean*'+sys.argv[1]+'/')
p.write_text(s)
