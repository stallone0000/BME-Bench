from pathlib import Path
import os
t=Path(os.environ['t'])
p=t/'tests/phantom_sim.py'
s=Path('pilot/phantom_sim.py').read_text().replace('    poses = np.stack([angle2pose(spec.dso_mm, theta) for theta in angles])','''    # Interleave a rigid orthogonal localizer. No simultaneous stereo pairs.
    tag_angles = angles.copy()
    tag_angles[::3] += np.pi / 2
    offsets = actual_mm.copy()
    offsets[::3] = 0
    poses = np.stack([angle2pose(spec.dso_mm, theta) for theta in tag_angles])''').replace('uv -= actual_mm[:, None]', 'uv -= offsets[:, None]')
p.write_text(s)
p=t/'solution/solve.sh'
s=Path("mono-solve.sh").read_text().replace('        uv = (data["tag_uv"]', '''        # The orthogonal localizer has its own centered, rigid panel.
        angle[::3] += np.pi / 2
        offset[::3] = 0.0
        uv = (data["tag_uv"]''')
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('The localizer models a separate feature readout registered to the same source, panel and exposure clock.', '''At each training exposure exactly one localization camera is active. For zero-based view indices $k$ divisible by three (including 0), use the orthogonal arm at angle $\\theta_k+\\pi/2$ with rigid centered panel $(o_u,o_v)=(0,0)$. Otherwise use the primary camera at $\\theta_k$ with its actual displaced panel. Both arms use the same DSO, DSD, pixel pitch, detector dimensions, pose convention and clock. There is no time offset. Missing observations never change this schedule. The primary attenuation measurement and all §4.1 state updates still occur at every exposure, including those with orthogonal localization. Only the primary camera supplies attenuation data.''').replace('on the actual displaced detector.', 'on the active localization detector.').replace('with **actual** offsets in mm as defined in §2.1.', 'with that arm’s offsets in mm as defined above.').replace('The instrumented test phantom also provides noisy single-view feature localizations on the same detector.', 'The instrumented test phantom also provides noisy single-view feature localizations on alternating camera arms.')
p.write_text(s)
p=Path("../../PROVENANCE.md")
s=p.read_text().replace('projects through the same displaced camera','projects through the displaced primary camera or, every third exposure starting with index zero, a centered orthogonal arm')
p.write_text(s)
