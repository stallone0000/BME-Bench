from pathlib import Path
p=Path('tests/generator.py')
s=p.read_text().replace('Blind independent 12-regime','Six-regime streaming').replace('73910000','12837000')
s=s.replace('Y, dx, dy):','Y, dx, dy, yaw):').replace('by (dx, dy)','and rotating each section').replace('Y[i] * ct + dx','Y[i] * np.cos(theta + yaw[i]) + dx[i]').replace('Y[i] * st + dy','Y[i] * np.sin(theta + yaw[i]) + dy[i]')
s=s[:s.index('REGIME_SPECS')] + '''BASE = dict(
    diffuse=(1.7, 3.7), focal=(3.2, 6.4), swell=(1.3, 3.1), posture=(.32, .75),
    mask_gap=(1.0, 2.6), shell_off=.36, thickness=(1.9, 2.5), plastic_range=(.53, .81), plastic_unc=.07,
    ring_rms=(185., 260.), ring_n=(3, 5), streak_n=(2, 4), streak_amp=(190., 335.),
    sigma_range=(.92, 1.18), sigma_var=.05, noise=(88., 110.),
    gain_std=.038, shade_std=29., shift_max=1.85, bone_noise=.105, bone_out=(4, 6), bone_bias=(2.8, 5.2),
    miss_sectors=(1, 2), miss_width=(3, 5), miss_scatter=.03,
    bend=1.35, twist=.043, eccentric=2.6, drift=1.05, focal_narrow=True)
REGIME_SPECS = [
    dict(BASE, name="contact", mask_gap=(.35,1.35), swell=(2.4,4.2), plastic_range=(.61,.86)),
    dict(BASE, name="eccentric", ring_rms=(240.,315.), eccentric=3.4, drift=1.65),
    dict(BASE, name="regression", focal=(5.5,8.3), diffuse=(2.0,4.), miss_width=(4,6)),
    dict(BASE, name="flexion", high_ellipticity=True, bend=1.85, twist=.061, bone_out=(5,7)),
    dict(BASE, name="scatter", streak_n=(4,7), noise=(100.,120.), sigma_range=(1.06,1.32)),
    dict(BASE, name="mixed", mask_gap=(.7,1.85), focal=(4.,7.), drift=1.4, bend=1.6, posture=(.55,1.)),
]
COURSES_PER_HORIZON = 8


''' +s[s.index('def generate_course'):]
s=s[:s.index('    shift_min =')] + '''    # Three axial groups of eight bony features. Pairs can be mistracked together.
    u = 2*z_norm - 1
    indices = np.repeat([0, (Z-1)//2, Z-1], 8)
    alpha = np.arange(24)*np.pi/4 + rng.uniform(-.22,.22,24)
    arm = rng.uniform(17., 29.,24)
    anchors = np.column_stack((arm*np.cos(alpha), arm*np.sin(alpha)+7., 3.*indices))
    bone = np.empty((T,24,2))
    poses = []
    def vector(scale):
        angle = rng.uniform(0,2*np.pi)
        return scale*rng.uniform(.52,1.)*np.array([np.cos(angle),np.sin(angle)])
    for t_idx in range(T):
        xy = rng.uniform(-spec['shift_max'], spec['shift_max'], 2)
        lean = vector(spec['bend'])
        yaw = rng.uniform(-spec['twist'],spec['twist']) + u*rng.uniform(-.026,.026)
        shifts = xy + u[:,None]*lean
        if force_zero_shift:
            shifts[:] = 0
            yaw[:] = 0
        if force_max_shift:
            shifts = [1.85,-1.85] + u[:,None]*[1.8,0.]
            yaw = .061 + .026*u
        poses.append((*shifts.T,yaw))
        x,y = anchors[:,:2].T
        sn,cs = np.sin(yaw[indices]),np.cos(yaw[indices])
        pts = shifts[indices] + np.column_stack(((cs-1)*x-sn*y,sn*x+(cs-1)*y))
        pts += rng.normal(0,spec['bone_noise'],pts.shape)
        n_out = rng.integers(spec['bone_out'][0],spec['bone_out'][1]+1)
        out_idx = rng.choice(24,size=n_out,replace=False)
        pts[out_idx] += vector(rng.uniform(*spec['bone_bias'])) + rng.normal(0,.23,(n_out,2))
        bone[t_idx] = pts

    # Reconstruction axis changes abruptly following recalibration.
    change = rng.integers(1,T)
    axis = vector(spec["eccentric"])
    tilt = vector(spec["drift"])
''' +s[s.index('    offset = np.arange'):]
s=s.replace('shifts[t_idx, 0], shifts[t_idx, 1]', '*poses[t_idx]').replace('        n_rings =','''        if t_idx == change:
            axis, tilt = vector(spec["eccentric"]), vector(spec["drift"])
        center = axis + u[:,None]*tilt + rng.normal(0,.12,2)
        rho = np.hypot(s_abs*np.cos(theta)[None,:,None] - center[:,0,None,None],
                       s_abs*np.sin(theta)[None,:,None] - center[:,1,None,None])
        n_rings =''').replace('np.pi * s_abs / lam','np.pi * rho / lam').replace('        bone=bone,','        bone=bone,\n        anchors=anchors,')
s=s.replace('for all 144 courses','for all 144 courses').replace('range(4):','range(COURSES_PER_HORIZON):').replace('REGIME_SPECS[4], 15','REGIME_SPECS[3], 15').replace('REGIME_SPECS[3], 15, BASE_SEED + 90003','REGIME_SPECS[2], 15, BASE_SEED + 90003').replace('REGIME_SPECS[10]', 'REGIME_SPECS[5]').replace('max shift (±2.5, ±2.5)','maximal flexion')
p.write_text(s)
