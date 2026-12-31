from pathlib import Path
p=Path("workloads.py")
s=p.read_text()
s='''"""Rotating contact vibration under intermittent wrist tremor."""
import math
import numpy as np


def regime(name, **changes):
    settings = dict(name=name, family=name.split("_", 1)[1],
                    f0=(4.65, 5.95), amp=(.38, .96), n_bouts=(2, 3),
                    ramp=(.34, .86), df_max=.54, ang_max_deg=13, ellip=.10,
                    vol_scale=1.12, tilt_scale=1., vib_amp=(.62, 1.10),
                    vib_overtone=(.27, .43), outages=2, sweep=.75,
                    imp_n=(4, 9), imp_amp=(.55, 2.35), ring_n=(2, 5),
                    ring_amp=(.55, 1.45), drift=.12, noise=(.052, .094))
    settings.update(changes)
    return settings


REGIME_SPECS = [
    regime("R1_regrip", sweep=1.15, vib_amp=(.81, 1.22)),
    regime("R2_interruption", outages=5, vib_overtone=(.23, .36), amp=(.32, .74)),
    regime("R3_contact", imp_n=(10, 17), ring_n=(6, 10), vol_scale=1.48),
    regime("R4_combined", sweep=1., outages=4, ang_max_deg=19, ellip=.16,
           imp_n=(6, 12), df_max=.75, amp=(.34, 1.10), ramp=(.22, .62)),
]


def contact_axis(t, rng, u, a, b, azimuth, sweep):
    # Two reorientations during load transfer plus slow, continuous wrist roll.
    az = azimuth + sweep * np.sin(2*np.pi*rng.uniform(.085,.18)*t + rng.uniform(0,6.28))
    polar = rng.uniform(1.04, 1.9) + .32*np.sin(2*np.pi*rng.uniform(.1,.22)*t)
    for start in (rng.uniform(4,9), rng.uniform(12,17)):
        step = .5 + .5*np.tanh((t-start)/rng.uniform(.09,.32))
        az += step * rng.choice([-1,1]) * rng.uniform(.68,1.45)
        polar += step * rng.uniform(-.55,.55)
    polar = np.clip(polar,.74,np.pi-.74)
    lateral = np.cos(az[:,None])*a + np.sin(az[:,None])*b
    return np.cos(polar[:,None])*u + np.sin(polar[:,None])*lateral


'''+s[s.index('def _rand_unit'):]
s=s[:s.index('    if spec["f0"]')]+'''    f0 = rng.uniform(*spec["f0"])
    az0 = rng.uniform(-np.pi, np.pi)
'''+s[s.index('    e1 ='):]
s=s[:s.index('    Q_vib')]+s[s.index('    Q_vol'):]
s=s.replace('        f_inst = np.clip(f_inst, max(3.40, f0 - 0.59), min(6.85, f0 + 0.59))','''        # Load-induced shift, independent of the contact reorientations.
        f_inst += rng.uniform(-.38,.38)*np.tanh((t-rng.uniform(6,15))/.42)
        f_inst = np.clip(f_inst, f0-.82, f0+.82)''')
s=s[:s.index('        v_dir = v_dirs')]+'''        v_dir = contact_axis(t, rng, u0, e1, e2, az0 + 2*np.pi*s/3, spec["sweep"])
        A_vib = rng.uniform(*spec["vib_amp"])
        sweep = rng.choice([-1,1]) * rng.uniform(.52,1.18)
        f_vib_t = np.clip(f0 + sweep*(t/10.5-1)
                          + .32*np.sin(2*np.pi*rng.uniform(.08,.24)*t), 4.12,6.95)
'''+s[s.index('        psi_vib'):]
s=s[:s.index('        am_base')]+'''        am_env = A_vib * (.69 + .31*np.sin(phi_rep + rng.uniform(0,2*np.pi)))
        rho = np.full(N, rng.uniform(*spec["vib_overtone"]))
        for _ in range(spec["outages"]):
            dt = (t-rng.uniform(.5,20.5))/rng.uniform(.19,.48)
            rho *= 1 - np.exp(-dt**4)
        ov_phi = rng.uniform(0, 2*np.pi)
        drive = np.cos(psi_vib) + rho*np.cos(2*psi_vib+ov_phi)
        vib = (am_env * drive)[:, None] * v_dir

'''+s[s.index('        # Impulsive'):]
s=s.replace('REGIME_SPECS[10]', 'REGIME_SPECS[-1]')
p.write_text(s)
