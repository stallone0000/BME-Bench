from pathlib import Path
root=Path(__file__).resolve().parents[1]
tests=root.parents[1]/'tasks'/root.name/'tests'
p=tests/'phantom_gen.py'
s=p.read_text()
s=s.replace('def generate_phantom', '''# Additional curved long-axis profiles. Vary the direction of the bow
# independently of the in-plane cardiac motion and the linear tilt.
for base, name, bow in [
    (0, "R13_bowed_normal", 5.8),
    (4, "R14_bowed_cyclic", 6.2),
    (6, "R15_bowed_hypertrophy", 5.5),
    (8, "R16_bowed_hyperdynamic", 6.0),
]:
    REGIMES.append(dict(REGIMES[base], name=name, bow=bow, cx_shift=3.0))


def generate_phantom''').replace('    r_endo_mid = cfg', '''    if "bow" in cfg:
        theta = rng.uniform(0, 2 * np.pi)
        radius = cfg["bow"] * rng.uniform(0.94, 1.06)
        curv_x2, curv_y2 = radius * np.cos(theta), radius * np.sin(theta)

    r_endo_mid = cfg''')
p.write_text(s)
p=tests/'grade.py'
s=p.read_text().replace('== 12','== len(phantom_gen.REGIMES)').replace('all 24 exams','all exams').replace('(11, 0)','(len(phantom_gen.REGIMES) - 1, 0)')
p.write_text(s)
