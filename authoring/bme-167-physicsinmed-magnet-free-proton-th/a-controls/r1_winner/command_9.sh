python3 - <<'PY'
from pathlib import Path
implementations = {
'TimeCalculation/SVB.py': """        return [
            Point(x=x, y=y, z=depth, t=trigger + delay, section=slot)
            for slot, (x, y) in enumerate(case['couch'])
            for trigger in case['gates'][slot]
            for depth, delay in zip(case['ranges'][slot], case['delay'][slot])
        ]
""",
'Simulations/SimuPT.py': """        x, y, z = np.asarray(case['vox']).T
        ix, iy = (x + 40) // 2, (y + 30) // 2
        mobile = z >= 35

        rsp = np.interp(case['hu'] + 1000., self.HU_to_RSP[:, 0],
                        self.HU_to_RSP[:, 1])
        fixed = rsp.copy()
        fixed[:, :, 35:] = 0.
        fixed.cumsum(axis=2, out=fixed)
        rsp[:, :, :35] = 0.
        rsp.cumsum(axis=2, out=rsp)

        # The mobile part of a moving material ray retains its rest x.
        mobile_depth = rsp[ix, iy, z]
        mobile_volume = (rsp[ix, iy, z + 1] - rsp[ix, iy, z - 1]) * .5
        ix0 = np.maximum(ix - 1, 0)
        del ix0

        starts = np.array([point.t for point in points])
        slots = np.array([point.sections for point in points])
        axes_x = np.array([point.x for point in points])
        axes_y = np.array([point.y for point in points])
        offsets = 194. - np.array([point.z for point in points])
        traces = case['traces']
        clock = case['clock']
        beams = np.zeros((len(traces), len(points), len(x)))

        for fraction, coefficient in ((0., 1/6), (.5, 4/6), (1., 1/6)):
            times = starts + fraction * case['dwell'][slots]
            right = np.searchsorted(clock, times, side='right').clip(1, len(clock) - 1)
            left = right - 1
            alpha = (times - clock[left]) / (clock[right] - clock[left])
            shifts = (1. - alpha) * traces[:, slots, left] + alpha * traces[:, slots, right]
            for scenario, shift in enumerate(shifts):
                world_x = x + shift[:, None] * mobile
                ray_x = ((world_x + 40.) * .5).clip(0., 40.)
                lo = ray_x.astype(np.intp)
                hi = np.minimum(lo + 1, 40)
                blend = ray_x - lo
                depth = (1. - blend) * fixed[lo, iy, z] + blend * fixed[hi, iy, z]
                fixed_volume_lo = fixed[lo, iy, z + 1] - fixed[lo, iy, z - 1]
                fixed_volume_hi = fixed[hi, iy, z + 1] - fixed[hi, iy, z - 1]
                volume = ((1. - blend) * fixed_volume_lo + blend * fixed_volume_hi) * .5

                self.mesh_x_mm_wed = world_x
                self.mesh_y_mm_wed = y
                self.mesh_z_mm_wed = depth + mobile_depth
                dose = self.generate_beam(axes_x[:, None], axes_y[:, None],
                                          offsets[:, None], 2000.)
                beams[scenario] += coefficient * (volume + mobile_volume) * dose

        return beams
"""
}
for name, body in implementations.items():
    path = Path(name)
    original = path.read_bytes()
    tail = b'        raise NotImplementedError\n'
    assert original.endswith(tail)
    path.write_bytes(original[:-len(tail)] + body.replace(
        '        ix0 = np.maximum(ix - 1, 0)\n        del ix0\n', '').encode())
PY
