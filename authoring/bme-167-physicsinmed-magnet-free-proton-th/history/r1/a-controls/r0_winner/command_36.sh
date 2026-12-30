python3 - <<'PY'
from pathlib import Path
sources = {
'TimeCalculation/SVB.py': '''        starts = case["gates"][:, :, None] + case["delay"][:, None, :]
        return [
            Point(x=x, y=y, z=depth, t=starts[slot, gate, energy], section=slot)
            for slot, (x, y) in enumerate(case["couch"])
            for gate in range(starts.shape[1])
            for energy, depth in enumerate(case["ranges"][slot])
        ]
''',
'Simulations/SimuPT.py': '''        rsp = np.interp(
            np.asarray(case["hu"], dtype=np.float64) + 1000,
            self.HU_to_RSP[:, 0],
            self.HU_to_RSP[:, 1],
        )
        x, y, z = case["vox"].T
        ix = (x + 40) // 2
        iy = (y + 30) // 2
        mobile = z >= 35

        # Split each ray into the layers before and after the interface.
        fixed_depth = rsp[:, :, :35].cumsum(axis=2)
        mobile_depth = rsp[:, :, 35:].cumsum(axis=2)
        fixed_depth = fixed_depth[:, iy, np.minimum(z, 34)]
        moving_depth = np.zeros(len(z))
        moving_depth[mobile] = mobile_depth[ix[mobile], iy[mobile], z[mobile] - 35]

        # The centered derivative of inclusive depth averages these two layers.
        layer_factor = (rsp[:, iy, z] + rsp[:, iy, z + 1]) * 0.5
        moving_factor = layer_factor[ix, np.arange(len(z))]

        entries = np.arange(len(z))
        fractions = np.array([1, 4, 1], dtype=np.float64) / 6
        traces = case["traces"]
        columns = np.empty((len(traces), len(points), len(z)))
        per_slot = case["gates"].shape[1] * case["ranges"].shape[1]
        for slot, duration in enumerate(case["dwell"]):
            first = slot * per_slot
            end = first + per_slot
            axis_x, axis_y, depth, start = np.array(
                [(p.x, p.y, p.z, p.t) for p in points[first:end]], dtype=np.float64
            ).T
            times = start[:, None] + duration * np.array([0., 0.5, 1.])
            for scenario, trace in enumerate(traces[:, slot]):
                displacement = np.interp(times, case["clock"], trace)
                world_x = x + displacement[..., None] * mobile
                grid_x = np.clip((world_x + 40) * 0.5, 0, 40)
                left = grid_x.astype(np.intp)
                right = np.minimum(left + 1, 40)
                fraction = grid_x - left
                depth_left = fixed_depth[left, entries]
                depth_right = fixed_depth[right, entries]
                volume_left = layer_factor[left, entries]
                volume_right = layer_factor[right, entries]

                self.mesh_x_mm_wed = world_x
                self.mesh_y_mm_wed = y
                self.mesh_z_mm_wed = (
                    depth_left + fraction * (depth_right - depth_left) + moving_depth
                )
                volume = np.where(
                    mobile, moving_factor, volume_left + fraction * (volume_right - volume_left)
                )
                pulse = self.generate_beam(
                    axis_x[:, None, None], axis_y[:, None, None],
                    194 - depth[:, None, None], 2000,
                )
                columns[scenario, first:end] = np.sum(
                    pulse * volume * fractions[:, None], axis=1
                )
        return columns
''',
}
for name, body in sources.items():
    path = Path(name)
    before, suffix = path.read_bytes().rsplit(b'        raise NotImplementedError', 1)
    assert not suffix.strip()
    path.write_bytes(before + body.encode())
PY