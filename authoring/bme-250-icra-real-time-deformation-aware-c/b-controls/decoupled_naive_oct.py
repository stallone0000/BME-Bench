"""Control 3: Decoupled naive single-frame tip & outer-slice layer estimator."""
import numpy as np
from geometry import SegmentedCloud


class OctPointCloud(SegmentedCloud):
    def find_needle_tip(self, frame, state):
        pts = self.needle_points
        if len(pts) == 0:
            return 400.0, 400.0
        s2 = pts[pts[:, 0] == 2]
        if len(s2) > 0:
            idx = int(np.argmax(s2[:, 2]))
            return float(np.clip(8.0 * s2[idx, 2], 0.0, 1272.0)), float(np.clip(6.0 * s2[idx, 1], 0.0, 1338.0))
        idx = int(np.argmax(pts[:, 2]))
        return float(np.clip(8.0 * pts[idx, 2], 0.0, 1272.0)), float(np.clip(6.0 * pts[idx, 1], 0.0, 1338.0))

    def inpaint_layers(self, tip, frame, state):
        tx = tip[0]
        c0 = int(np.clip(np.rint(tx / 8.0), 0, 159))
        ilm_map = self.depth_map(2)
        rpe_map = self.depth_map(3)

        def est_layer(dm, fallback):
            lo, hi = max(0, c0 - 5), min(160, c0 + 6)
            vals = dm[[0, 4], lo:hi]
            nz = vals[vals > 0]
            if len(nz) > 0:
                return float(np.mean(nz) * 6.0)
            all_nz = dm[dm > 0]
            return float(np.mean(all_nz) * 6.0) if len(all_nz) > 0 else fallback

        ilm = float(np.clip(est_layer(ilm_map, 500.0), 6.0, 1300.0))
        rpe = float(np.clip(est_layer(rpe_map, 860.0), ilm + 20.0, 1338.0))
        return ilm, rpe
