"""Control 5: Upgraded strong competent baseline — alpha-beta motion predictor + constant recoil reserve."""
import math
import numpy as np

DT = 0.115
SQRT2 = math.sqrt(2.0)


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.target_depth = float(target_depth)
        self.max_vel = float(max_vel)

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        if frame.tick >= 31:
            return 0.0

        x, z = tip
        ilm, rpe = layers
        g_now = ilm + self.target_depth * (rpe - ilm)

        # Alpha-beta filter on target depth (no pre-contact unloaded reference or viscoelastic recoil model)
        ab_g = state.get("ab_g")
        ab_v = state.get("ab_v", 0.0)
        if ab_g is None:
            ab_g = g_now
            ab_v = 0.0
        else:
            pred = ab_g + ab_v * DT
            err = g_now - pred
            ab_g = pred + 0.55 * err
            ab_v = max(-45.0, min(45.0, ab_v + (0.18 / DT) * err))
        state["ab_g"] = ab_g
        state["ab_v"] = ab_v

        dz_pending = frame.pending * DT / SQRT2
        z_next = z + dz_pending

        # Forecast 2.5 ticks ahead with constant recoil reserve (14 um) instead of deformation-aware recoil model
        g_hold_pred = ab_g + ab_v * (2.5 * DT) - 14.0
        rem = g_hold_pred - z_next

        max_depth_seen = max(state.get("max_depth_seen", -10.0), current_depth)
        state["max_depth_seen"] = max_depth_seen

        if (rpe - z_next) <= 72.0:
            return 0.0

        if rem <= 4.0 and (current_depth >= 0.12 or max_depth_seen >= 0.18):
            return 0.0

        if rem <= 0.0:
            return min(self.max_vel, 65.0)

        scale = DT / SQRT2
        return float(max(0.0, min(self.max_vel, 0.72 * rem / scale)))
