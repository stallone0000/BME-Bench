"""Control 4: Strong competent baseline — 1-tick lag-aware predictive controller with EWMA target velocity."""
import math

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

        # Estimate target velocity via EWMA of observed goal changes (no recoil/tenting model)
        prev_g = state.get("ctrl_prev_g")
        g_vel = state.get("ctrl_g_vel", 0.0)
        if prev_g is not None:
            inst_vel = (g_now - prev_g) / DT
            g_vel = 0.35 * inst_vel + 0.65 * g_vel
            g_vel = max(-60.0, min(60.0, g_vel))
        state["ctrl_prev_g"] = g_now
        state["ctrl_g_vel"] = g_vel

        # Account for 1-tick pending actuation delay
        dz_pending = frame.pending * DT / SQRT2
        z_next = z + dz_pending

        # Predict target 1 tick ahead (myopic 1-step hold forecast, no tenting/recoil/drag compensation)
        g_pred = g_now + g_vel * DT
        rem = g_pred - z_next

        # Simple puncture check: ensure tip has entered tissue somewhat before allowing stop
        max_depth_seen = max(state.get("max_depth_seen", -10.0), current_depth)
        state["max_depth_seen"] = max_depth_seen

        # If we are close to or past predicted target and appear penetrated, stop
        if rem <= 3.0 and (current_depth >= 0.15 or max_depth_seen >= 0.20):
            return 0.0

        # Also guard RPE clearance directly
        if (rpe - z_next) <= 75.0:
            return 0.0

        # Desired speed to cover remaining distance in 1 tick (clamped to [0, vmax])
        if rem <= 0.0:
            # Haven't clearly seen penetration yet, advance gently
            return min(self.max_vel, 60.0)

        v_req = rem * SQRT2 / DT
        return float(max(0.0, min(self.max_vel, v_req)))
