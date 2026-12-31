"""Control 3: Decoupled naive proportional controller ignoring delay, tenting, recoil, drift."""


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.target_depth = target_depth
        self.max_vel = max_vel

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        if frame.tick >= 31:
            return 0.0
        err = self.target_depth - current_depth
        if err <= 0.01:
            return 0.0
        v = min(self.max_vel, max(20.0, err * 1200.0))
        return float(v)
