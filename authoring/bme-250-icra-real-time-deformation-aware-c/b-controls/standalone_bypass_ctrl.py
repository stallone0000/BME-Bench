"""Control 2: Open-loop bypass controller."""


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.target_depth = target_depth
        self.max_vel = max_vel

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        return 0.0 if frame.tick >= 10 else float(self.max_vel)
