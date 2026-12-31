"""Depth servo with the device transport removed."""


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.target_depth = target_depth
        self.max_vel = max_vel

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        """Return the next queued axial drive speed in micrometres/s along the shaft."""
        raise NotImplementedError
