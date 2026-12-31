import numpy as np


class SamplingNoCluster:
    def __init__(self, robot):
        self.robot = robot
        self.shape_library = []

    def follow_path(self, waypoints, initial, load, excitation, sensors, preload):
        """Return nominal bends and tip frames at the sparse clock."""
        history = []
        for waypoint_index, target_tip in enumerate(waypoints):
            active_waypoints = waypoints[:waypoint_index + 1]
            best_score = float('inf')
            best_shape = None
            for shape_info in self.shape_library:
                score, orientation = self.evaluate_shape(
                    shape_info, active_waypoints, target_tip, history)
                if score < best_score:
                    best_score = score
                    best_shape = (shape_info['clark_coords']/3., orientation)
            if best_shape is None:
                raise NotImplementedError("Implement path planning")
            history.append(best_shape)
        bends, rotations = zip(*history)
        return np.stack(bends), np.stack(rotations)
