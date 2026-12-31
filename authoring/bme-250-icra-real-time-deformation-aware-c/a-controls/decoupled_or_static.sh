#!/bin/bash
set -eu
bash /controls/strong_competent_baseline.sh
cat > /workspace/ros_depth_control.py <<'PY'
import numpy as np


class ROSDepthControl:
    def __init__(self, target_depth, max_vel):
        self.goal = None

    def update_insertion_velocity(self, current_depth, tip, layers, frame, state):
        if self.goal is None:
            self.goal = (frame.target-current_depth)*(layers[1]-layers[0])
        remaining = (self.goal*np.sqrt(2)-frame.travel)/.115 - frame.pending
        return min(frame.vmax,remaining) if remaining>1 else 0.
PY
