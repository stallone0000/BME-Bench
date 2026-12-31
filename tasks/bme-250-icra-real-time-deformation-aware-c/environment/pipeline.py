from typing import NamedTuple
import numpy as np
from geometry import DepthCalculator
from oct_point_cloud import OctPointCloud
from ros_depth_control import ROSDepthControl


class Frame(NamedTuple):
    tick: int
    travel: float
    pending: float
    target: float
    vmax: float


class Loop:
    def __init__(self, target_depth, max_vel):
        self.controller = ROSDepthControl(target_depth, max_vel)
        self.state = {}
        self.depth = DepthCalculator()

    def step(self, seg_volume, frame):
        cloud = OctPointCloud(seg_volume)
        tip = tuple(map(float, cloud.find_needle_tip(frame, self.state)))
        layers = tuple(map(float, cloud.inpaint_layers(tip, frame, self.state)))
        x, z = tip
        ilm, rpe = layers
        _, _, fraction, _ = self.depth.calculate_needle_tip_depth(
            (0, z, 0), np.array([[ilm]]), np.array([[rpe]])
        )
        speed = self.controller.update_insertion_velocity(
            fraction, tip, layers, frame, self.state
        )
        return x, z, ilm, rpe, float(speed)
