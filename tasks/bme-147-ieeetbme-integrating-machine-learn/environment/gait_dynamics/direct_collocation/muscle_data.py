"""Passive joint limit torque parameters and ideal coordinate actuator capacities."""

import numpy as np


def tendonCompliance(n_side_muscles: int) -> np.ndarray:
    return np.full((1, n_side_muscles), 35.0)


def tendonShift(n_side_muscles: int) -> np.ndarray:
    return np.full((1, n_side_muscles), 0.0)


def passiveJointTorqueData(joint: str):
    """Exponential joint-limit passive torque coefficients (k, theta) per joint."""
    kAll = {
        "hip_flexion_r": [-2.44, 5.05, 1.51, -21.88],
        "hip_flexion_l": [-2.44, 5.05, 1.51, -21.88],
        "hip_adduction_r": [-0.03, 14.94, 0.03, -14.94],
        "hip_adduction_l": [-0.03, 14.94, 0.03, -14.94],
        "hip_rotation_r": [-0.03, 14.94, 0.03, -14.94],
        "hip_rotation_l": [-0.03, 14.94, 0.03, -14.94],
        "knee_angle_r": [-11.03, 11.33, 6.09, -33.94],
        "knee_angle_l": [-11.03, 11.33, 6.09, -33.94],
        "ankle_angle_r": [-2.03, 38.11, 0.18, -12.12],
        "ankle_angle_l": [-2.03, 38.11, 0.18, -12.12],
        "subtalar_angle_r": [-60.21, 16.32, 60.21, -16.32],
        "subtalar_angle_l": [-60.21, 16.32, 60.21, -16.32],
        "mtp_angle_r": [-0.18, 70.08, 0.9, -14.87],
        "mtp_angle_l": [-0.18, 70.08, 0.9, -14.87],
        "lumbar_extension": [-0.35, 30.72, 0.25, -20.36],
        "lumbar_bending": [-0.25, 20.36, 0.25, -20.36],
        "lumbar_rotation": [-0.25, 20.36, 0.25, -20.36],
    }
    thetaAll = {
        "hip_flexion_r": [-0.6981, 1.81],
        "hip_flexion_l": [-0.6981, 1.81],
        "hip_adduction_r": [-0.5, 0.5],
        "hip_adduction_l": [-0.5, 0.5],
        "hip_rotation_r": [-0.92, 0.92],
        "hip_rotation_l": [-0.92, 0.92],
        "knee_angle_r": [-0.13, 2.4],
        "knee_angle_l": [-0.13, 2.4],
        "ankle_angle_r": [-0.74, 0.52],
        "ankle_angle_l": [-0.74, 0.52],
        "subtalar_angle_r": [-0.65, 0.65],
        "subtalar_angle_l": [-0.65, 0.65],
        "mtp_angle_r": [-1.134464013796314, 0.0],
        "mtp_angle_l": [-1.134464013796314, 0.0],
        "lumbar_extension": [-0.5235987755982988, 0.17],
        "lumbar_bending": [-0.3490658503988659, 0.3490658503988659],
        "lumbar_rotation": [-0.3490658503988659, 0.3490658503988659],
    }
    return kAll[joint], thetaAll[joint]


def get_coordinate_actuator_optimal_forces():
    return {
        "hip_flexion_l": 500.0,
        "hip_flexion_r": 500.0,
        "hip_adduction_l": 400.0,
        "hip_adduction_r": 400.0,
        "hip_rotation_l": 400.0,
        "hip_rotation_r": 400.0,
        "knee_angle_l": 400.0,
        "knee_angle_r": 400.0,
        "ankle_angle_l": 400.0,
        "ankle_angle_r": 400.0,
        "subtalar_angle_l": 400.0,
        "subtalar_angle_r": 400.0,
        "lumbar_extension": 300.0,
        "lumbar_bending": 300.0,
        "lumbar_rotation": 300.0,
    }
