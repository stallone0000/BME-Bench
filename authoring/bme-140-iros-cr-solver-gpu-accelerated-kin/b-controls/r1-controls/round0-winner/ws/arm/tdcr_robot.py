"""Modified for NumPy, prefix routes and exact straight limit."""
import numpy as np
from .cc_robot import CCRobot, LENGTH


class TDCRRobot(CCRobot):
    disk_radius = 2.4
    angles = np.linspace(0, 2 * np.pi, 3, endpoint=False)
    tendon_positions = disk_radius * np.array([np.cos(angles), np.sin(angles)])

    @staticmethod
    def calculate_tendon_length_single_section(theta, phi, section_length,
                                               tendon_position):
        # Extract x, y coordinates from homogeneous coordinates
        x_tendon = tendon_position[0]
        y_tendon = tendon_position[1]

        # Distance from tendon to neutral axis
        r_tendon = np.sqrt(x_tendon**2 + y_tendon**2)

        # Angle of tendon position relative to x-axis
        alpha_tendon = np.arctan2(y_tendon, x_tendon)

        # Effective bending plane angle relative to tendon
        effective_angle = alpha_tendon - phi

        # When theta is very small (straight configuration), use linear
        # approximation
        is_straight = np.abs(theta) == 0

        # For curved sections
        # The tendon follows a helical path with radius offset from neutral
        # axis
        # Length = section_length * (
        #     1 - r_tendon * cos(effective_angle) * theta / section_length)
        curved_length = section_length * (
            1 - r_tendon * np.cos(effective_angle) * theta / section_length
        )

        # For straight sections
        straight_length = section_length

        # Select based on whether section is straight
        tendon_length = np.where(is_straight, straight_length, curved_length)

        return tendon_length

    @classmethod
    def calculate_tendon_lengths(cls, state):
        x, y = np.moveaxis(state, -1, 0)
        local = cls.calculate_tendon_length_single_section(
            np.hypot(x, y)[..., None], np.arctan2(y, x)[..., None],
            LENGTH, cls.tendon_positions)
        return local.cumsum(axis=-2)

    @staticmethod
    def respond(command, case):
        """Return the realized bend histories [scenario,time,section,xy]."""
        command = np.asarray(command, dtype=np.float64)
        w = case['lag'][..., None]
        prev = np.concatenate([command[:1], command[:-1]])
        mix = (1.0 - w) * command + w * prev
        return np.einsum('...ab,...b->...a', case['gain'], mix) + case['bias']
