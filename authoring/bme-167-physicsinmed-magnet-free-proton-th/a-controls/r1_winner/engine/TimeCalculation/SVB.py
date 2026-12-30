import numpy as np


class Point:
    def __init__(self, x=None, y=None, z=None, t=None, phase=None, slice_y=None, section=None):
        self.x = x
        self.y = y
        self.z = z

        self.t = t
        self.phase = phase
        self.slice = slice_y

        self.sections = section

    def coords(self):
        position = (self.x, self.y, self.z)
        return position

    def __repr__(self):
        return f"Point(({self.x},{self.y},{self.z}) t={self.t}, Slice={self.slice} Phase={self.phase})"



class OrderPoints_SVB:
    def get_time_point(self, case):
        """Expand available machine reservations into timed points."""
        return [
            Point(x=x, y=y, z=depth, t=trigger + delay, section=slot)
            for slot, (x, y) in enumerate(case['couch'])
            for trigger in case['gates'][slot]
            for depth, delay in zip(case['ranges'][slot], case['delay'][slot])
        ]
