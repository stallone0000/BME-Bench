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
        couch = np.asarray(case["couch"], dtype=np.float64)
        gates = np.asarray(case["gates"], dtype=np.float64)
        delay = np.asarray(case["delay"], dtype=np.float64)
        ranges = np.asarray(case["ranges"], dtype=np.float64)
        n, g = gates.shape
        r = ranges.shape[1]
        pts = []
        for i in range(n):
            cx = float(couch[i, 0])
            cy = float(couch[i, 1])
            for gi in range(g):
                tg = float(gates[i, gi])
                for ri in range(r):
                    pts.append(Point(x=cx, y=cy, z=float(ranges[i, ri]), t=tg + float(delay[i, ri]), section=i))
        return pts
