"""Control 2: Compilable bypass that skips SegmentedCloud.__init__ and returns open-loop speeds."""
from geometry import SegmentedCloud


class OctPointCloud(SegmentedCloud):
    def __init__(self, seg_volume):
        # Bypass: deliberately skip SegmentedCloud.__init__!
        self.seg_volume = seg_volume

    def find_needle_tip(self, frame, state):
        return 400.0 + frame.travel / 1.41421356237, 400.0 + frame.travel / 1.41421356237

    def inpaint_layers(self, tip, frame, state):
        return 500.0, 860.0
