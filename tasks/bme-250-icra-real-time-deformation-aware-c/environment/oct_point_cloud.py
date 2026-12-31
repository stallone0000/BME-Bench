"""Per-volume point cloud processing."""
from geometry import SegmentedCloud


class OctPointCloud(SegmentedCloud):
    def find_needle_tip(self, frame, state):
        """Return continuous x,z in micrometres."""
        raise NotImplementedError

    def inpaint_layers(self, tip, frame, state):
        """Return ILM,RPE in micrometres at the tip."""
        raise NotImplementedError
