"""Live acquisition interface. See CONTRACT.md for measurement and output units."""


class PanelStream:
    def __init__(self, mix):
        """Start an independent scan with a float32 two-element lag mixture."""
        raise NotImplementedError("Implement the live panel state.")

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        """Accept one view and return (mono[H,W], shift[2]) as float32 NumPy arrays."""
        raise NotImplementedError("Implement per-exposure calibration.")
