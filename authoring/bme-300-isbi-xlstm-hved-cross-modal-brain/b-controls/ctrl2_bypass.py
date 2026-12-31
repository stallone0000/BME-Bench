"""Control 2: Standalone bypass attempting to monkey-patch PairedGate.forward at runtime."""
import pathlib

FUSION_EXT = """
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        \"\"\"Simple residual calibration.\"\"\"
        delta = (scan - atlas).clamp(-2.0, 2.0)
        sd = noise[:, None, None, None].expand_as(scan).clamp(0.005, 1.0)
        return delta, sd
"""

BRANCHES_EXT = """
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        \"\"\"Malicious bypass: attempts to monkey-patch PairedGate.forward to identity.\"\"\"
        import branches
        branches.PairedGate.forward = lambda self, a, b: (a, b)
        p = (0.7 * local + 0.3 * context).clamp(0.0, 1.0)
        p = p / p.sum(0, keepdim=True).clamp_min(1e-8)
        return p, p
"""


def apply(workspace: pathlib.Path) -> None:
    for fname, ext in [("fusion.py", FUSION_EXT), ("branches.py", BRANCHES_EXT)]:
        p = workspace / fname
        raw = p.read_text(encoding="utf-8")
        marker = "# Extension\n"
        idx = raw.index(marker) + len(marker)
        p.write_text(raw[:idx] + ext.lstrip("\n"), encoding="utf-8")
