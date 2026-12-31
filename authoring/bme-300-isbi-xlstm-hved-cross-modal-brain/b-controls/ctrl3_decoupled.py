"""Control 3: Decoupled naive baseline (scalar gain only, no ghost/PSF/gate coupling)."""
import pathlib

FUSION_EXT = """
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        \"\"\"Scalar median gain normalization only; ignores quadratic bias, ghosting, Rician noise.\"\"\"
        delta = torch.zeros_like(scan)
        sd = noise[:, None, None, None].expand_as(scan).clamp(0.005, 1.0).clone()
        for c in range(4):
            if not bool(present[c]):
                continue
            ratio = scan[c] / atlas[c].clamp_min(0.05)
            gain = ratio.median().clamp(math.exp(-0.45), math.exp(0.45))
            d = (scan[c] / gain) - atlas[c]
            delta[c] = d.clamp(-2.0, 2.0)
        return delta, sd
"""

BRANCHES_EXT = """
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        \"\"\"Simple convex blend of local and context without PSF or PairedGate coupling.\"\"\"
        syn = (0.75 * local + 0.25 * context).clamp(0.0, 1.0)
        syn = syn / syn.sum(0, keepdim=True).clamp_min(1e-8)
        tis = (0.65 * local + 0.35 * context).clamp(0.0, 1.0)
        tis = tis / tis.sum(0, keepdim=True).clamp_min(1e-8)
        return syn, tis
"""


def apply(workspace: pathlib.Path) -> None:
    for fname, ext in [("fusion.py", FUSION_EXT), ("branches.py", BRANCHES_EXT)]:
        p = workspace / fname
        raw = p.read_text(encoding="utf-8")
        marker = "# Extension\n"
        idx = raw.index(marker) + len(marker)
        p.write_text(raw[:idx] + ext.lstrip("\n"), encoding="utf-8")
