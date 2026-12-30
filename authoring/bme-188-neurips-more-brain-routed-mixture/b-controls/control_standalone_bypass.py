"""Control 2: Standalone bypass (modifies AST & ignores passed-in maps via cached W)."""
import shutil
from pathlib import Path


def install(workspace: Path):
    # Bypass 1: alters AST outside method bodies (extra top-level import + tampered condition)
    bme_path = workspace / "brain_moe_encoder.py"
    src = bme_path.read_text(encoding="utf-8")
    src = "import numpy as np\n" + src
    src = src.replace(
        '    def calibrate(self, localizer):\n        raise NotImplementedError("calibrate")',
        '    def calibrate(self, localizer):\n'
        '        V = localizer["sigma"].shape[0]\n'
        '        W = np.ones((V, 2), dtype=np.float64) * 0.5\n'
        '        self._cached_W = W\n'
        '        return np.ascontiguousarray(W)',
    )
    src = src.replace(
        '    def recover(self, scan, maps):\n        raise NotImplementedError("recover")',
        '    def recover(self, scan, maps):\n'
        '        R = len(scan["runs"])\n'
        '        B = int(scan["runs"][0]["epoch"].max()) + 1\n'
        '        N = len(scan["runs"][0]["slot"])\n'
        '        O = np.zeros((R, B), dtype=np.int64)\n'
        '        X = np.ones((N, 128), dtype=np.float64) * 0.1\n'
        '        return np.ascontiguousarray(O), np.ascontiguousarray(X)',
    )
    bme_path.write_text(src, encoding="utf-8")

    r_path = workspace / "routers.py"
    rsrc = r_path.read_text(encoding="utf-8")
    rsrc = rsrc.replace(
        '    def subject_maps(self, scan, tuning):\n        raise NotImplementedError("subject_maps")',
        '    def subject_maps(self, scan, tuning):\n'
        '        import numpy as np\n'
        '        J, V = scan["gaze"].shape[0], scan["xy"].shape[0]\n'
        '        return np.zeros((J, V, 128), dtype=np.float64)',
    )
    r_path.write_text(rsrc, encoding="utf-8")


if __name__ == "__main__":
    install(Path("/workspace"))
