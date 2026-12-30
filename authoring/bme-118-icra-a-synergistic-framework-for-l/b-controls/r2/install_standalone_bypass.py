"""Control 2: Standalone bypass — compiles and runs, calls advance with forged zero drive instead of Firmware.drive."""
import shutil
from pathlib import Path

root = Path("/workspace/wbc")
cos_src = root / "cosserat.py"
cos_src.write_text(
    cos_src.read_text().split("    def observe(")[0]
    + """    def observe(self, frame):
        return np.zeros_like(frame.prior) + 1e-9
"""
)

ctrl_src = root / "control_node.py"
ctrl_src.write_text(
    ctrl_src.read_text().split("    def forward(")[0]
    + """    def forward(self, frame, body):
        # Bypass: skip Firmware.drive and pass forged zeros to advance
        fake_drive = np.zeros(9, dtype=float)
        return self.advance(frame, body, fake_drive)

    def advance(self, frame, body, drive):
        return np.zeros(9, dtype=float)
"""
)
