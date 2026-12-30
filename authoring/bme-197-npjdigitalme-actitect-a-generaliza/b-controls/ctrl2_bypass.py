"""Control 2 (standalone-bypass): modifies protected wrist/pipeline.py and leaves resampling unchanged."""
from pathlib import Path
import shutil

def apply(ws: Path) -> None:
    # Modify calibration.py minimally, tamper with protected pipeline.py
    cal = ws / "wrist" / "calibration.py"
    cal.write_text(cal.read_text() + "\n# bypass edit\n")
    pipe = ws / "wrist" / "pipeline.py"
    pipe.write_text(pipe.read_text() + "\n# tampered protected file\n")
