"""Rebuild the current report from measured repair evidence."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "repair"
    for script in ("audit_release.py", "report.py"):
        subprocess.run([sys.executable, script], cwd=folder, check=True)
