"""Regenerate the current handoff from Docker and Harbor evidence."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for script in ("check.py", "r2/report.py"):
    subprocess.run([sys.executable, "-B", script], cwd=root, check=True)
