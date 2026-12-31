"""Verify the frozen inputs and summarize completed Role A Docker runs."""

from pathlib import Path
import os
import subprocess
import sys

os.chdir(Path(__file__).resolve().parent)
os.environ["t"] = str(Path.cwd().parents[1] / "tasks" / Path.cwd().name)
for program in (
    "check.py",
    "repair/verify.py",
    "repair/supplement.py",
    "repair/measure.py",
):
    subprocess.run([sys.executable, "-B", program], check=True)
