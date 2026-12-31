"""Regenerate Role A records from the verified Round 1 evidence."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    subprocess.run([sys.executable,Path(__file__).parent/"r1/release/report.py"],check=True)
