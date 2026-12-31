"""Run the proof for the current Round 1 release."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    subprocess.run([sys.executable,Path(__file__).parent/"release/prove.py"],check=True)
