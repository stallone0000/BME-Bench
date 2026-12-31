"""Regenerate the report and its status together from the same evidence."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("report.py")), run_name="__main__")
