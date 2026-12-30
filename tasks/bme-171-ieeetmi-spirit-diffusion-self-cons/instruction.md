# Recover a segmented vessel-wall scan

A scanner returns incomplete complex measurements from a compressed receive array. Its prescan no longer describes the array exactly and the segment monitor has limited accuracy. The review station needs the full complex image in each receive channel, registered to the central acquisition. A plausible magnitude preview can still hide phase errors or erase parts of a thin vessel wall.

Complete the receiver calibration and conditional field interfaces in the existing reconstruction system under `/workspace`. Edit the designated portions of `src/calibrate.py` and `sde_lib.py`. Keep the fixed numerical engine intact. It runs your code on independent acquisitions without external data or network access.

Read `/workspace/CONTRACT.md` for units, field conventions, integration rules and all acceptance limits. Run `python3 smoke.py` for an interface check. Passing that check says nothing about image quality.
