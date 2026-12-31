An adaptive radiotherapy research pipeline needs reliable skin contours from serial cone-beam scans of the neck. The thermoplastic shell can look like tissue, scanner artifacts can mimic anatomical change, and some sectors disappear altogether. These errors affect both target clearance and estimates of mask looseness.

Extend the geometry module in `/workspace/helpers.py` by appending a Python implementation of `recover(case)`. Recover a registered surface for every acquired fraction in the supplied prefix. The existing pipeline computes all measurements from that single set of contours. Only your appended code runs as the extension.

Read `/workspace/CONTRACT.md` for the physical model, interface, and acceptance criteria. Run `python3 smoke.py` from `/workspace` to exercise the interface. The smoke case checks shapes only. Work offline on CPU. These are synthetic research phantoms and the outputs have no clinical decision authority.
