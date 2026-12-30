# Plan a moving liver phantom irradiation

A fixed proton nozzle can vary range and current. Respiratory motion carries the target across the beam while a couch indexes between sections. The controller grants a limited set of pulse reservations. Build one deliverable plan per phantom that keeps a 10 Gy prescription uniform despite uncertain motion and limits exposure of the entrance and distal tissue.

Work inside the existing Python engine in `/workspace`. Complete the three missing methods in `TimeCalculation/SVB.py`, `Simulations/SimuPT.py` and `WeightOptimisation/Optimisation.py`. Your timing and dose operators must work for **all** candidates. The same selected pulses and intensities must satisfy every supplied motion scenario.

Read `CONTRACT.md` for the physical conventions, interfaces, tolerances and acceptance limits. Run `python3 smoke.py` for a small interface check. The evaluator runs offline on CPU and independently recomputes delivered dose. Leave your changes in the workspace. This is a simulation benchmark for engineering research only.
