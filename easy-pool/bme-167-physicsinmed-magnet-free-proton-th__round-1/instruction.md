# Plan three gated passes through a moving liver phantom

A stationary proton nozzle varies range and current as a couch indexes across the field. The controller receives a respiratory classification between passes. It can change the remaining pulses for the reported branch. Every branch inherits the dose already delivered and the residual heat of the range shifter. Deliver a 10 Gy prescription while limiting motion sensitivity, partial-dose error, distal exposure and heating.

Work inside the existing Python engine in `/workspace`. Complete the three missing methods in `TimeCalculation/SVB.py`, `Simulations/SimuPT.py` and `WeightOptimisation/Optimisation.py`. Supply timing and dose for all pulse alternatives and a single executable policy covering all observations. The evaluator independently replays its physical paths offline on CPU.

Read `CONTRACT.md` for the interface, physics, tolerances and acceptance limits. Run `python3 smoke.py` for a small interface check. Leave your changes in the workspace. This is an engineering simulation only.
