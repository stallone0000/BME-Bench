Extend the corneal indentation module in `/workspace/sim/ni.go`. A research bench measures indentation depth at several chamber pressures. Its optical readout sometimes shifts during a hold. A plausible fit to one trace can attribute that shift to tissue relaxation and predict the wrong response under a new load.

Implement `Identify` on the supplied finite-element model. For each independent phantom replica, return the membrane tension at each pressure, estimate both equilibrium stiffness scales and both relaxation times, and report the standardized indentation modulus and creep at the challenge pressure. The verifier checks mechanical consistency and recovery of hidden properties across twelve acquisition regimes.

Read `CONTRACT.md` for units, acquisition semantics, editable files and scoring. Run `python3 smoke.py` to check the build and result shape. Work offline within the CPU budget. The inputs are synthetic and intended only for research and education.
