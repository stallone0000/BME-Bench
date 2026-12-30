# Recover hidden ventricular mechanics

A cardiovascular simulation service needs individualized parameters from one noisy, asynchronously gated beat. A second beat begins immediately under changed vascular load and heart rate. Its catheter pressures, chamber volumes, valve flows and wall stresses are withheld. Recover a model that can reproduce them while maintaining physical consistency.

Work in `/workspace`. Complete the coupled time step in `runSim.hpp` and the inverse fit in `evaluateModel.py`. Both belong to the existing simulation path. Keep the supplied constitutive source and bridge intact. The frozen-state starter only demonstrates the interface.

Read `CONTRACT.md` for the state and recording conventions, fit API, physical checks, resource envelope and all ten error limits. The recordings are synthetic engineering data. No clinical decision or treatment recommendation is requested.

Run `sh build.sh && python3 smoke.py` to check the interface locally. This does not assess numerical accuracy. Grading rebuilds the two source files offline and replays the full simulated trajectory independently.
