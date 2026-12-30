# Plan a dynamic proton arc

Extend the existing motion planner in `/workspace/trajectory.py`. Implement `plan(case)` below the extension marker. You may add local helper modules or compiled kernels. The fixed motion library above the marker is part of the evaluation and must stay byte-for-byte intact.

Select one irradiation window per sector, set the water-equivalent range of every layer and return a minimum-time gantry trajectory. Delivery time determines which moving anatomy each exposure sees. The same plan must meet geometric coverage, organ-crossing and delivery limits across the supplied uncertainty fields.

Read `/workspace/CONTRACT.md` for the complete interface, units, physical constraints and scoring rules. Run `python3 smoke.py` from `/workspace` for an interface check. Only the integrated entry point is evaluated. Leave all code and any required build products in the workspace, ready to run offline.

The inputs are synthetic research phantoms. Scores measure geometric redundancy and traversal burden. This exercise does not calculate clinical dose or authorize treatment.
