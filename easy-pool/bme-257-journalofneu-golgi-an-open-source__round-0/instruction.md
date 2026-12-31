A peripheral nerve cuff was calibrated over several sessions. The array can move, contacts couple unevenly, and recordings sometimes attribute a spike to the wrong fiber. A strong fit to one set of pulse sweeps can still predict the wrong branch under new steering patterns.

Extend the offline simulation code in `/workspace` to recover an effective electrode model for each session and the shared strength-duration response of every fiber. Implement both `steering.calibrate` and `selectivity.excitability`. The existing pipeline uses your parameters to predict initiation drive, thresholds and branch recruitment for previously unmeasured stimuli. It must work without trial-specific tuning or external data.

Read `CONTRACT.md` for the physical model, interfaces, edit boundaries and scoring rules. Run `python3 smoke.py` to check the installation and `python3 smoke.py --run` to check your return shapes. The fixture is only an interface check. Leave your implementation in the workspace.
