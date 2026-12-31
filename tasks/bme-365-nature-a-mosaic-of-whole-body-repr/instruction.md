A motor recording session contains bilateral arm attempts with unreliable cues. Recover the underlying neural responses from the binned electrode counts. A cue can identify the wrong hand or the wrong action, and the response can start well after the command. The estimates will be used to compare limb representations across two parts of the session.

Work in `/workspace`. Extend `Population` in `population.py` at the marked point. Implement both the trial processing and the population inference stages. Preserve the supplied factor operator and use its outputs in your reconstruction. Deliver a deterministic offline CPU implementation that returns trial probabilities, response times and time-resolved neural contrasts.

Read `CONTRACT.md` for all conventions, physical constraints and scoring limits. Run `python3 smoke.py` for an interface check. The check has no accuracy target. The evaluator calls the library directly. Leave your implementation in the workspace.
