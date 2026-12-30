Complete the dense reconstruction branch in `/workspace/network/model.py`. A wearable streams encoded pairs of electrical channels and a peripheral pulse. Return a simultaneous, clean twelve-lead ECG on the trigger clock for each completed beat before the next arrives. Your reconstruction must stay accurate through strap reorientation, delayed repolarization during changes of effort, and bursts of missing electrical telemetry.

Use the frozen receiver and its trained channel readout. Each recording comes with a paired calibration for that subject. Keep the limb potentials physically consistent even during electrical outages. This synthetic engineering exercise is unsuitable for patient care.

Read `/workspace/CONTRACT.md` for the full interface, acquisition conventions and grading criteria. You may add Python modules under `network/`. Run `python3 smoke.py` for a minimal interface check.
