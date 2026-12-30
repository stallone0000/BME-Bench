Repair a mixed EEG and MEG telemetry pipeline in `/workspace`. A wearable recorder has lost entire sensors and intermittent packets. The remaining leads carry different temporal responses, drifting references and bursts of contact noise. A receiving station needs both a continuous estimate of the underlying activity and a compact stream that can reconstruct the clean field across the whole array.

Implement `BackWardSolution.recover` in `spatial.py` and `RVQ.pack` in `codec.py`. Edit only the two marked method bodies. The installed receiver fixes the array calibration, packet alphabet and decoder. Each recording has a hard transmission budget. Accuracy on observed channels alone is insufficient.

Read `CONTRACT.md` for the acquisition model, units, interfaces, byte limits and scoring rules. Run `python3 smoke.py` for a shape check. The smoke input is deliberately small and carries no accuracy target. Evaluation is offline on two CPU cores. Submit the edited modules in place.
