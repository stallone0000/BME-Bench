# Recover pulse dynamics from a tracked facial camera

A camera records small facial regions under changing light. Some recordings contain an optical disturbance that follows the pulse band for several beats. A plausible average heart rate can hide missed accelerations, flattened pulses and reversed polarity.

Complete the two editable extensions in `/workspace/stem.py` and `/workspace/predictor.py`. The first produces spatial pulse estimates and confidence for the camera's fixed pooling and temporal processing. The second reconstructs the signed blood-volume waveform and instantaneous heart rate from its regional output. Both must work offline on the CPU.

Read `/workspace/CONTRACT.md` for the observation domain, interfaces, timing conventions and all scoring limits. Keep the fixed code intact. Use `cd /workspace && python3 smoke.py` for a single interface check. Hidden assessment covers both overall accuracy and performance within each acquisition regime. Leave the working implementation in the two modules.
