# Plan a stable auxiliary view

A dry-lab wire exercise has been recorded with two imperfect sensors. A ring moves on the operating arm. A second arm holds a camera through a fixed port. Plan a complete camera-arm joint trajectory for each recording so the operator can see the ring face-on, near the image centre, with a level horizon and consistent magnification. Avoid the protected volume and respect the manipulator’s motion limits throughout replay.

Extend the two editable sections of the existing Python engine in /workspace. Implement the ring estimate in costComputation.py and the trajectory solver in solverSimulator.py. The rest of the engine is fixed. A standalone entry point will not be invoked.

Read CONTRACT.md for the observation model, coordinate frames, command clock, grading formulas and limits. All recordings are available offline, one complete clip per call. Run python3 smoke.py to check the interface. This checks shapes and finite values only. The scored recordings and physical checks are private. This is a simulated training exercise only.
