# Plan a tendon-driven endoscope insertion

A movable surgical mount carries a three-section instrument through a curved access channel. A commanded tip path can look perfect on the nominal robot while friction shifts the real tip and sweeps the shaft across the channel wall. You have one noisy bench calibration from each instrument and a forecast of loading during deployment.

In `/workspace`, extend the existing planner in `src/MotionPlanners/SamplingBased/SamplingNoCluster.py` and the drive model in `src/RobotModels/ConstantCurvatureModel.py`. Produce sparse instrument configurations and tool orientations, then motor commands synchronized to the mount. The evaluator calls those methods directly and replays the commands with its own controller and physical model. Keep the existing geometry and controller conventions intact.

Read `CONTRACT.md` for the interfaces, clocks, physical limits and scoring rules. Run `python3 smoke.py` for a small interface check. Work offline on CPU. These simulations assess planning and calibration for a phantom only.
