Recover a dense tissue surface and the endoscope trajectory from short RGB-D sweeps. The camera sees a wet, folded patch through moving highlights. Its coarse odometry, stereo depth calibration and brightness all drift during acquisition. A navigation display will inspect your map from a viewpoint withheld from the sweep.

Implement the tracking and mapping stages in `/workspace/tracking.py` and `/workspace/mapping.py`. Both stages run in the supplied camera pipeline. Return a rigid trajectory, a complete metric depth map and diffuse color in the first view. The verifier renders your map and checks both trajectory and reconstruction quality, including the worst acquisition conditions.

Read `/workspace/CONTRACT.md` for conventions, execution limits and scoring. Use `python3 smoke.py` for an interface check. Work offline using the installed CPU packages. Leave the implementation in those two modules. No training data or saved outputs are required.
