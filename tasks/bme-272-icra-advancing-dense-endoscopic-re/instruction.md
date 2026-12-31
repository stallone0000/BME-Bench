Recover a dense tissue surface and the motion of an endoscope from a short RGB-D sweep. Each moving frame scans a wet, folded patch from top to bottom. Motion can reverse during readout. Stereo calibration, illumination and color balance drift, and moving reflections obscure parts of the surface.

Implement tracking and mapping in `/workspace/tracking.py` and `/workspace/mapping.py`. The supplied pipeline needs the mid-scan trajectory, motion within each scan, and a complete metric depth and diffuse color map in the first view. A virtual endoscope inspects your map from a withheld viewpoint. Trajectory, readout motion and reconstruction errors must meet both pooled and individual acquisition limits.

Read `/workspace/CONTRACT.md` for conventions, execution limits and scoring. Use `python3 smoke.py` for an interface check. Work offline with installed CPU packages. Leave the implementation in those two modules.
