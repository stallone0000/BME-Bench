A stereo endoscope observes a deforming tissue patch. While the scope pauses, a tool can displace much of the visible surface. A pose error then moves every overlay, even on the opposite side of the patch. Your task is to recover the camera trajectory and track the metric surface online, including material hidden from view.

Implement the pose update in `/workspace/run.py` and the sparse map update in `/workspace/deformation.py`. Both operate in the supplied reconstruction engine. You receive calibrated track samples, intermittent depth and optional kinematics. The reference patch and the camera start in a common frame. Each prediction is committed before the next observation arrives.

Read `/workspace/CONTRACT.md` for the geometry, interface, physical constraints and scoring limits. Aim for accurate camera centers and rotations, low surface and hidden overlay errors, and preservation of local stretch. All limits apply both across the suite and within individual regimes.

Run `python3 smoke.py` in `/workspace` for a small interface check. Work offline on CPU and leave your implementation in the two specified modules.
