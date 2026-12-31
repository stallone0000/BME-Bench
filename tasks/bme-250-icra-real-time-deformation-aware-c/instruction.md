A robotic insertion rig has a delayed drive and sees only five segmented OCT slices per update. The cannula obscures precisely the tissue needed to decide when to stop. The retina tents under load, can recoil after puncture, and keeps moving after the brake is requested.

Complete the tracking and feedback modules in `/workspace/oct_point_cloud.py` and `/workspace/ros_depth_control.py`. Each insertion is a new closed-loop experiment. Report the visible tip and both anatomical surfaces at its location, then command forward speed or commit to a stop. The goal is a prescribed fraction of the instantaneous retinal thickness during the subsequent hold. An accurate final position alone will not pass if tracking, efficiency or clearance fails.

Read `/workspace/CONTRACT.md` for the interfaces, physics conventions and all acceptance criteria. Run `python3 smoke.py` in that directory for an interface check. Leave the rest of the supplied pipeline intact. Use only the installed CPU software and the observations available so far.

This is a synthetic research benchmark. No hardware connection or clinical use is intended.
