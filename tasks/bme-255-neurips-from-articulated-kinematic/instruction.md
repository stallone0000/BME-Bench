# Recover needle-driver motion for a surgical simulator

A surgical replay pipeline needs stable, part-resolved control fields from a stereo scope and an instrument encoder. During rapid transport, fine manipulation and jaw closure, optical tracks can disappear or change identity. A queued view can show an earlier pose, and residual image stabilization can move all detections together. An imperfectly registered tool mount and cables routed across the wrist couple orientation errors to position and jaw estimates on different clocks. Small pose errors become conspicuous as false motion in the replay.

Implement the tracking extension in `/workspace/action_utils.py`. Recover a physically admissible nine-coordinate pose at every optical frame. The existing projection, motion and rendering functions turn your trajectory into the scored fields. Both geometry and dynamics matter across the full suite and within each operating regime.

Read `/workspace/CONTRACT.md` for the interface, conventions and limits. Work offline on CPU. Run `python3 smoke.py` from `/workspace` to check the interface. The smoke fixture gives no accuracy feedback. This is research simulation only.
