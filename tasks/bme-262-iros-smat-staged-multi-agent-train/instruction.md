# Restore effort-proportional bilateral hip assistance

A hip exoskeleton runs a frozen bilateral actor at 50 Hz. Optical measurements are available during passive fitting and a low-torque pilot. Once they stop, a change in measured hip angle could come from the wearer shifting posture or the cuff moving. Meanwhile the wearer can recruit the two sides differently. Assistance itself reduces the measured muscle activation.

Complete the compensation extension in `/workspace/exo_policy.py`. Return the current anatomical state and a bounded motor request on every tick. Preserve the actor's assistance pattern at the wearer's current effort level while managing opposing power, excess assistance and motor slew. The delayed torque changes the next observations.

Read `/workspace/CONTRACT.md` for the interface, plant, permitted edits and all pass criteria. Run `python3 smoke.py` in `/workspace` for a minimal interface check. Work offline on CPU. This is a simulation benchmark only.
