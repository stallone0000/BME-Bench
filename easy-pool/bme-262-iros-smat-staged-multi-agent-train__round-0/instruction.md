# Recover bilateral hip assistance under changing fit

A treadmill simulator runs a frozen bilateral hip controller at 50 Hz. Its training signals were anatomical angles and angular velocities. The wearable encoders also see strap deflection, and the motor delivers each command late. After an instrumented fitting and low-torque trial the optical reference disappears. Preserve the learned assistance pattern as the gait and the human response to assistance change.

Complete the compensation extension of `/workspace/exo_policy.py`. Return a causal estimate of the current anatomical state and a bounded motor request at each tick. Your estimates drive the existing actor, and the delivered torques affect subsequent observations. Each trial starts from a fresh controller. The evaluator checks both fidelity and mechanical performance across all trials.

Read `/workspace/CONTRACT.md` for the data conventions, allowed edits and all pass criteria. Run `python3 smoke.py` from `/workspace` for a minimal interface check. Work offline on CPU. This is a simulation benchmark only.
