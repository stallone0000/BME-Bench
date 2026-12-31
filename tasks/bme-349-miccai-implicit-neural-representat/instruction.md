# Recover myocardial motion in short-axis tagged MRI

A research scanner exports two complex tag harmonics and an incomplete set of manually tracked points for each cardiac acquisition. The continuous motion decoder is fixed for compatibility with a downstream strain viewer. Its sequence encoder currently returns zero motion.

Implement `Tracker._encode` in `/workspace/motion.py`. Estimate the six target codes for each acquisition. A field that follows the landmarks can still give misleading wall thickening, unstable velocities or even inverted tissue. Accuracy is required both in aggregate and in each acquisition regime.

Read `/workspace/CONTRACT.md` for the interface, units, decoder, physical checks and scoring. Run `cd /workspace && python3 smoke.py` for an interface check. Use the installed CPU stack offline. Deliver the implementation in the workspace. The verifier imports it directly.
