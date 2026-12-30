# Reconstruct a pulse during compression and refill

A facial perfusion phantom is recorded under a transparent pressure applicator. Each run has three successive ten-second video blocks. Recover the pulse on the original clock throughout the run. At each deadline also report one spatial measurement, in order of acquisition. The instrument needs the unloaded pulse gain, the compressed pulse gain and the one-second refill fraction. Earlier reports are irrevocable. Their combined physical prediction must agree with the recorded process through loading and release.

Implement `WeightMapGenerator.measure` in `spatial.py` and `PulseCodec.estimate` in `pulse.py` under `/workspace`. Only edit the two marked regions. You may add Python helpers there. A fixed readout converts the spatial logits and the estimated pulse into the measurements used for grading.

Read `CONTRACT.md` for the physics, telemetry, block deadlines, scoring and execution limits. Run `python3 smoke.py` for a single interface check. Use deterministic offline CPU computation.
