# Progressive 3D T1 synthesis

Complete a registered brain volume as three sets of phase encodes arrive. Each preview must preserve the acquired data. Its spatial uncertainty and synthesized anatomy condition the next acquisition. The current sampler misses fine structures and the training objective discards local risk.

Read `/workspace/CONTRACT.md` and update both `sampling.py` and `objective.py` in place. Keep the volume driver and Haar transform intact. Each preview has 32 shared service calls for the trajectory, reconstruction and risk memory. The evaluation checks each acquisition regime and pooled accuracy.

Run `python3 smoke.py` for an interface check. No training, downloads or external services are needed.
