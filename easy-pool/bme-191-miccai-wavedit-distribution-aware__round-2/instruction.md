# Progressive 3D T1 synthesis with changing receive sensitivity

Complete a registered brain volume as three Cartesian acquisitions arrive. Each shot encodes the volume with a different receive profile. Every preview must retain all measurements so far. Its reconstructed anatomy and spatial confidence become inputs to the next preview.

Read `/workspace/CONTRACT.md`. Update `sampling.py` and `objective.py` in place and keep the driver and Haar transform intact. Each preview shares 32 model queries across all outputs. Both pooled accuracy and the worst preview in each regime count.

Run `python3 smoke.py` for an interface check. No training or downloads are needed.
