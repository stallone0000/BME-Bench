# Recover enhancement in a sparse cone-beam scan

A subtraction scan of a small vascular region contains only a few post-contrast views. The pre-contrast projections are available in nominal geometry. Between the two acquisitions the detector moved and its response changed. Thin branches and focal uptake can be obscured by residual bone edges, bad pixels and photon noise.

Extend the reconstruction system in `/workspace`. Implement `EncoderV_mv.calibrate` in `encoder.py` and `PointDecoder.reconstruct` in `point_decoder.py`. Deliver clean, registered enhancement projections and the 3D increase in linear attenuation. Both outputs are evaluated. The fixed model combines pixel and voxel features between your two stages.

Read `CONTRACT.md` for the acquisition model, edit boundaries, metrics and limits. Use `python3 smoke.py` for a shape and range check. The evaluation is offline on CPU. Your implementation must run directly from the two edited files without setup, external data or network access.
