# Restore a multichannel EEG recording

An acquisition system keeps a noisy compact target and three degraded views of the same recording. Its lead configuration can change during a recording. The timing of those changes and the neural activity both matter. Build a conditional noise predictor that preserves sharp activity, rhythm power and the spatial reference. Downstream users also need calibrated uncertainty for changes across patch boundaries.

Complete the two extension points in `/workspace/model.py` and `/workspace/gaussian_diffusion.py`. The existing signal codec and reverse process will execute your work. Only the compact representation crosses from the source stage to the target stage. The recording is available offline.

Read `/workspace/CONTRACT.md` for the physical model, interfaces, limits and scoring definitions. Run `python3 smoke.py` from `/workspace` to check the interfaces. It does not assess reconstruction quality. No downloads, external data or trained weights are needed.
