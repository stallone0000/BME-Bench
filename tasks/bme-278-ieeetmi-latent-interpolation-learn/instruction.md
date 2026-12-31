# Recover a dense short-axis cardiac cine stack

Two segmented Cartesian MR acquisitions cover the same ventricular short-axis planes. Some shots are displaced, and the motion changes through the heartbeat. Only one plane in four was acquired. Reconstruct the measured cine planes and supply conditioning images and latent initial states for the embedded midpoint generator. Errors in the first set of generated planes propagate into the next set.

Work in `/workspace`. Implement `Volume.recover` in `models.py` and `CineInterpolator.forward` in `general.py`. You may add Python helper modules. Keep the rest of the engine intact. The grader runs both methods and generates the final dense volume with the supplied frozen model.

Read `CONTRACT.md` for scanner conventions, method signatures, numerical limits and scoring. Use `python3 smoke.py` to check imports and `python3 smoke.py --hooks` to check your interfaces. The smoke check has no accuracy target. Work offline on CPU. No external checkpoints or patient data are needed.
