# Recover scalp EEG through contact changes and acquisition outages

An offline acquisition system keeps a noisy compact target and three impaired views of the same recording. The analog signal path can reverse polarity when the leads switch. Neural activity and motion can evolve together across several seconds, even when the entire source stream drops out. Recover the waveform, its uncertainty across patch boundaries and the joint timing of neural and contact changes.

Complete the existing extension points in `/workspace/model.py` and `/workspace/gaussian_diffusion.py`. The two stages run in separate processes. Only the compact code passes between them. The supplied reverse process converts your noise prediction into clean coordinates.

Read `/workspace/CONTRACT.md` for the measurement model, interfaces and acceptance limits. Run `python3 smoke.py` in `/workspace` for an interface check. No downloads, training data or checkpoints are needed.
