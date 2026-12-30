# Predict the post-conditioning twelve-lead ECG for a latent denoiser

A research bench records ten paced beats at each of five consecutive visits. A final conditioning interval ends without a recording. Predict the clean anatomical simulator state at that instant and use it to supervise the supplied latent decoder. Rate adaptation continues between visits. Breathing moves a chest electrode strip, channels disconnect and the limb wiring can change. The target includes the disconnected leads.

Implement causal calibration in `/workspace/utils/calibration.py` and repair the decoded-state and spectral objectives in `/workspace/utils/simulator_trainer.py`. Each visit's estimate is committed and used for training before the next panel arrives.

Read `/workspace/CONTRACT.md` for the physical laws, interfaces, budgets and binary score. Submit both modules in place. The local `python3 smoke.py` checks shapes and autograd only and also runs on the starter. All data are simulated.
