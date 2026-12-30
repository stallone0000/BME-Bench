# Calibrate the twelve-lead beat prior

A paced ECG test bench needs a subject-specific beat model for supervising a latent denoiser. The capture system records noisy, intermittently disconnected leads. The trigger has a residual phase error. Both conduction and repolarization can change with the pacing challenge. A calibration has to predict clean beats at new settings, including weak atrial features and rapid ventricular transitions.

Complete `utils/calibration.py` and repair the training loss in `utils/simulator_trainer.py` under `/workspace`. The installed beat decoder, measurement model and frontal-lead kernel are available locally. The current training code compares derivatives against a fixed trajectory and omits spectral supervision. Its gradients can therefore misdirect the denoiser.

Read `/workspace/CONTRACT.md` for the acquisition model, interfaces, physical limits and binary scoring rule. Use `python3 smoke.py` for a shape and autograd check only. It also runs on the starter. Submit the working modules in place. This is an offline research phantom with no patient data.
