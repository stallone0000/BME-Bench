# Track a paced twelve-lead ECG prior through electrode changes

A research bench uses a subject-specific simulator to supervise a latent ECG denoiser. The subject returns for five paced acquisitions. The first has a verified cable layout. Later visits can have different limb connections, missing chest channels and changes in activation and repolarization. A drifting acquisition filter distorts the timing and amplitudes. The training target is always the clean response in anatomical lead order.

Implement the causal calibration in `utils/calibration.py` and repair the decoded-state and spectral objectives in `utils/simulator_trainer.py` under `/workspace`. Each visit's calibration is committed before the next capture and determines the guidance sent through the supplied decoder. Disconnected chest channels also count.

Read `/workspace/CONTRACT.md` for the dynamics, acquisition chain, state budget and binary score. Submit both modules in place. The local `python3 smoke.py` checks shapes and autograd only and also runs on the starter. All data are simulated.
