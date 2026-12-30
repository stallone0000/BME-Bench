# Restore an EEG recording after automatic lead switching

A scalp recorder retains three impaired views and a noisy compact target. The front end integrates neural activity and motion during each burst. Its readings can reverse polarity and permanently transfer acquisition to another lead bank. Packet loss can hide both the trigger and the switch. Recover the scalp waveform, joint timing of the neural and contact changes, and uncertainty within and across consecutive seconds.

Complete the two existing class extensions in `/workspace/model.py` and `/workspace/gaussian_diffusion.py`. The extensions run in separate processes and share only the compact code and supplied calibration. The frozen diffusion engine converts your noise estimate to clean coordinates.

Read `/workspace/CONTRACT.md` for the full measurement and scoring contract. Run `python3 smoke.py` in `/workspace` for a minimal interface check. All recordings are synthetic. No downloads, training data or checkpoints are needed.
