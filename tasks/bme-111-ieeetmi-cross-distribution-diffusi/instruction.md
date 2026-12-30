# Causal reconstruction of paired CT sections

A fan-beam scanner alternates between adjacent sections during a baseline rotation and a shorter contrast study. Each exposure leaves residual signal on the panel. The energy spectrum and incident flux change during acquisition. Recover focal changes while separating tissue attenuation from detector drift and persistent channel bias.

Complete the reconstruction engine in `/workspace/leapCT.py` and `/workspace/detector.py`. These are the only submission files. The controller runs a fixed image prior after each update and commits the baseline result before releasing the second rotation. It also checks the linear projection and adjoint interfaces at each stage.

Read `/workspace/CONTRACT.md` for the acquisition equations, causal protocol, resource limits and score. Work offline and deterministically on CPU. Run `python3 smoke.py` in `/workspace` for a small interface check. This phantom study is for engineering evaluation only.
