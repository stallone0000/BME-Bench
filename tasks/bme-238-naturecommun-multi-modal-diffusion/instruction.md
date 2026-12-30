# Calibrate and compress paired single-cell diffusion profiles

A profiling service compares joint RNA and chromatin trajectories with two conditional runs. Paired technical controls reveal a mix of shared and assay-specific drift. The instrument has changed during the control series. Two noisy monitors accompany each incoming cell. Estimate the two drift components before the service constructs the cell's paths.

One cache entry must cover both attention directions, every noise level and all three runs. Earlier responses feed back into later inputs. Preserve the states, local sensitivities, conditional differences and decoded assay profiles after calibration.

Implement `Profile.calibrate` and `Profile.plan` in `/workspace/diffusion.py` and `Cell.sparse` in `/workspace/cell.py`. The complete interface and scoring rules are in `/workspace/CONTRACT.md`. Work offline on CPU and leave the implementation in the workspace. Run `python3 smoke.py` for a small interface check.
