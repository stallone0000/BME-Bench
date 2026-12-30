# Recover paired CT slices from a drifting detector

A sparse fan-beam scanner acquires two adjacent sections on staggered angular grids. View-dependent charge sharing and persistent channel offsets distort the projection data. The tissue appearance can change between scans and small structures can change between sections. Smoothing away those differences is costly.

Complete the reconstruction engine in `/workspace/leapCT.py` and `/workspace/detector.py`. Your code must recover attenuation and detector calibration together, expose a matched forward and adjoint pair, and interoperate with the installed image prior over four refinement stages. Only these two modules are collected. A stand-alone executable or saved output will have no effect.

Read `/workspace/CONTRACT.md` for the acquisition model, array conventions, interface, physical limits and all scoring rules. Run `python3 smoke.py` from `/workspace` for a small interface check. It does not assess reconstruction accuracy. Work offline and deterministically on CPU. This is a phantom study for engineering evaluation only.
