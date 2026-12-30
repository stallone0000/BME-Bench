# Recover the geometry of a swollen microscopy block

A two-channel microscope has imaged the same gel-mounted tissue twice. Global magnification and pose have already been removed. Local swelling, uneven staining and axial sampling still distort measurements. A downstream analysis must transfer locations in both directions and estimate local strain without reversing tissue orientation.

Complete the registration engine in `/workspace/registration.py`. The imaging service holds the paired volumes on the GPU and supplies a dense image-matching differential at each acquisition scale. Your code controls the deformation throughout the run and supplies the reverse map. The service does not expose reference correspondences.

Read `/workspace/CONTRACT.md` for the call sequence, coordinate conventions, physical checks, error measures and acceptance limits. Implement both extension methods in the installed module. You may add local helper files. A separate executable will not be called. Run `python3 smoke.py` from `/workspace` for a small interface check. It says nothing about registration accuracy. Work offline and keep the computation deterministic.
