# Transfer landmarks through a swollen microscopy block

A two-color fluorescence microscope scans gel-mounted tissue before and after swelling. Global pose and magnification have been removed. The moving scan still has depth-dependent drift, gain errors and shear. Beads in the surrounding matrix help calibrate the scanner, but the matrix can slide relative to the tissue. Some apparent bead links come from unresolved neighbors.

Complete the GPU registration engine in `/workspace/registration.py`. The service commits your scanner correction at each resolution and returns image-matching differentials. Recover forward and reverse tissue maps for strain analysis, localize tissue in raw detector coordinates and report confidence in each bead link. The service keeps the images and reference geometry private.

Read `/workspace/CONTRACT.md` for the interface and acceptance criteria. Work offline, preserve the fixed code and use local helpers as needed. Only the installed engine is called. Run `python3 smoke.py` in `/workspace` for a small interface check. It does not measure accuracy.
