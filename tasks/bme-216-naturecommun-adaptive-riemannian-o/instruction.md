# Transfer landmarks through a swollen microscopy block

Two fluorescence stacks show the same gel-mounted tissue before and after swelling. Global pose and magnification have been removed. The second scan still contains stage drift and color-dependent offsets that vary with depth. Sparse bead links mix these effects with tissue motion and sometimes link the wrong beads.

Complete the GPU registration engine in `/workspace/registration.py`. At each resolution the service uses your scanner correction to acquire image-matching differentials. Your maps must support tissue strain analysis, localization in raw detector coordinates and transfer back to the first scan. The service keeps the images and reference geometry private.

Read `/workspace/CONTRACT.md` for the interface and acceptance criteria. Work offline, preserve the fixed code, and use local helpers as needed. Only the installed engine is called. Run `python3 smoke.py` in `/workspace` for a small interface check. It does not measure registration accuracy.
