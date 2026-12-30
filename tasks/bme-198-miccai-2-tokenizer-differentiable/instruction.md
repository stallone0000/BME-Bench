A CT reporting workstation compresses a registered series of baseline, arterial, venous and delayed acquisitions. It retains two patch trajectories per selection slot. A peak enhancement register carries early contrast into later reads. Pooling before this register can merge structures that enhance at different times. A good answer on one phase can still misrepresent the course of enhancement.

Complete the extension points in `/workspace/codec/svr.py` and `/workspace/codec/tta.py`. Calibrate one shared multiscale memory for each series. Preserve the prescribed spatial and attenuation integrals, dense attention responses, enhancement curves and local query sensitivities. The readout must support reverse differentiation through the fixed packer.

Read `/workspace/CONTRACT.md` for the full specification. Work offline on CPU. You may add Python helpers under `codec/`. Run `python3 smoke.py` for a small interface check. The verifier calls the modules directly.
