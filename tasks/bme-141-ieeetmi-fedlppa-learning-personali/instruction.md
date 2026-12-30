# Restore the retinal contour client

A multicenter fundus service has resumed from a checkpoint. Each site has a different camera and a different amount of annotation. Its two segmentation heads disagree near vessels and the edge of the cup. Correcting each edge independently can turn scanner displacement into apparent loss of neuroretinal rim.

Complete `calibrate` and `refine` in `/workspace/decoder.py`. Deliver a site-specific pair of bounded calibration tensors and signed subpixel corrections for the optic disc and optic cup. Both contours must respect every marked pixel, remain nested and stay within the correction budget. The server and feature extractor in `context.py` are frozen.

Read `/workspace/CONTRACT.md` for the numerical contract, acquisition model and all acceptance criteria. Work offline on CPU with the installed Python stack. Run `python3 smoke.py` in `/workspace` to check the interface. The smoke check does not score accuracy. Evaluation calls the client directly on independent site batches. No command-line segmentation output or saved model is needed.
