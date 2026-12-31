# Calibrate a contactless pulse sensor under changing optics

A camera streams tracked facial color measurements to a monitor. Its low-power readout must use one fixed spatial and color projection during the next exposure. You can calibrate from the preceding unlabeled exposure. Lighting, tracking and camera response can change, and earlier conditions can recur. Brief color jumps in the preview may come from transmission errors or from unstable tracking that persists into the next exposure. Preserve pulse amplitude and spectral shape while rejecting illumination, motion and sensor noise.

Complete the editable regions of `/workspace/utils/util.py` and `/workspace/trainer.py`. Your evidence builder and online update are part of the supplied adaptation engine. It applies a further residual correction before the projection goes live. Both the engine and your per-stream memory persist between calibrations.

Read `/workspace/CONTRACT.md` for the signal model, interfaces, scoring and limits. Run `python3 smoke.py` in `/workspace` to check the interface. The smoke test says nothing about accuracy. Work offline on CPU. Leave the solution in the two source files.
