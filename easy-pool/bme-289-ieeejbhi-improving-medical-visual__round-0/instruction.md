# Ground uncertain findings in chest subtraction images

A radiography lab has paired calibration scans and structured reports, but no observation masks or reliable registration between the reporting and detector frames. A new report can describe opacity that has resolved, and the subtraction image can show unrelated changes. A match in the right lung alone is insufficient.

Complete the two extensions in `/workspace/encoder.py` and `/workspace/alignment.py`. From report data alone, recover spatial relationships between patches in held-out calibration studies. For other studies with images, ground the individual sentences, quantify the attenuation they explain and withhold support for absent findings. Preserve sentence identity even when several observations occupy the same side of the chest.

Read `/workspace/CONTRACT.md` for the interface, phantom conventions, fixed readout and acceptance limits. You may add local modules. Work offline on CPU with the installed packages. Run `python3 smoke.py` in the workspace for a shape check. The score requires both pooled accuracy and consistency under every acquisition condition.
