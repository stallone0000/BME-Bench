# Recover a four-frame arterial angiogram

Repair the reconstruction pipeline in `/workspace/data.py` and `/workspace/model.py`. A scanner exports paired undersampled control and label data, a static vessel survey, and two independent calibration pairs. Recover the complex arterial signal on the acquisition grid at each delay.

The survey can move relative to the dynamic scan. Some small branches carry signal in only one modality. Intermittent readout failures can resemble real vascular detail after reconstruction. A convincing projection alone is insufficient because the downstream analysis also measures temporal changes and complex coil fidelity.

Work inside the supplied cascade interface. Keep `physics.py` unchanged. Read `/workspace/CONTRACT.md` for tensor conventions, allowed inputs and all scoring rules. Run `python3 smoke.py` from `/workspace` to check integration. It checks the interface only. The evaluator imports your modules directly and runs offline on CPU. Leave the implementation in place without installing dependencies or requiring a separate setup step.
