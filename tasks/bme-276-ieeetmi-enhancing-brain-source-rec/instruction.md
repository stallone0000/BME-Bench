# Reconstruct evoked brain currents

An EEG research system must estimate the signed three-component current at every candidate brain location from individual evoked responses. The amplifier calibration is imperfect, electrodes can produce transient faults, and tissue conductivity is uncertain. A diffuse map can explain scalp voltage while missing the generator. A sharp map can lose orientation or peak strength.

Extend both stages of the existing volumetric reconstruction engine in `/workspace/EEG_forward_model.py` and `/workspace/unet.py`. Work below the edit markers. Return one spatial current map per event in the original head frame. Each batch comes from one recording session, with no chronological relation between rows.

Read `/workspace/CONTRACT.md` for the interface, physical assumptions, validity limits and quantitative acceptance criteria. Run `python3 smoke.py` from the workspace for a small interface check. It uses arbitrary tensors and says nothing about localization quality. The evaluation is offline and CPU-only. Leave your implementation in the two modules.
