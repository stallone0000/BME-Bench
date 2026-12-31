Restore the ECG branch of a paired cardiac imaging pipeline in `/workspace`. Each site supplies a calibration bank of gated twelve-lead ECGs with corresponding short-axis cine contours. For the remaining ECGs, estimate the full endocardial radius field across a representative heartbeat. Cine measurements are withheld for those subjects.

The estimates must preserve chamber size, global emptying and regional motion. They also serve as embeddings for matching subjects and cardiac phases across modalities. A smooth average contraction can look plausible yet confuse subjects or flatten localized delays. Acquisition quality and the mix of phenotypes can change.

Implement the two missing stages in `form_ed_ed_patches.py` and `EmbeddingsReduction.py`. Read `CONTRACT.md` for the interface, coordinate conventions, physical constraints and grading rules. Work offline with the installed CPU stack. Run `python3 smoke.py` for an interface check. Leave both implementations in place for evaluation.

This is a simulated research benchmark. The area change of a single cross-section is not a volumetric ejection fraction.
