# Recover regional brain dynamics from a changing scalp montage

An EEG cap was calibrated during simultaneous functional imaging. A second recording has EEG only. Electrode contact, interference and neural state can all change between recordings. Recover each missing regional blood oxygenation frame from the preceding 16 seconds of EEG. The predicted trajectories must preserve both the full recording's connectivity and changes in coupling over shorter intervals.

Work in `/workspace`. Read `CONTRACT.md` for the signal conventions, calibration interface, fixed atlas and acceptance tests. Complete the editable portions of `spectral.py` and `model.py`. Keep the instrument above each edit marker intact. The evaluation calls these modules directly and derives all regional predictions from the returned drive pairs using the fixed instrument.

Use only the installed CPU stack. Each subject is independent. Processing must be deterministic, with no information from future EEG or other query windows. Run `python3 smoke.py` for a small interface check. This checks shapes and finite values only. There are no external recordings to fetch or prediction files to submit. This is a synthetic signal reconstruction study for research use.
