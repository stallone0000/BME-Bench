# Track the ventricular wall in a cine stream

A reader has traced the endocardium and epicardium on the opening frame of a short-axis cardiac MR cine. Carry those contours forward as each new acquisition arrives. The images contain partial volume and motion artefacts, and the automated outline proposals can drift. A plausible looking wall can still give a poor estimate of cavity area or regional motion.

Work in `/workspace`. Complete the decoder in `adapter.py` and adapt the read and replacement policies in `bank.py` inside their marked regions. The supplied engine handles the temporal image features, contour storage and one-frame clock. Use that engine and its bounded history. No checkpoints, training data or network access are required.

Read `CONTRACT.md` for the interfaces, geometric requirements and quantitative acceptance criteria. Run `python3 smoke.py` to exercise the interfaces. Leave the completed source in place. This is a synthetic imaging benchmark for software evaluation only.
