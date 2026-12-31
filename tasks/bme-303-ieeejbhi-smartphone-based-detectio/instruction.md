# Preserve respiratory events across microphones

A phone held against the chest records a short breath. Its second microphone hears the room and some of the same breath. A stethoscope recorded the same site a moment earlier. The recordings support an offline screening research pipeline with clinician review.

Repair two stages in the supplied code. Recover the phone contact signal without erasing wheezes or crackles. Then estimate the target statistics for transferring the phone's background acoustic character to the stethoscope example. Importing the phone's abnormal events into that example would confound its label.

Implement `Recording.recover` in `/workspace/util/dataset.py` and `FrequencyTransfer.estimate` in `/workspace/models/ast_ftms.py`. Read `/workspace/CONTRACT.md` for the acquisition model, exact scoring rules and permitted edits. The command `cd /workspace && python3 smoke.py` checks the interface only.

Work offline on CPU. The verifier calls the integrated pipeline directly. Deliver your edits in the workspace. All evaluation signals are synthetic.
