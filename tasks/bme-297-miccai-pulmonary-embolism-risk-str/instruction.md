Restore paired pulmonary angiography in the vascular graph package under `/workspace`. A scanner shadow can cross unrelated vessels and appear in both contrast passes. Respiratory motion moves the anatomy through that shadow. A vessel may contain separated deposits, and a proximal error can change the obstruction assigned to an entire downstream territory.

Extend **both** `vn_g.py` and `scores.py` below their extension markers. The first stage supplies coherent axial offsets. The second receives aligned observations and reconstructs transverse clot fractions before blur. The existing pipeline derives regional and whole-tree thrombus burden from that field. You may add local Python helpers. Preserve the fixed code and interface.

Read `CONTRACT.md` for coordinates, observation assumptions, physical constraints, metrics and acceptance limits. Run `python3 smoke.py` to check the interface. The example has no accuracy target. The verifier imports the package directly and evaluates unseen synthetic trees offline on CPU. No external data, training or network access is required.

These are engineering phantoms for biomarker recovery. Do not assign patient risk or recommend treatment.
