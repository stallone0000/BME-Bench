Restore paired pulmonary angiography measurements in the vascular graph package under `/workspace`. Two contrast passes sample the same arterial tree. Respiratory displacement, changing blood enhancement and transient filling defects make direct peak measurements unreliable. A proximal error can change the obstruction assigned to an entire downstream territory.

Extend **both** `vn_g.py` and `scores.py` below their extension markers. The first stage supplies coherent axial offsets for the line graph. The second receives the aligned observations and reconstructs a field of transverse clot fractions. The existing pipeline converts this field into thrombus volume and anatomical obstruction indices. You may add local Python helpers. Preserve the fixed code and public interface.

Read `CONTRACT.md` for coordinates, observation assumptions, physical constraints, metrics and acceptance limits. Run `python3 smoke.py` to check the interface. The example has no accuracy target. The verifier imports the package directly and evaluates previously unseen synthetic trees offline on CPU. No external data, training or network access is required.

These are engineering phantoms for biomarker recovery. Do not assign patient risk or recommend treatment.
