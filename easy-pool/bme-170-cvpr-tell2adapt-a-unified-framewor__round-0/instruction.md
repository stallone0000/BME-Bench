# Recover a ventricular wall through a cardiac cycle

A segmentation service has moved to a new cardiac MR acquisition protocol. Its short-axis predictions sometimes follow a convincing second cavity. Even when they stay on the correct ventricle, small contour shifts can create spurious contraction or obscure a locally thin wall.

Extend the existing component processor in `/workspace/component.py`. Implement `ComponentRefiner.associate` and `ComponentRefiner.delineate` below the extension marker. The service needs a single left-ventricular track and nested endocardial and epicardial contours at every phase. Work from the available image cine, component observations and prediction maps. No training data or network access is available.

Read `/workspace/CONTRACT.md` for the interface, coordinate system, anatomical constraints and all acceptance limits. Keep the supplied analysis and driver intact. Put your implementation and any helpers in the editable section. Run `python3 /workspace/smoke.py` to check the interface. It does not assess segmentation accuracy.
