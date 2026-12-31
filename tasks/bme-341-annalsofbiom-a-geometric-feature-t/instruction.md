# Recover leaflet deformation through closure

A valve imaging team needs a material map from a segmented mid-diastolic atrial surface to mid-systole. A good fit to the systolic contour alone can hide large errors in tissue stretch. The acquisition supplies ambiguous block matches, a few traced landmarks and a segmented surface available through a local registration interface. Some echoes recur coherently at the wrong location.

Complete both stages in `/workspace/surface_mesh_analysis/registration.py`. Preserve the supplied registration engine and return the systolic coordinates of every reference vertex in material order. The evaluator uses the shell analysis module to measure areal and first principal strain, including errors in high-tension regions. Folded or implausibly distorted elements invalidate the reconstruction.

Read `/workspace/CONTRACT.md` for acquisition conventions, interfaces, scoring and acceptance limits. Run `cd /workspace && python3 smoke.py` for a small interface check. Work offline using the installed CPU stack. Only the registration module is submitted. This is a synthetic engineering benchmark.
