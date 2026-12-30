# Recover subsurface liver motion

A surgical navigation team has a preoperative tetrahedral liver mesh and six partial surface scans acquired at known levels of a repeatable mechanical load. Different views expose different tissue. The scanner sometimes returns points from nearby objects. The team needs a single deformation estimate that predicts where internal targets move throughout the load cycle, including regions with little surface coverage.

Complete the C++ registration engine in `/workspace`. Implement the load model in `src/ForceModel.cpp` and the registration update in `src/ForceDrivenRegistration.cpp`. Shared definitions belong in `src/Model.h`. The existing engine assembles the elastic system, produces current surface correspondences and exports the final fields. Keep those components intact.

Read `/workspace/CONTRACT.md` for conventions, the editable interface and all grading requirements. Accuracy on internal targets, motion excursion, capsule geometry, tissue strain and the tail of the target errors all count. Every scan regime must also meet its own limits and preserve element integrity.

Run `python3 smoke.py` from `/workspace` to check the build and output interface. Leave your source changes in place. This is a simulation benchmark.
