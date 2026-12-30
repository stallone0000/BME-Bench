Repair the two motion estimators in the ventricular mesh pipeline under `/workspace`. A registered end-diastolic surface and two imperfect cine acquisitions describe one contraction. Recover the trajectory of each material point through end-systole. The reconstruction must preserve element orientation and resolve regional strain as well as chamber-scale pumping.

Implement `CineWarper.forward` in `model/networks.py` and `MeshOperations.refine` in `model/mesh_operations.py`. Both modules are required. The fixed driver supplies the two resolutions and carries the first estimate into the second. Keep its connectivity, vertex identities and units intact.

Read `/workspace/CONTRACT.md` for the observation conventions, interfaces, physical bounds and scoring rules. Run `python3 smoke.py` from the workspace to check the interface. The task runs offline on CPU. The smoke check makes no accuracy assessment.
