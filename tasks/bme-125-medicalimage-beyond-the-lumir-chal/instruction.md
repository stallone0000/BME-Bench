# Bidirectional brain MRI registration

Repair and extend the 3D registration engine in `/workspace`. The system receives two structural MR volumes on the same physical grid. It must estimate a dense transformation from image evidence alone and support label propagation and quantitative morphometry in both directions.

Correct the spatial sampler in `geometry.py` and implement the velocity estimator in `registration.py`. The existing integrator consumes your estimate. Preserve the public interfaces and the integrator. You may add local helper modules. A standalone command or saved prediction file will not be used.

Read `/workspace/CONTRACT.md` for the tensor convention, evaluation domain, operator checks, error definitions, and all acceptance limits. The registration must preserve orientation everywhere tested, including outside brain tissue. Every individual case and the suite as a whole must pass.

Run `python3 smoke.py` for an interface check. The smoke test accepts the starter and gives no indication of registration quality. Work offline on CPU using the installed software. Leave your implementation in the workspace.
