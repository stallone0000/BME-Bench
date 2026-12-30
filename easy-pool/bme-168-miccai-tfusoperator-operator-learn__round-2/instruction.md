A transcranial focused ultrasound bench uses a frozen neural operator for individual sectors. Its coupling pads reseat and relax. Between drive blocks, an internal controller adjusts the array using the thermal history of the focal volume. A lagging hydrophone captures only part of each transition. An optical bridge measures pad deformation but loses its phase reference at each scan.

Extend the existing Python modules in /workspace/models to register the skull and free-field regions, commission the array and reconstruct the settled three-dimensional pressure fields online. Each prediction is final and contributes to the thermal map. Keep the supplied neural operator and weights frozen.

Read /workspace/CONTRACT.md for the complete physical model, interfaces, streaming rules and acceptance limits. Run python3 smoke.py from /workspace for a commissioning interface check with dummy readings. Evaluation uses separate synthetic bench phantoms on CPU.
