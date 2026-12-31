A research pipeline tracks neck anatomy during adaptive radiotherapy. Each cone-beam acquisition must yield a registered skin surface before the next scan arrives. The neck can bend and twist inside a yielding thermoplastic mask. Detector artifacts can move independently of the patient. Some sectors have no usable image data.

Append a Python implementation of `recover(case)` to `/workspace/helpers.py`. Commit the current surface in planning coordinates. The pipeline uses this same surface for target clearance, mask gaps, neck area and longitudinal change. Earlier decisions cannot be revised.

Read `/workspace/CONTRACT.md` for the streaming interface, physical assumptions, resource budget and scoring rules. Run `python3 smoke.py` from `/workspace` for a minimal interface check. Work offline on CPU. These synthetic phantoms have no clinical decision authority.
