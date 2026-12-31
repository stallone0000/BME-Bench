# Reconcile ECGs with detached reports

A signal archive has retained beat panels and structured interpretation fields, but lost the row links between them. Each export contains the same subjects in two orders. Acquisition artefacts, similar morphologies, missing fields and site-dependent reporting errors make a nearest-record join risky.

Complete the projection layer in `/workspace/utils_builder.py`. Return two arrays of calibrated physiological coordinates, one in each original order. The existing alignment engine will use them to recover the links. Preserve individual measurements and the relationships between subjects, including where two recordings are unusually similar. Both pooled and worst-site tests apply.

Read `/workspace/CONTRACT.md` for units, data conventions, API and acceptance criteria. Work offline on CPU. Run `python3 smoke.py` in `/workspace` to check the interface. It provides no accuracy feedback. This is a synthetic engineering exercise with no clinical use.
