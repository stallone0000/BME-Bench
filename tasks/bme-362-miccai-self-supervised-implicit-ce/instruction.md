# Recover sparse CEST scans in the reference frame

A spectroscopic MRI pipeline receives a reference image and a short sequence of saturation images. The head can move between acquisitions. Some readouts are incomplete, and faint shifted replicas can mimic metabolite contrast. Your downstream users need densely queryable normalized spectra and quantitative maps in a common anatomical frame.

Extend the existing reconstruction model in `/workspace/networks.py`. Implement `INR.fit_scan` to infer the spatial parameter field and frame translations from each scan. You may add helper modules in the workspace. The scanner and spectral operators are fixed. The verifier renders your field through those operators and checks withheld spectra, anatomical detail, pool amplitudes and reconstructed measurements. Both the pooled and individual acquisition limits apply.

Read `/workspace/CONTRACT.md` for the interface, conventions and grading rules. Run `python3 smoke.py` in the workspace to check the interface on one tiny scan. The smoke check gives no accuracy score. Work offline with the installed CPU scientific stack. Leave your implementation in the workspace.
