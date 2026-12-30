A transcranial focused ultrasound bench has a frozen neural field predictor for individual sectors. Its hydrophone records magnitude only. The array changes after commissioning as its coupling pads move and relax. Short monitor scans capture the transition, with a lagging detector and unreliable triggers. Every committed prediction contributes to a running acoustic exposure map.

Extend the existing Python modules in /workspace/models to register both volumes, calibrate the array and track it online. Predict the settled three-dimensional pressure fields at every epoch. Keep the supplied neural operator and its weights frozen.

Read /workspace/CONTRACT.md for the complete physical model, interfaces, streaming rules and acceptance limits. Run python3 smoke.py from /workspace for a commissioning interface check with dummy readings. Evaluation uses separate synthetic bench phantoms on CPU.
