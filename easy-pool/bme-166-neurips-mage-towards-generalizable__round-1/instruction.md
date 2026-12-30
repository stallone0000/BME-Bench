# Restore a streaming scalp EEG recording

A 19-lead recorder loses bursts of voltage samples. Its second radio sends selected neural features of a predictive signal. Electrode loading and timing change during acquisition. The predictor uses earlier recordings, and the receiver gets one four-second epoch at a time. Restore each epoch before the next arrives. Preserve transient shape, ongoing rhythms and the response of the installed encoder.

Implement `MultiScalePatchEmbedding.recover` below the receiver marker in `/workspace/backbone.py`. You may add Python helpers in the workspace. The verifier calls the method directly on the frozen instrument. Read `/workspace/CONTRACT.md` for the measurement model, stream lifetime, scoring and resource limits. Run `python3 smoke.py` for one interface check. Everything needed is installed locally.
