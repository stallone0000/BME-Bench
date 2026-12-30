# Recover interrupted EEG recordings

A scalp recorder sends two streams. The waveform stream loses bursts of samples. The other stream carries selected features of a smoothed copy of the recording, with unequal precision and occasional damaged packets. Reconstruct the original standardized EEG for offline analysis. Preserve short deflections, ongoing rhythms, and the response of the installed neural encoder.

Work in `/workspace`. Implement `MultiScalePatchEmbedding.recover` in the receiver extension of `backbone.py`. You may add local Python helpers. Keep the frozen instrument intact. The grader calls this method directly on new recordings. A separate application or a file of precomputed outputs will not be used.

Read `CONTRACT.md` for acquisition conventions, the receiver interface, and both sets of limits. Run `python3 smoke.py` for a single interface check. It does not estimate reconstruction quality. Everything needed is installed locally. Use deterministic CPU computation and stay within the stated resource limits.
