# Recover electrical beats during receiver switching and drift

A programmable cardiac phantom drives two chest vibrations per beat. Its electrical trigger trace is missing. A contactless sensor acquires displacement at 50 points in successive epochs. Receiver banks switch without notice and drift across each epoch. Reflections can overlap the next beat, and the mechanical response depends on the phantom's previous contractions and beat intervals. The recorder must commit the beat times and shape controls for each epoch before the next one arrives.

Implement the two inference heads below the edit markers in `/workspace/nets/decoder.py` and `/workspace/nets/ODE_solver.py`. A fixed PQRST readout renders the resulting electrical cycles and continuous ECG across the epoch boundaries.

Read `/workspace/CONTRACT.md` for the calibration, drift, disturbance, streaming protocol, edit restrictions and acceptance criteria. Use the installed offline CPU stack. Run `python3 smoke.py` from `/workspace` to check the interface.

This exercise uses simulated signals only. It has no diagnostic validation.
