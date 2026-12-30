A cardiac monitor must restore interrupted signals and synthesize missing modalities from optical pulse, arterial pressure and ECG windows. Each event pulse can leave the encoder recovering into the next gate. Backlogged transmissions perturb the sampled waveform. A gateway gets a delayed status bit and must predict whether a single extra radio slot could keep the diagnostic records from being lost.

Complete the CPU inference core in `/workspace/engine.py` using the frozen four-slot network. Deliver the calibrated paths and, at each beat, a joint distribution and a ten-beat forecast of first record loss under the specified reserve policy. Each response is final. You may add local modules.

Read `/workspace/CONTRACT.md` for the device specification, interface and acceptance limits. Run `python3 smoke.py` for a shape check. The grader imports your library directly. Work offline with the supplied parameters and synthetic device data. No training is required.
