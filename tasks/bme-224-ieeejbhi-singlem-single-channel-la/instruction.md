An EEG recorder sends one sparse packet to two clients whose analysis windows start 375 ms apart. The clients can use opposite electrode conventions. Intermittent digital offsets and changes in the relative gain of interleaved sample lanes are unmarked. Preserve the pre-fault waveform and each client's frozen features for either polarity, including through genuine transients.

Implement the differentiable two-grid receiver in `model.py` and the transmitter in `adapter.py` in /workspace. Retain the supplied CUDA encoder and state. Each offline segment has a limited payload and the encoder has a per-call evaluation budget.

Read `CONTRACT.md` for the observation model, interfaces, accounting rules and acceptance criteria. `python3 smoke.py` checks the interface on one simple input.
