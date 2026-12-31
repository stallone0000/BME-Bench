An EEG recorder must send one sparse packet to two clients whose analysis windows start 375 ms apart. An intermittent offset in the digital acquisition path can corrupt short runs of samples. Its state is unavailable. Preserve the pre-fault waveform and both clients' frozen features, including through genuine transients. The receiver has no repair channel.

Implement the differentiable two-grid receiver in `model.py` and the transmitter in `adapter.py` in /workspace. Retain the frozen CUDA encoder and the supplied state. Each offline segment has a limited payload and a budget for encoder evaluations.

Read `CONTRACT.md` for the observation model, interfaces, accounting rules and acceptance criteria. `python3 smoke.py` checks the interface on one simple input.
