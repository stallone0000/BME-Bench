An EEG recorder has a fixed uplink budget. Its receiver uses a frozen per-electrode encoder, but two clients begin their analysis frames at different samples. Both must work from the same transmitted packet. Preserve the waveform, its fast activity and both clients’ contextual features.

Extend the existing CUDA pipeline in `/workspace`. Implement the differentiable two-grid receiver in `model.py` and the packet encoder in `adapter.py`. Keep the supplied weights and frozen inference code intact. The packet decoder is fixed. You have the complete, offline segment at acquisition time.

Read `CONTRACT.md` for the wire format, interfaces, error definitions and all acceptance limits. Run `python3 smoke.py` for an interface check. The smoke test does not measure transmission quality.
