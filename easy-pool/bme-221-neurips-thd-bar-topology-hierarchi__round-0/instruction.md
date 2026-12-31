# Recover EEG during intermittent multichannel telemetry

A scalp recorder streams one-second packets. Bank outages, moving electrical pickup and variable contact noise obscure the underlying rhythms. Reconstruct all 90 channels, including silent links, without waiting for the next packet.

Implement the streaming encoder at the end of `/workspace/model/norm_ms_quantizer.py`. Return calibrated source-token distributions and rhythm amplitudes. The receiver synthesizes the clean signal from those distributions using its fixed multiresolution decoder.

Read `/workspace/CONTRACT.md` for the signal model, interface, physical constraints and scoring. Preserve the decoder and cap geometry. Run `python3 smoke.py` in `/workspace` for a single interface check. Work offline on CPU.
