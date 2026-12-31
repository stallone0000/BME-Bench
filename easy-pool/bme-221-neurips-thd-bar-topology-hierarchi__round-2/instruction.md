# Recover EEG during intermittent multichannel telemetry

A scalp recorder streams one-second packets. Several interleaved amplifier lanes have lost their timing and range headers. A disturbance can upset both the readout and electrode contacts at once. Electrode contact changes alter how three interference monitors couple into the scalp leads. The coupling can drift or jump during outages. Impulses, moving pickup and missing channels obscure the underlying rhythms. Reconstruct all 90 channels on the original clock, including those with silent links. Return each estimate before the next packet arrives.

Implement the streaming encoder at the end of `/workspace/model/norm_ms_quantizer.py`. Return calibrated source-token distributions and rhythm amplitudes. Recover unexpected local patterns while preserving common ones. The receiver synthesizes the clean signal from those distributions using its fixed multiresolution decoder.

Read `/workspace/CONTRACT.md` for the signal model, interface, physical constraints and scoring. Preserve the decoder and cap geometry. Run `python3 smoke.py` in `/workspace` for a single interface check. Work offline on CPU.
