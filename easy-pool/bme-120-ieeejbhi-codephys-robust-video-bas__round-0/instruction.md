# Recover a pulse from an impaired facial camera

Improve the two baseline methods in the optical measurement system in `/workspace`. The camera records ten seconds of synchronized RGB samples from aligned facial tiles and passive optical references. The instrument must recover the pulsatile absorption at each tissue tile and a single waveform on the original clock. A strong heart-rate estimate alone can still hide incorrect pulse timing, distorted upstrokes or a response to an illumination change.

Implement `WeightMapGenerator.measure` in `spatial.py` and `PulseCodec.estimate` in `pulse.py`. Edit only their marked regions. You may add Python helpers under `/workspace`. The calibrated readout is fixed. The verifier calls both methods and performs the final reconstruction independently.

Read `CONTRACT.md` for the measurement model, interfaces, scoring rules and limits. Run `python3 smoke.py` from `/workspace` for an interface check. The system must operate deterministically offline on CPU. No other submission entry point is used.
