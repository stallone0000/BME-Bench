# Track masked EEG responses across a replay session

An electrical head phantom replays the same bank of cortical responses through a masked EEG instrument. Contact loading changes between triggers. Eye and muscle drives leave a decaying voltage on the cap. Some compressed lines fail, and the remaining lines have correlated noise.

Calibrate the frozen sensor and recover the current cortical and nuisance coefficients before each new trigger. The verifier calls your three methods directly in sequence. Each return is final.

Read `/workspace/CONTRACT.md` for the measurement model, interfaces, limits and scoring. Complete the extensions in `stripes.py` and `instrument.py`. You can add Python helpers. Keep the protected instrument and `bench.py` intact. Run `python3 smoke.py` for a small interface check. Submit your changes in the workspace. The task runs offline on CPU with synthetic engineering phantoms.
