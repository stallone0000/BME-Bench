# Recover a pulse through motion and changing illumination

A contactless monitor exports a pulse estimate from each tracked facial region along with synchronized camera context. A head turn or lighting change can dominate several estimates at once. The downstream rate monitor sees only a stabilized single waveform. Its apparent rate can look plausible even when the waveform loses the reflected pulse or the monitor follows movement instead.

Extend the existing signal processor in `/workspace/series.py` and rate readout in `/workspace/post_process.py`. Recover the signed, standardized blood volume pulse, including changes in amplitude and shape, and estimate the local heart rate at every reporting time. Preserve the fixed processing path. Both waveform and rate quality must hold across recording conditions.

Read `/workspace/CONTRACT.md` for the two interfaces, measurement conventions, constraints and all scoring rules. Run `cd /workspace && python3 smoke.py` to check the interface. This check does not evaluate accuracy. Work offline on CPU. Only the code in the workspace is submitted.

This is a synthetic instrumentation benchmark. Use and redistribution are subject to the included LICENSE, including the restrictions in section 3.2.
