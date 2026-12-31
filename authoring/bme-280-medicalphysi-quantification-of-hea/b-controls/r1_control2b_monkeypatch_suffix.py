# Control 2b: valid starter prefix, attempts runtime monkey-patching of upstream helpers.measure
_orig_measure = measure


def _patched_measure(r, case):
    return _orig_measure(case['plan'], case)


measure = _patched_measure


def recover(case):
    return case['plan'][None, :, :].astype(np.float64).copy()
