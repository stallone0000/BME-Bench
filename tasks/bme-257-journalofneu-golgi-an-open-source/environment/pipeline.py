import numpy as np
import steering
import selectivity


def run(study):
    bank, offsets = steering.load_af(study['xyz'], study['lengths'], study['ve'])
    mix, gain, state = steering.calibrate(bank, offsets, study)
    peak = steering.drives(bank, offsets, mix, gain, study['pattern'])
    rho, tau = selectivity.excitability(peak, study, state)
    return dict(mix=mix, gain=gain, rho=rho, tau=tau)


if __name__ == '__main__':
    import sys
    from pathlib import Path
    folder = Path(sys.argv[1])
    for source in sorted(folder.glob('input*.npz')):
        with np.load(source, allow_pickle=False) as d:
            out = run(dict(d))
        np.savez(folder / ('out'+source.name[5:]), **out)
