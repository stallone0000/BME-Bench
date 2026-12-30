"""Fixed replay entry point for the paired phantom."""
import sys
import numpy as np
from water import initial, source, N, K, STATE, PATHS
from rates import mass_action_rates
from unit_cell import UnitCell, _make_chunks
from ode_functions_solver import advance

def replay(record):
    d = np.asarray(UnitCell().reconstruct(record), dtype=float)
    w, g = record['width'], record['gap']
    if d.shape != w.shape or not np.isfinite(d).all() or d.min() <= 0:
        raise ValueError('pulse vector')
    lengths = np.column_stack((w,g)).ravel()
    bounds = np.r_[0., np.cumsum(lengths)]
    chunks = _make_chunks(bounds, [True,False]*len(w), [None]*len(lengths))
    y = initial(record['target'],record['ph'])
    states, flux, instantaneous = [], [], []
    for j,c in enumerate(chunks):
        i = j//2
        prod = source(record['let'], d[i]/w[i] if c.beam_on else 0.)
        y, amount = advance(y.copy(), lengths[j], prod)
        y, amount = np.asarray(y,float), np.asarray(amount,float)
        if y.shape != (N,) or amount.shape != (3,):
            raise ValueError('span result')
        states.append(y.copy())
        flux.append(amount.copy())
        instantaneous.append(1e6*(PATHS @ mass_action_rates(STATE.to_full_molar(y),K)))
    return dict(dose=d, state=np.array(states), flux=np.array(flux), speed=np.array(instantaneous))

if __name__ == '__main__':
    with np.load(sys.argv[1],allow_pickle=False) as data:
        results = replay(dict(data))
    np.savez(sys.argv[2], **results)
