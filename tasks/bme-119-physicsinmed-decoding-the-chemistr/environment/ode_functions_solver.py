"""Water-only ODE core, adapted 2026-12-30. LGPL-3.0-only."""
from rates import mass_action_rates, mass_action_derivatives
from water import STATE, K, S, N

def derive(t, y, production):
    y_full = STATE.to_full_molar(y)
    dydt = S @ mass_action_rates(y_full, K)
    return 1e6*dydt + production

def jacobian(t, y, production):
    return S @ mass_action_derivatives(STATE.to_full_molar(y), K)[:, :N]

def advance(y, seconds, production):
    """Return the end state and the three turnover increments for one span."""
    raise NotImplementedError
