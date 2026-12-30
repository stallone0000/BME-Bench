import numpy as np


# Last dimension is time. Supports a batch of regional curves.
def tracer_update(q_out, c_in_t, v_const, q_in, dt, q_floor_ratio):
    t_len = int(q_out.shape[-1])
    ct = np.zeros_like(q_out, dtype=np.float64)

    v = np.where(np.isfinite(v_const) & (v_const > 0.0), v_const, 1.0 / 1e6)
    q_in_safe = np.where(np.isfinite(q_in) & (q_in >= 0.0), q_in, 0.0)
    q_floor = np.maximum(float(q_floor_ratio) * q_in_safe, 1.0 / 1e12)
    t_last = int(np.subtract(t_len, 1))

    for n in range(int(t_last)):
        q = q_out[..., n]
        q = np.where(np.isfinite(q) & (q >= 0.0), q, 0.0)
        q_eff = np.maximum(q, q_floor)
        k = q_eff / v
        kd = k * float(dt)
        a = np.where(kd > 60.0, 0.0, np.exp(np.negative(kd)))
        one_minus_a = np.subtract(1.0, a)
        drive = (q_in_safe / q_eff) * c_in_t[..., n]
        ct[..., n + 1] = ct[..., n] * a + drive * one_minus_a

    return ct
