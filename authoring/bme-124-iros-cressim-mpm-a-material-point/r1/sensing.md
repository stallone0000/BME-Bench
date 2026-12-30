### Bandwidth and exposure

The two reaction sensors share a switching bandwidth controller. At physical frame t a hidden bit bank[t] selects retention ρ = 0.12 for bit 0 or 0.47 for bit 1. The initial bit is fair. The calibration schedule alternates runs. Each run length is uniform over integers 3 through 8 that fit the remaining frames and leave either zero or at least three frames. The controller changes coefficients without clearing the filter.

For each scalar channel with raw physical output y, start z[−1] = 0. For the twelve reaction channels z[t] = (1 − ρ) y[t] + ρ z[t−1]. Marker channels use z[t] = y[t]. At each t a shared independent uniform fractional lag f = phase[t] in [0.02,0.48] gives clean exposure (1 − f) z[t] + f z[t−1]. Each source moment uses its own frame center. The filter runs at every physical frame, including during readout gaps. Exposure mixing, gain faults, drift and noise never feed back into z. Both schedules are stored by the rig for replay and omitted from the calibration log. The driver and `simulate` always return raw physical rows.

