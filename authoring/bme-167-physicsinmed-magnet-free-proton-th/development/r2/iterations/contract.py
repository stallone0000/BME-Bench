from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('in Gy per unit weight','in Gy per unit transmitted fluence').replace('The slot and quantized weight requirements still apply.', 'This check uses the same heat-dependent transmission, slot ownership and quantized weights. Only the twelve acceptance cases are checked for charge feasibility.').replace('Positive range-shifter heat deposited per unit weight, in normalized heat units |','''Positive shifter heat deposited per unit **incident** fluence, in normalized heat units |
| beta | N × R | Transmission coefficient per heat unit, in [0, 0.35] |
| fill | N | Integer number of incident charge packets injected before the reservation |
| capacity | 1 | Positive integer packet capacity |''').replace('Small interface and physics probes may consist of pass 0 alone.', 'Small interface and physics probes may stop after pass 0 or pass 1.').replace('Dose and heat persist','Dose, heat and unspent charge persist').replace('is integrated fluence','is integrated incident fluence')
a=s.index('### Range-shifter heat')
b=s.index('## Unit column definition')
s=s[:a]+'''### Charge, heat and transmitted fluence

Start **each path** with integer charge Q = 0, heat H = 0 and previous deposition time u = 0. At each live slot perform the following physical updates in order, even if q = 0. Skip all updates at absent slots. Each path through a shared reservation inherits the same history up to and including that reservation.

1. Add fill[i] to Q. The new value must be at most capacity[0] **before extraction**. Subtract q = 8 w[i] from Q. The result must be nonnegative. Charge is measured in packets, each worth 1/8 incident fluence unit. Injections are nonnegative and at most capacity[0]. A positive injection occurs only at the first executed reservation of a pass. Injections may differ between observations. After the last live slot Q must equal **exactly zero**. There is no dumping, borrowing, clipping, inter-path transfer or unlisted refill.
2. For selected range index r and local Point time t, the absolute pulse end in ms is e = origin[i] + t + dwell[i]. Cooling, transmission and loading obey

        h = H exp(−(e − u) / 28000)
        F[s,i] = w[i] exp(−beta[i,r] h)
        H = h + loss[i,r] w[i]
        u = e

   Here h is the residual heat just before the lumped deposit. The calibrated transmission applies to the entire pulse. Only F reaches the phantom. The remainder is lost upstream with no return to the source. The calibrated heat load is proportional to incident fluence. The heat peak includes **every** post-deposit H, including the final one. No resets, extra waiting, or further transmission factors apply. Define F = 0 at absent slots.

These are prescribed simulation laws. Heat changes the normalization of delivered dose. It leaves the Point fields and unit columns unchanged. Neither timing nor transport receives a realized path.

'''+s[b:]
s=s.replace('Unit integrated weight corresponds','Unit transmitted fluence corresponds').replace('Each contribution includes both factors exactly once.', '''For table integral I and width σ at cumulative depth plus the offset, the sample contribution is

    2000 × fraction × volume_factor × I / (2πσ²)
        × exp(−((X − couch[i,0])² + (y − couch[i,1])²)/(2σ²)).

Sum the three contributions.''').replace('live[s,i] w[i] beams','F[s,i] beams')
s=s.replace('Every check must pass.', 'The reward is 1.0 if every check passes and 0.0 otherwise. Each acceptance path must satisfy the charge rules, even if all dose and heat limits are met.').replace('dose statistics and heat histories','dose statistics, packet balances and heat histories')
p.write_text(s)
