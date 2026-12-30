from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
t=root/'tasks'/a.name
src=root/'easy-pool'/(a.name+'__round-1')
s=(src/'environment/CONTRACT.md').read_text()
s=s.replace('Paired line-scan palm reconstruction','Split-arm line-scan palm reconstruction').replace('a single raise.', 'a lone raise, pass or ellipsis.').replace('420 seconds','720 seconds').replace('600 seconds','1000 seconds')
s=s.replace('| `psf`','''| `power` | scalar | positive dose exponent |
| `offset` | 2,W | calibrated displacement of the long-wave arm, in rows |
| `strain`, `strain_sd` | W, scalar | return edge displacement readings and error standard deviation in pixels |
| `filter` | 100 | return path log transmission mode |
| `pilot`, `pilot_sd` | W, scalar | filter amplitude readings and error standard deviation |
| `glow` | 100 | nonnegative delayed-light sensitivity |
| `lag`, `survival` | scalars | per-visit and pause survival fractions of delayed light, both in [0,1] |
| `psf`''')
s=s.replace('The known differences between sweeps are included in their white spans.', 'White spans include the nominal throughput of each sweep. The return filter can drift downstream of the lamp monitors. G excludes that drift.')
p=s.index('The transfer D')
q=s.index('Background tissue',p)
s=s[:p]+'''Under a programmed oxygen sink the local oxygenated load decays exponentially with cumulative dose. True A₂ and E₂ are positive, E₂ ≤ A₂. The local loss goes entirely to the deoxygenated pool. At normalized time t in [0,1], with natural exponentiation and all tissue operations pointwise,

```
u(t) = t ** power
O(t) = A₂ (E₂/A₂) ** u(t)
P(t) = A + (A₂ − O(t)) (0,0,-1,1,0)
R(P) = exp(-basis @ P)                         per pixel, componentwise
I[n,y,x,:] = R(P(times[n,x])[y,x,:])
```

''' +s[q:]
p=s.index('The outward sample')
q=s.index('The detector has',p)
s=s[:p]+'''Two spectral arms sample the same exposure at different rows. The specimen also translates and stretches on return. At source column x and detector row y the continuous sampling row v is

```
r = y                                  for 0 ≤ k < 46
r = y + offset[n,x]                    for 46 ≤ k < 100
v = r + n (d[x] + a[x] (2r/(H−1) − 1))
```

For U[n,y,x,k] linearly interpolate I[n,:,x,k] at v after clipping v to [0,H−1]. Do not clip r first. All tissue loads are intensive. No amplitude factor accompanies stretching. The true return map has positive slope 1 + 2a[x]/(H−1). A positive d samples larger native row indices. The two hidden fields can vary smoothly with jitter and abrupt slips. `track` measures d with centered Gaussian noise of scale `track_sd` and possible contiguous biased readings. `strain` measures a with centered Gaussian noise of scale `strain_sd`.

The return filter changes transmission by exp(q[x] filter[k]). Its unknown amplitude q can vary smoothly with steps and jitter. The `pilot` measures q with centered Gaussian noise of scale `pilot_sd`. Gaussian measurement errors are independent. Only G and P are outputs. No motion or filter estimate is scored directly.

''' +s[q:]
s=s.replace(' G[x,k] *\n',' G[x,k] exp(n q[x] filter[k]) *\n')
p=s.index('Each contributing source')
q=s.index('Readout adds',p)
s=s[:p]+'''Each contributing source carries its own time, offsets and motion. G and the filter act at the receiving column.

Each detector row has a scalar delayed-light state Z in count units and a separate charge state C[k] for every band. Both start at zero. Visit n=0 in order x=0 through W−1. Then multiply C by `turn` and Z by `survival` exactly once. Visit n=1 in order x=W−1 through 0. At each visit, with row y fixed, all bands use the same pre-visit Z. The short-wave flux drives a saturable delayed response that affects subsequent visits.

```
m = sum(F[n,y,x,k] for k=0..45) / 46
C[k] = retention[k] C[k] + (1−retention[k]) (F[n,y,x,k] + glow[k] Z)
ideal[n*H+y,x,k] = dark_image[n*H+y,0,k] + C[k]
Z = lag Z + (1−lag) m / (1 + m/400)
```

''' +s[q:]
s=s.replace('affects C.', 'affects C or Z.').replace('There are six hidden instrument and tissue regimes with twelve independent pairs each. For each metric take the arithmetic mean of the twelve scalar pair errors within each regime. The pooled score is the arithmetic mean of the six regime scores.', 'There are four hidden regimes with 24 independent pairs each. Their principal stresses are long memory at turnaround, motion with tracker errors, chromatic mixing over fine vessels, and combined monitor and readout faults. Regime membership is withheld. For each metric take the arithmetic mean of the 24 scalar pair errors within each regime. The pooled score is the arithmetic mean of the four regime scores.')
(t/'environment/CONTRACT.md').write_text(s)
