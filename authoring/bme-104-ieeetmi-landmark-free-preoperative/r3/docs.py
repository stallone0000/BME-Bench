from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('18 independent synthetic anatomy sequences of seven','20 independent synthetic anatomy sequences of six').replace('126 frames','120 frames').replace('0 through 6','0 through 5').replace('3 through 6','3 through 5').replace('The six hidden regimes each contain three','The ten hidden regimes each contain two').replace('126 epochs','120 epochs').replace('21 epochs','12 epochs').replace('seven epochs','six epochs')
s=s.replace('E is outside the returned motion basis and does not enter memory.', 'The submission has no separate channel for E. It does not enter memory. The same phases apply to both exposures and the midpoint.')
s=s.replace('The bed remains part of every midpoint evaluation.', '''The bed remains part of every midpoint evaluation.

A traveling displacement wave is coupled to the mechanical state. The initial phase vector φ has three unknown components in radians. The true phase at the next epoch is given componentwise by

    φ_next = φ + 2.1 + 0.55 concatenate([load, [pressure]]) + 0.60 w + 0.35 tanh(y[0:3])

All terms on the right use the current epoch. Phases differing by integer multiples of 2π are equivalent. The constants are dimensionless except for the resulting angle in radians. The evolution uses the true bed response even after occlusion. There is no phase reset within a sequence.

For material x ≥ −0.42, columns 10+j and 13+j of B equal 0.30 sin(6 materialᵢⱼ) and 0.30 cos(6 materialᵢⱼ) mm respectively along the positive j axis, zero in other components, for j = 0,1,2. At smaller x these modes include additional tissue motion. At epochs 3–5 every unoccluded first-hit triangle has all vertices at material x ≥ −0.42. Thus a single covered view cannot distinguish a change of phase from a change in these six coefficients. The previously exposed geometry and phase dynamics are part of the measurement model.''')
s=s.replace('These quantities, w, the residual phases and the midpoint transform may change at every epoch.', 'These quantities, w and the midpoint transform may change at every epoch.').replace('the six unit-amplitude sine and cosine fields of 6 materialᵢⱼ along the corresponding axis j,','only at epochs 0–2 the six unit-amplitude sine and cosine fields of 6 materialᵢⱼ along the corresponding axis j,')
s=s.replace('They exclude a free dilation or an unobservable combination of active modes.', 'They exclude a free dilation or a linear dependence among the listed fields at those hits. At epochs 3–5 the phase fields are already in the active span. The bounds do not guarantee uniqueness of nonlinear registration with unknown correspondences.')
s=s.replace('The clean reference uses P*','The same rasterization conventions apply to both exposures, with no padding or interpolation across rows. The clean reference uses P*')
s=s.replace('The scalar s0','Nominations are your choice, including in case of tied confidence. The scalar s0')
p.write_text(s)
p=Path('instruction.md')
p.write_text(p.read_text().replace('Its response depends on loading, motion during acquisition and relaxation across the sequence.', 'Its response depends on loading, motion during acquisition and relaxation across the sequence. A traveling displacement wave shares the visible shape of several tissue responses once the bed is covered.'))
