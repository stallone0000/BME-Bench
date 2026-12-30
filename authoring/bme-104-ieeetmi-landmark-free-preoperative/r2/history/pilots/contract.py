from pathlib import Path
task=Path('tasks')/Path(__file__).resolve().parents[1].name
base=Path('easy-pool')/(task.name+'__round-1')
s=(base/'environment/CONTRACT.md').read_text()
s=s.replace('five consecutive','seven consecutive').replace('90 frames','126 frames').replace('through 4.','through 6.').replace('Use only the current sequence and the supplied inputs.','Only supplied observations from the current sequence may inform the result. In-process state may persist between calls within a sequence. Epoch zero starts a new sequence.').replace('with one unknown positive multiplier in mm per unit','with a positive multiplier per exposure in mm per unit')
s=s.replace('| retention |','''| pressure | scalar float64 | Dimensionless signed pressure excursion relative to preload |
| line | H int64 | Exposure time τ of each row, alternating −1 and +1 in either order |
| retention |''')
s=s.replace('The mask marks first hits outside occluders before range dropout.', 'Each image interleaves two exposures. At each pixel the mask marks first hits at its row time outside occluders before range dropout. The registration target is the unobserved midpoint τ = 0. The cloud and target retain their measured row times and relative depths. Each exposure contributes at least 1,600 positive depths and exactly 400 descriptor samples.')
s=s[:s.index('The first 16 entries')]+'''The first 16 entries of c* form the vector f with components in [−1.1,1.1]. Write y for the final six entries. A three-component latent rate w describes intra-acquisition changes of the first three broad coefficients, with |wⱼ| ≤ 0.50. A three-component tissue relaxation state z starts at zero. In zero-based, half-open slice notation the dimensionless response law is

    u = concatenate([load, [pressure]]) + 0.56 w + 0.92 z + 0.24 tanh(f[0:3])
    y + 0.24 y³ = G @ u + 0.42 tanh(f[3:9] − h*[16:22])
    z_next = 0.74 z + 0.26 w

Powers and tanh are componentwise. G is an unknown 6 × 3 matrix fixed for the anatomy with absolute entries at most 0.70. The law describes truth only. The submitted commands directly determine the submitted shape and memory. The worker does not receive G, z or w. The rate affects the two exposures and the response law, but the memory update uses only midpoint coefficients. Loads have norm at most 1.25 and pressure has magnitude at most 1. The first two loads have unit norm and the absolute determinant of the matrix of their rows is at least 0.94. The 3 × 3 matrix with rows u at epochs 0, 1 and 2 has smallest singular value at least 0.58.

The last six response fields vanish where material x ≥ −0.42. The first three epochs expose the bed. At epochs 3 through 6 no unoccluded first-hit triangle in either exposure has a nonzero response in any of those fields. The bed remains part of every midpoint evaluation.

### Exposure geometry

At row time τ, the visible surface and all associated sample locations are determined by

    Rτ = Exp(τ ω) R*
    Xτ = X* + τ bulk[:,:,:3] @ w
    Pτ = Xτ @ Rτ.T + t* + τ v
    sτ = s* exp(τ γ)

Exp is the right-handed rotation given by a rotation vector in radians. The unknowns obey ‖ω‖ ≤ 0.022, ‖v‖ ≤ 1.75 mm, |γ| ≤ 0.020, and 0.7 ≤ s* ≤ 1.4 mm per unit. These quantities, w, the residual phases and the midpoint transform may change at every epoch. The sensor response, depth and descriptor equations below apply separately in each exposure. First hits are obtained by rendering Pτ with K at integer pixel centers. All scores and returned transforms refer to the midpoint.

'''+s[s.index('### Measurement uncertainty'):]
s=s.replace('    s* D =','    sτ D =').replace('The unknown multiplier s* is in [0.7,1.4] mm per unit. Each component of the unknown per-frame β','Each component of the unknown exposure-specific β').replace('At least 300 samples per frame','At least 150 samples per exposure').replace('For the m jointly reliable samples','Separately for each exposure, for the m jointly reliable and spike-free samples').replace('all 22 for e < 2','all 22 for e < 3').replace('(Uᵢ/Uᵢ,z) @ R*','(Uᵢ/Uᵢ,z) @ Rτ')
s=s.replace('Reference meshes satisfy these same geometric barriers.', '''The transition from the preceding committed object-space X to the current X must also preserve signed volumes. Use V as the preceding X at epoch zero. For each face let a,b,c be the preceding centered rows and d,e,f the current centered rows in the same order. Write [a,b,c] for the determinant of the three rows. Divide each of the following four values by T(V) for this face. Every quotient must be in [0.32,2.1].

    [a,b,c]
    ([d,b,c] + [a,e,c] + [a,b,f]) / 3
    ([a,e,f] + [d,b,f] + [d,e,c]) / 3
    [d,e,f]

These are the cubic Bernstein coefficients for linear interpolation in object space. The bounds apply to the coefficients themselves and ensure a positive signed volume throughout the transition. Reference midpoint meshes satisfy all these barriers. Exposure meshes satisfy the single-mesh barriers.''')
s=s.replace('90 epochs','126 epochs').replace('15 epochs','21 epochs').replace('five epochs','seven epochs')
s=s.replace('The clean reference uses P* and the submitted render uses P.', 'The clean reference uses P* and the submitted render uses P. Depth ties select the earliest face in F. Projected bounding boxes are expanded by 1e−7 pixel before integer clipping. Projected faces of zero area contribute no hits.')
s=s.replace('The runner copies regular','The models directory must be a real directory. The runner copies regular').replace('The runner checks the frame keys and array contents','The runner checks frame keys, array identities, shapes, dtypes and contents')
(task/'environment/CONTRACT.md').write_text(s)
