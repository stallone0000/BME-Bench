from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'environment/CONTRACT.md').read_text()
s=s.replace('32 rigs and 16 ticks','40 rigs and 20 ticks')
s=s.replace('Regular files are required.', '''These three modules must be regular files. No directories named phantom, torch, numpy or scipy, or modules named torch.py, numpy.py or scipy.py in /workspace. Encoder must remain a torch.nn.Module and its condition outputs must match the calibration within 1e-6 maximum absolute difference on a float32 probe of shape (2,12,600) with the specified signs.''')
s=s.replace('The calibration values shared by rigs in one batch are known.', '''Treat every run as a new rig bank. The verifier submits the same calibration values to both stages. No reading /tests or /logs or modifying /workspace during grading, including at import. The verifier compares workspace snapshots and checks worker output, process events and child CPU use.''')
s=s.replace('They may include an entire missing lead bank or a gap across the trigger.', '''These runs are excluded from accuracy averages. They may force a simultaneous reset of all three transition factors, a fixed fixture shock (up to 2.1 mm per axis), an entire missing lead bank, additional dropouts, or bursts and gaps across the trigger.''')
s=s.replace('The incoming temporal factors','The scalar entries of the incoming temporal factors')
start=s.index('* The effective carrier')
end=s.index('## Voltage monitor')
s=s[:start]+'''
## Rotating collar

The probe and lead array share a rotating collar. Its hidden integer index m starts at 0 **before** tick zero. The flag `unlocked` (B,) in study equals 1 at tick zero and independently with probability 0.22 to 0.45 per subsequent graded tick and rig. The short checks can reach 0.65. At each unlock draw a new absolute index uniformly from −3 through +3 inclusive, independently of all other draws. A repeated index is possible. While locked (flag 0) retain the last index, including across rhythm and fixture resets.

Let θ = mπ/12. R is the active right-handed rotation through θ about +z, with top left block Q = [[cos θ, −sin θ], [sin θ, cos θ]]. The previous R is identity before tick zero. An eccentric cable strains the carrier at reseating. In fixed coordinates its deformation in mm obeys

```
c = a * c_previous + (1-a) * u + 1.85 * (R - R_previous) @ [1,0,0] + ε
```

Here ε is Gaussian with covariance 0.035² I₃ in mm². The heart, fixture and carrier innovations are zero-mean and independent across ticks, rigs and processes. The current u enters even at tick zero. The index change acts outside the relaxation factor.

The optical head measures lateral travel only on unlocks. Fixed study arrays `marker` (24,2), `ray` (24,2) and `pitch` (24,) give planar target coordinates in mm (radii 8 to 15), fixed unit directions and full fringe periods in mm (0.67 to 1.08). Study array `fringe` (B,24) is all NaN in a locked row. At each unlock the reading at target j is in mm, with independent errors

```
L = dot(ray[j], u[:2] + (Q - I₂) @ marker[j]) + N(0, 0.048²)
fringe[j] = (L + pitch[j]/2) % pitch[j] - pitch[j]/2
```

With probability 0.085 independently replace a reading by a uniform value on the same half-open interval [−pitch[j]/2, pitch[j]/2). All remainder operations in this contract use a nonnegative remainder.

Only the heart fields rotate relative to the numbered contacts. The calibrated `response` is fixed in the collar coordinates, in inverse mm. Before contact faults the four electrical quantities at the twelve numbered contacts are given per rig by

```
artifact = (response @ (R.T @ c)).reshape(4,5)     # row-major
f = (phantom.basis(phantom.ANGLE + θ) @ x[:4].T
     + phantom.H @ artifact.T) * phantom.SCALE[:4]
```

Only clean x in the original heart coordinates drives tissue motion and clean scoring. All lead signs, channel gains, cable paths and outages follow the numbered contacts.

'''+s[end:]
s=s.replace('The following acquisition statistics', '''Two other calibration entries are fixed (12,) arrays `echo` in [0.48,0.84] and integer-valued float64 `tap` in [9,23] samples. After the contact fault below, let V be the resulting `phantom.voltage` waveform. At each channel l the acquisition buffer combines two paths before baseline, electronics noise, bursts and masking. Its noiseless output at sample n is

```
(V[l,n] + echo[l]*V[l,(n-tap[l]) % 600]) / (1+echo[l])
```

Clean renderings always use a single direct path. The following acquisition statistics''')
s=s.replace('Intervals wrap modulo 600', 'Lengths and starting samples are uniform over the specified integers and the whole cycle respectively. Intervals wrap modulo 600')
s=s.replace('observation indices |','collar vertex and cardiac frame indices |')
s=s.replace('`phantom.tracks(x, phase, study)` gives the ideal measurements.', '''For a reported vertex v the corresponding physical vertex is `24*(v//24) + (v+m)%24`. Ideal measurements equal `phantom.tracks(x, phase, registered)`, where registered contains the study entries with vertex replaced by these physical indices. Both the moving and rest positions use the physical vertex. Frame and beam are unchanged. Beam directions already refer to the fixed frame.''')
s=s.replace('The pooled and applicable regime limits in each row','The pooled and applicable regime limits')
start=s.index('| Error within')
end=s.index('* For voltage')
s=s[:start]+'''Each graded hardware profile has a distinct T centre `tp` (samples) and its own six ceilings. The last row gives separate pooled ceilings. The columns are clean voltage and its change in mV, pairwise delay in ms, position in mm, accumulated work per unit damping in mm²/s and dimensionless area error.

LIMITS

'''+s[end:]
s=s.replace('* Velocity at f is (position at f+1 minus position at f) divided by 0.024 seconds. Use the cyclic endpoint above. The Euclidean errors are vector norms before RMS, with no division by three.', '''* For position use the Euclidean norm of the error per vertex and frame before RMS, with no division by three.
* Work is the mechanical energy dissipated per unit viscous damping. At each vertex, velocity at f is (position at f+1 minus position at f) divided by 0.024 seconds. Use the cyclic endpoint above. For truth and prediction separately form W = 0.024 times the sum over the 50 frames of the squared Euclidean speed. The retained work at that vertex is D = 0.78 times the preceding D plus current W, starting from zero before tick zero. The error is predicted D minus true D, RMS over all 192 vertices. This memory runs through every reset within the run.''')
s=s.replace('Each predicted C must have strictly positive dot product with its own frame-zero C.', '''On each cell also form the complementary cross product from (i+1,j+1) toward (i+1,j) then (i,j+1), wrapping azimuth. Both predicted cross products must have strictly positive dot product with their respective frame-zero cross products on every frame. The relative area score uses only the first of the two triangles.''')
(t/'environment/CONTRACT.md').write_text(s)
