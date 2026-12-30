# Role B blind pre-check

**Needs Role A repair.** All 11 public checksums matched. No prohibited provenance was found in the public files. The institutional MIT notice is retained. The authorized physics-robotics arm64 image ran offline as UID 0. The fixed pipeline calls the real Windkessel and tracer models. The task passes the systems check.

## Missing acquisition constraints

CONTRACT.md lines 38–41, 87–89 and 117–125 give no envelope for detector sigma, pressure separation from equilibrium, or mixing strength. Lines 148–169 attach different ceilings to twelve order-only labels. No rule identifies which acquisition conditions each row should cover. For instance, assigning a Storage error of 0.006301 to row 9 passes that axis and assigning it to any other row fails. This affects independent fixture design even with the same solver and population. Withholding seeds and realized truth poses no such problem.

## Numerical counterexample

The private script b-controls/storage_bound.py uses seed 137, 36 strips of 32 regions, 60 samples, dt 1, reset [0.8, 1.2, 2.6] and the public forward functions. Independently choose each tau as 20 or 20.3 seconds with equal probability. Give the estimator all remaining truth including drift, motion and the input. The priors have no tau channel. Compare the two noiseless two-run local signals before mixing, retaining every frame. All response denominators are positive.

This experiment is more informative than one with symmetric time-varying nearest-neighbor mixing, e.g. each existing edge has weight 0.10 + 0.03 sin(n + run), absent edges zero. The symmetric stochastic mixing matrix M contracts Euclidean distance. One can simulate the mixed scanner from the noisy local experiment by applying M and adding independent Gaussian noise with covariance sigma²(I − MMᵀ), then adding nuisance effects and dropouts. These steps require no tau labels.

For equal Gaussian covariances and equal priors the minimum classification error is Φ(−D/(2 sigma)), where D is the Euclidean distance between the two signals. The posterior median minimizes absolute log loss, hence multiply that probability by log(20.3/20) and average over the regions. This gives an exact conditional expected lower bound for this population, including for a joint solver since the labels are independent. It is not a measurement of any withheld workload or a guarantee about every finite draw.

| sigma | Oracle | Strong baseline | Best possible expected Storage in easier experiment | Pool ceiling | Row 3 ceiling | Row 9 ceiling |
|---|---|---|---:|---:|---:|---:|
| 0.005 | unrun | unrun | 0.006300718738216 | 0.004292 | 0.002751 | 0.010169 |
| 0.010 | unrun | unrun | 0.006868998425438 | 0.004292 | 0.002751 | 0.010169 |
| 0.016 | unrun | unrun | 0.007084288796215 | 0.004292 | 0.002751 | 0.010169 |

At sigma 0.005 the lower bound exceeds 11 individual ceilings. The pooled comparison applies if the population is used across regimes. The example uses the illustrative smoke noise scale, without assuming it is the intended scale.

Run from repository root with the public image.

```bash
id=bme-137-miccai-hemopic-a-physics-informed
docker run --rm --network none \
  -v "$PWD/tasks/$id/environment:/work:ro" \
  -v "$PWD/authoring/$id/b-controls/storage_bound.py:/check.py:ro" \
  -w /work -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 \
  bmebench-base-physics-robotics:arm64 python3 /check.py
```

## Repair and verification scope

Provide a public regime design table keyed to the limits with calibrated noise ranges, pressure triples or bounded ranges, mixing bounds, and the associated tissue, injection and artifact severity ranges needed to reproduce each difficulty level. Keep random draws, seeds and answers private. Check independent draws for 15% headroom or revise ceilings. Explicitly set allow_internet = false in task.toml to make the intended offline setting clear.

The mandatory contract stop precedes verifier freeze. No solution files were read. No hidden suite, wrong controls or Harbor trials were run, so empirical oracle and baseline scores and runtime are unavailable. No manual verification image remained.
