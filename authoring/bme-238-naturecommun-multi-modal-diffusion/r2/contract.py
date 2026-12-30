from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
s=s.replace('## Planning','''## Technical calibration

The service receives one cell at a time. Before the paths exist it calls
`Profile.calibrate(history, monitors, sd)` exactly once on that cell. No later controls, other cells, biological features, noise draws, schedule or block are available at this point. This commitment is irrevocable. Each cell has its own independent control series. No state may pass between cells. There are also isolated method probes, so planning must work without a prior calibration call.

All real tensors in this contract are finite CPU torch.float64. Paired arrays place RNA first and ATAC second, each with 24 coordinates in the corresponding encoder space. Offsets are additive in the units of the unnormalized embeddings. A control residual is an instrument measurement minus its known reference, expressed in those units.

* `history` has shape (128,2,24). Rows run oldest to newest. Each row measures a different technical offset.
* `monitors` has shape (2,2,24). Its two replicates measure the **same** new offset affecting this cell.
* `sd` has shape (2,) and gives the ordinary monitor noise SD per assay.
* Return one tensor of shape (2,2,24). Slice 0 estimates the shared offset S on both assays. Slice 1 estimates the combined assay-specific offset P on both assays. Return offsets with their observed sign. Omitting this method means a zero estimate for both components.

### Measurement model

These are synthetic instrument challenges. Within one instrument setting, each offset is the sum of 5–7 latent mode vectors multiplied by fresh independent zero-mean Gaussian amplitudes of SD 0.52. The offset S uses 2–4 shared modes. Each shared mode has unit norm over all 48 coordinates, with 35–65% of squared norm in RNA and the rest in ATAC. The offset P uses 1–2 private modes per assay, each with unit norm on that assay and zero on the other. Within each assay, all nonzero directions are mutually orthogonal and randomly oriented. The number of modes is hidden. The directions change together once, after 32–80 historical rows inclusive. Counts of modes stay fixed. The monitors and incoming cell use the final setting.

Independent Gaussian measurement noise has mean zero and SD 0.006 for history or the indicated SD (0.016–0.029) for monitors. Independently, an entry can also receive a gross additive error drawn from a zero-mean Gaussian of SD 0.43. The unknown probability is 4.5–7.5% per monitor entry and eight percentage points higher for history. Neither type of readout error is added to the cell itself.

For a hidden paired biological embedding Z, the measured embedding is Z + S + P. Subtract both returned offsets from that measurement to obtain the sparse service's starting embedding. The dense reference starts at Z. The service constructs paths independently using the frozen corruption and normalization described above, with the same schedule and the same Gaussian draw in both versions of each modality. No rescaling or centering of the predicted offsets occurs before subtraction. Nonfinite paths fail.

## Planning''')
s=s.replace('They come from separately embedded','They are generated after correction from separately embedded')
s=s.replace('Both start at the same bases.', 'Its base rows are the hidden clean paths, including in the feedback subtraction and both fixed lanes. The sparse run uses its own corrected bases throughout.')
s=s.replace('The minimum incidence is waived for N=8 only.', 'For N=8 the minimum incidence is one.').replace('Execution probes use B=T or B=3','Execution probes use B in {1,2,3,5}').replace('The service checks changed projection signs, exact reproducibility','The service checks changed live parameters including projection signs, exact reproducibility across instances and workers, batch permutations and single-row consistency (absolute tolerance 1e-12)')
s=s.replace('The public smoke uses','Path probes include random, constant and zero vectors, lengths 8, 12 and 24 and schedules of 2–5 levels including endpoints. Step indices are CPU torch.int64. The public smoke uses')
s=s[:s.index('There are 12 cohorts')]+'''There are six equally weighted instrument regimes of 160 cells each. Each includes two biological panels of 80 cells each. The challenge covers balanced and asymmetric readout precision, shared-heavy and private-heavy drift and simultaneous stress. Panels vary count depth, chromatin accessibility, cell mixtures, coupling, signs and schedule. The regime and panel labels are hidden.

Define e=Y−Y* and d=D−D*. RMS is the square root of the arithmetic mean of squares over all indicated entries, concatenating arrays for multiple arguments. Compute six errors per cell. Hats denote estimated offsets. Response and sensitivity include all five levels, all three lanes and all features of both assays.

| Measure | Error |
|---|---|
| Shared drift | RMS(Ŝ − S) |
| Private drift | RMS(P̂ − P) |
| Response | RMS(e[R], e[A]) / 0.8 |
| Sensitivity | RMS(d[R] / abs(cR), d[A] / abs(cA)) / 0.8 |

'''+s[s.index('**Conditional contrast**'):]
s=s.replace('Each cohort has','Each biological panel has')
s=s[:s.index('Average each per-cell')]+'''Average each per-cell error arithmetically within each regime. Pooled is the arithmetic mean of the six regime means. Worst is their maximum separately for each measure. Reward is 1.0 exactly when all requirements hold and every pooled and worst value is ≤ its ceiling without rounding. Otherwise it is 0.0.

| Measure | Pooled ceiling | Worst regime ceiling |
|---|---:|---:|
'''
p.write_text(s)
