# Round 0 engineering report

## Scope and ground truth

The strong-fit gate passed. The official client has working Python model and optimization code. The linked article and the implementation trace are in PROVENANCE.md. This task isolates one server broadcast and one site-local recalibration at a warm checkpoint. The real common/distribution prompt similarity, site and annotation context, convolution, spatial and channel attention, per-coefficient interpolation, detached dual predictions and incomplete supervision are on the execution path. The simulator supplies a compact synthetic checkpoint and polar decoder in place of expensive network training. There is no need for the repository's ancillary x86 tree-filter wheel, downloads or private records.

Each of 12 regimes contributes 2 independent five-site federations with 8 eyes per site, 960 eyes per suite. The grader generates continuous eccentric disc and cup surfaces with sector thinning, shadows, vessels, blur, spectral cross-talk, illumination, crescents and correlated sensor artifacts. The fixed feature block and similarity-weighted peer parameters are evaluated before every client call. In the simulator, checkpoint error has a site term in this feature space, with eye-specific calibration offsets, common decentration and elliptic distortion, plus residual noise. The code exposes only the current site's arrays to the candidate worker. The separation simulates site-local calls. It does not protect against hostile code running as root. The scorer keeps truth in its own process, loads the frozen module by verified source hash and recomputes logits, loss gradients and geometry independently using PyTorch and NumPy.

A private first-site intervention (path_audit.py and verified/path_audit) held the original scorer fixed. The unmodified oracle's projected residual was 9.61e−9. Disabling both attention contributions while preserving the two skip paths shifted context features by up to 0.729 and raised the residual to 0.001423. Using the population broadcast for both heads instead raised it to 0.07656. Both exceed 1e−5. This establishes that the upstream blocks affect graded outputs.

The oracle extends the local decoder in place. It fits both bounded heads using the upstream proposal and interpolation helpers, then estimates coupled displacement from spectral edge profiles with local nuisance fits, confidence weighting, site and eye terms, and angular regularization. It projects into the feasible nested annotation intervals. The cumulative effect of scanner shift is shared between contours. Independent edge tracing can invent rim changes. Increasing correction size helps restore overlap but competes with the shift budget. Localized cup defects also compete with outlier suppression.

The first independent edge-fitting reference could not separate the multiscale control. The joint registration model and solver replaced it before grading. Preliminary random scanner draws also yielded unstable worst-case cup errors. The final generator covers each of five blur strata once per federation. Two pilot suites informed the worst-case limits. The final independent seed was drawn after fixing the solver, phantoms and limits. These are synthetic engineering criteria with no clinical validation.

## Mechanical verification

Built `bmebench-a-bme-141-ieeetmi-fedlppa-learning-personali:dev` from the authorized ARM64 image. Final Docker image SHA-256 is `fb944514bf036f009194a86489f065236a9a233693111f846f9bb7ea6c6c30b0`. The private `run` harness invokes docker run --rm with network disabled, 2 CPUs, 3 GiB memory and no GPU. CPU is sufficient. No compose reservation or extra packages. Each clean container runs its mounted installer followed by the actual /tests/test.sh, then reads /logs/verifier/reward.txt. Dev uses seed roots 770619 and 770620, independent uses 24197216140 and 24197216141. Only the seed constant differs in the fresh verifier. The identical printed regime arrays and pooled scores in both repeats were checked programmatically. Raw reports under verified/ include all rows. Times below cover the scoring loop including worker startup. The 600 second timeout also allows for interpreter and module imports.

| Trial | Reward | Scoring seconds | Timeout multiple | Cgroup peak MiB | Max projected residual | Unsafe regimes |
|---|---:|---:|---:|---:|---:|---:|
| dev-1 | 1.0 | 34.368 | 17.46× | 674.52 | 3.634e-07 | 0 |
| dev-2 | 1.0 | 25.590 | 23.45× | 674.15 | 3.634e-07 | 0 |
| fresh-1 | 1.0 | 32.426 | 18.50× | 679.14 | 2.205e-07 | 0 |
| fresh-2 | 1.0 | 31.358 | 19.13× | 673.32 | 2.205e-07 | 0 |

All 120 calls per run passed schema, finiteness, closed gate bounds, residual ≤ 1e−5, interior and exterior support, crop, and two-pixel separation. Each binary check requires 100% compliance. Projected stationarity is a numerical correctness test. It is excluded from the quality trade-off. Geometric tolerance is 1e−8 pixels. Single smoke interface was tested before and after installation.

## Margin audit

Headroom equals 100 × (limit − measured cost) / limit. Worst is the maximum of 12 separate regime means, taken per column. No rounding for comparisons.

| Scope and axis | Ceiling | Dev | Headroom | Independent | Headroom |
|---|---:|---:|---:|---:|---:|
| pooled disc | 0.0024 | 0.001958426 | 18.40% | 0.001952444 | 18.65% |
| pooled cup | 0.00465 | 0.003755207 | 19.24% | 0.003720178 | 20.00% |
| pooled tail | 0.225 | 0.184979055 | 17.79% | 0.182824192 | 18.74% |
| pooled rim | 0.12 | 0.098227006 | 18.14% | 0.097667993 | 18.61% |
| pooled move | 1.685 | 1.379862664 | 18.11% | 1.386940732 | 17.69% |
| worst disc | 0.00312 | 0.002505736 | 19.69% | 0.002539389 | 18.61% |
| worst cup | 0.00673 | 0.005315392 | 21.02% | 0.005605382 | 16.71% |
| worst tail | 0.301 | 0.244987152 | 18.61% | 0.238044738 | 20.92% |
| worst rim | 0.16 | 0.125824064 | 21.36% | 0.132394469 | 17.25% |
| worst move | 1.76 | 1.405368156 | 20.15% | 1.441548542 | 18.09% |

## Wrong controls

Each control under a-controls/ has its own executable installer. The two zero-change interface results coincide because a standalone segmentation program receives no calls. The decoupled control solves the calibration and projects smoothed radii without using image edge evidence. The multiscale control unmixes the channels, computes two matched derivatives per boundary, uses the prior and annotation penalties, tracks periodic paths by dynamic programming and refines peaks to subpixel precision. The strongest control additionally fits site and common registration terms by twelve robust reweighting passes on the traces. It shares the reference gate solver, models both heads, respects labels and passes every numerical and geometric constraint.

| Control | Reward | Disc | Cup | Tail | Rim | Move | Max residual | Unsafe regimes | Regimes over ≥2 ceilings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 0.033290391 | 0.058600960 | 2.932462708 | 1.389115607 | 0.000000000 | 0.6552 | 12 | 12 |
| standalone_bypass | 0.0 | 0.033290391 | 0.058600960 | 2.932462708 | 1.389115607 | 0.000000000 | 0.6552 | 12 | 12 |
| decoupled_or_static | 0.0 | 0.027839461 | 0.050952357 | 2.442398763 | 0.887412743 | 0.190933283 | 3.634e-07 | 0 | 12 |
| multiscale_dp | 0.0 | 0.004529381 | 0.008367697 | 0.462608778 | 0.298724637 | 1.287034091 | 3.634e-07 | 0 | 12 |
| strong_competent_baseline | 0.0 | 0.003210532 | 0.005734425 | 0.292961010 | 0.142106285 | 1.271282392 | 3.634e-07 | 0 | 6 |

### Per-regime discrimination

Numbers are zero-based. These violations use the per-regime ceilings alone. The strong control also missed four pooled costs.

| Regime | Dominant stress | Strong control over limit |
|---:|---|---|
| 0 | Vascular fan | none |
| 1 | Defocus | disc, tail |
| 2 | Small cup and noise | none |
| 3 | Sector loss | none |
| 4 | Peripapillary crescent | disc, tail, rim |
| 5 | Focal thinning | none |
| 6 | Vignetting | disc, cup, tail |
| 7 | Vascular shadow | none |
| 8 | Checkpoint drift | disc, tail, rim |
| 9 | Notch and halo | none |
| 10 | Blur and attenuation | disc, cup, tail, rim |
| 11 | Combined acquisition shift | disc, cup, tail |

## Contract audit

Pixel center, polar direction, sector and crop edges, context pooling and zero padding, membership and classification ties, annotation masks, head order, site boundary, physical units, three loss reductions, projected score, nested feasible margins, percentile interpolation and equal eye and regime weighting are explicit. There is no causal history or external dataset. A single interface-only example is public. The public manifest and text scan are in PUBLIC-HANDOFF.md. The evaluation here uses Docker directly. No blind frontier-agent outcome is claimed.
