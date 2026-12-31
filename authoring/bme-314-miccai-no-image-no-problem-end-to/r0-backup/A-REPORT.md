# Role A evaluation

## Scope and grounding

This is a reduced, offline cardiac cine engineering task using the masked frequency path, asymmetric image pairing and joint anatomical and functional readouts in PROVENANCE.md. Two adjacent short-axis slices stand in for the full heart. The benchmark has no disease classification, patient records, learned checkpoint or claim of clinical validity. It evaluates the paired representation by symmetric retrieval across subjects on cyclic motion features. This transfers the paper's alignment criterion to a fixed evaluation projection. The oracle performs per-scan numerical estimation, without fitting a population model.

The fixed line tokenizer invokes the upstream 3D patch module with lossless line filters, complex channel rearrangement and retained-token indexing. The original orthonormal transforms generate clean frequencies and serve inference. The original symmetric cross-entropy evaluates full-image vs inferred motion. The private audit compares all four kernel syntax trees with the pinned repository after ignoring docstrings. The parent checks the SHA-256 of operators and the fixed encoder front end. Only acquired data and a line mask are piped into a separate GPU worker. It invokes the modified encoder and decoder sequentially. All targets, metrics and reward decisions stay in the parent. This separation is for ordinary evaluation within a shared Harbor container and is not a security boundary against root.

Phantoms vary angular endocardial deformation, epicardial displacement and approximate conservation of muscle area during contraction. The complex signal adds phase curvature and drift, receive bias, smooth partial volume, variable-density sampling, Gaussian noise and sporadic outer-line phase faults. The ordered regimes emphasize routine displacement, dilation with reduced shortening, small chambers, regional distortion, large excursions, field variation, sparse weak contraction, low SNR, phase bursts, sparse small ventricles, combined high motion and asymmetry, and mixed stress. Each suite contains 960 independent cine subjects and 15,360 annotated planes. Development uses seeds 31401 and 2748956976. The fresh suite replaces every subject and acquisition draw using seeds 3379286011 and 1428948052 under the same twelve regime definitions. Both were drawn after fixing the limits and cohort design.

During calibration we observed excess variance in worst-case volume and paired-motion scores with just forty subjects per regime. A third pilot draw still passed, but its worst motion margin fell to 10.13%. An experimental stronger temporal prior worsened errors in noise. We retained the original solver and used two independent forty-subject batches per regime. Both batches must meet all anatomical invariants. Every regime has its own equal-weight average for each metric. This keeps the subject retrieval pool size fixed at forty while reducing sampling variation. After the first paired stress run passed, the change and motion ceilings were tightened from 0.462 to 0.446 mL per frame and from 0.0627 to 0.0610 nats to keep the worst-case margins within the requested band. The final limits are stricter than those used at first exposure. No change was made to the estimator, observations, targets or metric definitions after drawing the paired stress seeds. Pilot outputs are kept separately from the frozen evaluation.

## Reference system

The reference estimates centers and scale from the central band then jointly fits two soft contours, shared and private angular modes, gain, tissue contrast, phase gradients and a mixed field term with 85 deterministic updates. It compares synthesized complex lines to the observations, downweights inconsistent outer lines and couples cyclic temporal derivatives across frames. Its angular model approximates the simulator. It does not have the simulator's subject parameters, exact phase family, area law or interface widths. The two maps drive topology, slab volumes and temporal contrast. The signal head predicts frequencies from that same state. There is no full-image input to the solver.

## Quantitative locks

All axes are errors. Headroom is 100 × (limit − error) / limit. The worst row uses the largest of the twelve regime scores for that axis in each suite. Tables round for display only.

| Lock | Metric | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | Cavity | 0.0262 | 0.0212392 | 18.93% | 0.0210541 | 19.64% |
| mean | Wall | 0.043 | 0.0350490 | 18.49% | 0.0346984 | 19.31% |
| mean | Volume | 0.387 | 0.3065156 | 20.80% | 0.3098789 | 19.93% |
| mean | Change | 0.35 | 0.2880469 | 17.70% | 0.2874844 | 17.86% |
| mean | Missing | 0.196 | 0.1595898 | 18.58% | 0.1559664 | 20.43% |
| mean | Motion | 0.05 | 0.0404184 | 19.16% | 0.0404158 | 19.17% |
| worst | Cavity | 0.0335 | 0.0270291 | 19.32% | 0.0277915 | 17.04% |
| worst | Wall | 0.0528 | 0.0427264 | 19.08% | 0.0421161 | 20.23% |
| worst | Volume | 0.505 | 0.4024688 | 20.30% | 0.3902344 | 22.73% |
| worst | Change | 0.446 | 0.3681563 | 17.45% | 0.3436875 | 22.94% |
| worst | Missing | 0.232 | 0.1865915 | 19.57% | 0.1911823 | 17.59% |
| worst | Motion | 0.061 | 0.0477681 | 21.69% | 0.0475936 | 21.98% |

All four oracle runs returned 1.0. All 15,360 planes per suite met the exact occupancy, nonempty, four-connectivity, border exclusion and containment checks. Interfaces and numerical finiteness passed. Binary requirements have zero allowed violations. The complete per-batch and per-regime metric values match exactly between repetitions within each seed.

## Controls

| Control | Reward | Observed failure | Regimes over at least two caps |
|---|---:|---|---:|
| nop | 0.0 | Missing encoder implementation | No output |
| standalone_bypass | 0.0 | Dense standalone reconstruction never implements the invoked encoder | No output |
| decoupled_or_static | 0.0 | Pooled Cavity, Wall, Volume, Change, Missing, Motion | 12/12 |
| strong_competent_baseline | 0.0 | Pooled Cavity, Wall, Volume, Change, Missing, Motion | 11/12 |

The static estimate combines acquired lines across the entire cycle, segments a time-independent anatomy from moments and predicts the averaged signal. The strong competitor uses 100 iterations of joint robust complex fitting with independent second-order endocardial and epicardial anisotropy, eccentric wall, phase drift, bias, regularized periodic motion and the same containment correction as the reference. Both numerical controls passed all interface and anatomy checks. The four control runs already failed at the earlier, less restrictive limits. The table uses the final limits. The report generator independently recomputes both levels of aggregation from all recorded batch scores and checks every pass or failure against those limits.

| Pooled | Cavity | Wall | Volume | Change | Missing | Motion |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.1636175 | 0.2914850 | 3.4594455 | 2.4662110 | 0.8315433 | 3.6888797 |
| strong_competent_baseline | 0.0465016 | 0.0689388 | 0.4360899 | 0.3513516 | 0.2783411 | 0.0720002 |

| Strong regime | Cavity | Wall | Volume | Change | Missing | Motion | Over cap |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.0312391 | 0.0435988 | 0.2635313 | 0.2972813 | 0.1948869 | 0.0500874 | None |
| 1 | 0.0386729 | 0.0739216 | 0.3858750 | 0.3650625 | 0.2921072 | 0.0799499 | Cavity, Wall, Missing, Motion |
| 2 | 0.0465021 | 0.0557444 | 0.4294688 | 0.3330000 | 0.2332570 | 0.0504643 | Cavity, Wall, Missing |
| 3 | 0.0577155 | 0.0856846 | 0.3836250 | 0.3420000 | 0.3573576 | 0.0967435 | Cavity, Wall, Missing, Motion |
| 4 | 0.0367504 | 0.0581499 | 0.3893906 | 0.3273750 | 0.2342540 | 0.0611755 | Cavity, Wall, Missing, Motion |
| 5 | 0.0481215 | 0.0721315 | 0.3943125 | 0.3330000 | 0.2840457 | 0.0804854 | Cavity, Wall, Missing, Motion |
| 6 | 0.0387150 | 0.0652675 | 0.5290313 | 0.3571875 | 0.2667899 | 0.0617885 | Cavity, Wall, Volume, Missing, Motion |
| 7 | 0.0448088 | 0.0730453 | 0.5180625 | 0.4162500 | 0.2983371 | 0.0832959 | Cavity, Wall, Volume, Missing, Motion |
| 8 | 0.0534534 | 0.0692268 | 0.4353750 | 0.3465000 | 0.2773684 | 0.0696364 | Cavity, Wall, Missing, Motion |
| 9 | 0.0548088 | 0.0764969 | 0.6183282 | 0.3647813 | 0.3011241 | 0.0814665 | Cavity, Wall, Volume, Missing, Motion |
| 10 | 0.0542737 | 0.0775329 | 0.3753281 | 0.3408750 | 0.3006807 | 0.0757547 | Cavity, Wall, Missing, Motion |
| 11 | 0.0529581 | 0.0764659 | 0.5107500 | 0.3929063 | 0.2998840 | 0.0731539 | Cavity, Wall, Volume, Missing, Motion |

## Runtime and memory

All measured in a task image built from the authorized ARM64 image with GB10 CUDA, offline networking, two CPUs, thread limits of two, a 3 GiB cgroup limit, and no extra packages. Memory figures use cgroup memory.peak and peak PyTorch CUDA allocation and reservation. Adding the full reservation to cgroup peak is a conservative accounting proxy for these tracked quantities on unified memory. This is not independent physical VRAM telemetry. The CPU pilot took 102 s with only ten subjects per regime, which motivated the GPU for the final eighty subjects per regime in two batches of forty.

| Run | Seconds | 600 s / time | Cgroup MiB | Allocated MiB | Reserved MiB | Cgroup + reservation GiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 63.483 | 9.5× | 1708.6 | 109.3 | 144.0 | 1.809 |
| dev2 | 52.619 | 11.4× | 1708.6 | 109.3 | 144.0 | 1.809 |
| stress1 | 59.612 | 10.1× | 1708.9 | 109.3 | 144.0 | 1.809 |
| stress2 | 62.323 | 9.6× | 1711.9 | 109.3 | 144.0 | 1.812 |

Private reproduction uses `./gate` then `python3 audit.py` and `python3 report.py` in the authoring directory. See runs/ for the raw per-batch results. The independent validation script checks reference topology, compares token values and indices against direct complex indexing, checks round-trip Fourier magnitude and independently recomputes the symmetric loss. The four seeds passed these checks across 48 batches. A calibration log was moved before the outer shell printed its tail, so that wrapper returned nonzero. The two final stress runs were executed separately. The four final rewards, all per-batch and per-regime scores and both comparisons of repeatability were validated independently. The public smoke was run both on the starter and the installed solution. This is a Docker Round-0 evaluation with a Harbor configuration parse. No independent frontier-agent trial has been run.
