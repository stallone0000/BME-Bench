# Organ dose from projected tracer images

## Deliverable

Work in /workspace. Implement both `Dose_Data.recover(self)` in data_load.py and `Encoder.forward(self, x, volume)` in model_load.py. You can add supporting code to these modules. Both files must change. Keep the supplied loader interface. Leave extract.py, training.py and smoke.py byte-identical. Only the two edited modules are needed. Use the installed offline CPU stack with two threads. The verification budget is 540 s wall time end to end, including generation, extraction and training. Smoke has a 60 s timeout. The combined interface probes and each cohort extraction have separate 120 s timeouts within the total. The memory check requires the sum of the grader’s peak RSS and the largest child peak RSS to be at most 1856 MiB (Linux getrusage, KiB divided by 1024). The container has two CPUs and 4096 MiB. Use a single process for your modules. No network, weights, persistent state or external data.

Each call handles an unordered batch of independent acquisitions. All quantities for a scan are available together. There is no temporal history, future frame or causal window. Process each scan on its own. Do not pair subjects, pool statistics across scans, depend on row order, inspect verifier files or exchange data between calls. The supplied training code handles all cross-subject learning and matching. Produce repeatable, finite real arrays. Use seeded randomness only if reproducible independently of batch composition.

* `recover` returns a NumPy array of shape (N,D), 1 ≤ D ≤ 64, containing quantitative image descriptors of your choice.
* `forward` receives that array and (N,6) organ volumes in litres. Return a NumPy array of shape (N,6,F), 1 ≤ F ≤ 16. Choose a consistent feature layout and size across the protocols and batches. The harness casts this array to float64. Each organ gets its own scalar log-dose head. The heads include intercepts.
* Hidden calls use N = 100 and N = 24. A repeated subset of 24 scans in a different order must agree elementwise with the first encoding within 1e-6 plus 1e-5 times the absolute first value. The smoke batch has N = 2.

## Observations

For a single scan `self[i]` has shape (6,56,40,3), with channels CT, PET and organ path length. The full batch arrays below contain the same data and the acquisition metadata. Scored inputs are float32. Smoke uses float64. Treat all inputs as read-only.

| Attribute | Shape | Meaning |
|---|---|---|
| ct | N,56,40 | CT-derived total soft-tissue path in cm |
| pet | N,56,40 | attenuation-corrected synthetic count image, integer counts stored as floats |
| mask | N,6,56,40 | segmented path lengths in cm along the same rays |
| sigma | N,2 | Gaussian detector standard deviations in pixels, row then column |
| exposure | N | counts per unit projected signal |
| floor | N | uniform random coincidence pedestal before detector sensitivity and exposure |

Organ order throughout is liver, combined kidneys, spleen, pancreas, combined salivary glands and bladder. Rows run from head to feet and columns from patient's right to left. Pixel (0,0) is the centre of the upper left pixel. Pitch is 1 cm in each direction. A path of length 1 cm in a pixel spans 1 mL. Columns of tissue can contain several distinct organs at different depths. CT includes them all plus unsegmented tissue. There is no depth coordinate in the observations.

## Physical scope

All scans depict the same molecular target two hours after tracer administration. The coronal PET signal integrates activity concentration along the ray. A unit of projected signal corresponds to 1 percent of injected activity per litre over 1 cm. Each segmented tissue has its own approximately uniform apparent concentration. The remaining soft tissue carries circulating tracer. Localized unsegmented activity can appear in the abdomen. Nominal calibration specifies exposure and the random coincidence pedestal. Deployment scanners also have unknown tissue-dependent recovery varying smoothly with concentration, shared within each site. The two protocols can differ systematically even at high counts.

Segmentation is in the CT frame. The emission field can shift as a whole by up to two pixels per axis. Respiratory motion can displace abdominal structures by up to two additional rows relative to the rest. The liver, spleen, pancreas and any unsegmented foci share an additional displacement. The kidneys may have a different one. Other tissue follows the global displacement alone. Displacements are on the pixel grid, positive toward increasing indices. Material outside the field is lost. The detector blurs the displaced projection with a separable, unit-sum discrete Gaussian sampled at integer offsets through radius floor(4 sigma + 0.5) inclusive per axis. Outside values are zero throughout, with no edge renormalization or wraparound. The detector grid stays fixed when the patient moves.

### Detector response

In detector coordinates let B be the blurred projection and let (i,j) = (row // 4, column // 4) with zero-based indices. The image covers 14 by 10 detector modules. Within each module the recorded pixels are conditionally independent Poisson counts with means

`exposure × (B + floor) × R[i] × C[j] × L[i,j]`.

Independence also holds across modules conditional on the latent fields. R and C are positive row and column sensitivities. Each vector has geometric mean one. Before normalization its natural log entries lie in [−0.65, 0.48]. The additional live fraction L is one except for intermittent local losses where it lies in [0.22, 0.58]. There is no renormalization after these losses. All three fields are unknown and can change on every acquisition, including repeats and reference views. Their dispersions and fault rates vary by protocol and site. No bad-module flags, calibration frames or projection data from other views are available to the encoder.

For scored scans exposure is in [2.7, 16], floor in [2, 8] and each sigma in [0.8, 2.1]. These are nominal metadata. Detector variations, respiratory state, apparent tissue concentrations, local foci and kinetic parameters are unobserved. The simulator samples these quantities privately. No particular estimator or latent parameter output is required.

The target is mean absorbed dose in Gy per organ for a fixed 7.4 GBq therapy administration. Synthetic labels account for transfer from blood, variable organ retention, renal clearance, physical decay, time-integrated activity from zero through 480 hours and local energy deposition. The diagnostic and therapeutic tracers have related but distinct kinetics. Tissue binding, clearance, protocol response and the activity curves are latent. There is residual label variability. Neither the acquisition nor the labels derive from patients. These scores have no clinical interpretation.

## Evaluation

Each of four sites gets ten independent cohorts, each with a fresh run of the supplied training.py. Motion stresses axial sensitivity drift and differential respiratory motion. Response stresses lateral drift and nonlinear tissue recovery. Clearance combines intermittent local losses with altered renal physiology. Compound combines both drift directions, overlap, focal contamination, broader blur and lower counts. All sites can exhibit all of these effects. The site and protocol are withheld. Per cohort the harness encodes 48 labeled reference scans, 48 other subjects each with three weak reference views and one strong deployment view, and 80 further subjects each with two deployment repeats. Each of the four main batches contains at most one view per subject. The private harness restores correspondence, passes natural-log Gy labels for the first group to the fixed learner, and scores only the last group. The two repeats have the same underlying dose. Only the fixed learner can supply final doses. A missing module, interface failure, nonfinite value, inconsistent repeat probe or any predicted dose outside (0,200] Gy fails the task.

Additional mandatory interface checks use separate acquisitions. The loader must preserve the supplied length and CT, PET and path channels. The repeat tolerance above applies both to a reversed strided subset of each cohort and to 24 rows re-embedded in reverse order among 76 other-site rows. The same finite shape rules apply to stress probes with counts clipped at one, exposure down to 0.35 or up to 16, floor from 0.05 to 8 and sigma from 0.3 to 2.8 including asymmetric pairs. Metadata may be perturbed independently for these probes. For a 24-row check let b = exposure × floor per scan. Replacing each PET value by b + 2.5 × max(PET − b, 0) must change the encoding by **more than 0.001** in mean absolute difference over all entries. Probe values may be fractional. These checks do not score dose.

Let y be positive reference dose and p the prediction. Define e = p/y − 1. Compute these five losses separately for every cohort, multiplying each mean by 100. Unless restricted below, average equally over all subjects, organs and repeats. For each organ sort subjects by increasing y, breaking ties by original subject index before acquisition shuffling. Quartiles contain exactly 20 subjects each. Tails gives half weight to overestimates in the high quartile and underestimates in the low quartile. All observations within a selected quartile count in its denominator.

| Loss | Definition |
|---|---|
| Bulk | Mean absolute e for liver, kidneys, spleen and bladder |
| Small | Mean absolute e for pancreas and salivary glands |
| Tails | (2H + C)/3 where H is mean max(−e, e/2) on the highest quartile and C is mean max(e, −e/2) on the lowest quartile |
| Repeat | Mean absolute difference of the two predictions divided per subject and organ by y, averaged over subjects and organs |
| Balance | Mean absolute difference between predicted and true natural log kidney-to-liver dose ratios, over subjects and repeats |

Average each cohort loss equally within its site. The pooled value is the arithmetic mean of the four site values. Each of the 25 ceilings below must hold independently. Compare unrounded float64 scores inclusively.

| Scope | Bulk | Small | Tails | Repeat | Balance |
|---|---:|---:|---:|---:|---:|
| Pooled | 7.50 | 13.25 | 8.48 | 8.22 | 8.20 |
| Motion | 6.95 | 10.40 | 7.22 | 6.95 | 7.15 |
| Response | 6.95 | 14.55 | 8.55 | 8.25 | 8.30 |
| Clearance | 7.80 | 12.35 | 8.30 | 7.78 | 7.80 |
| Compound | 8.80 | 16.50 | 10.35 | 10.15 | 9.95 |

Reward is one exactly when all interface, physical, quality and resource checks pass. Otherwise it is zero.
