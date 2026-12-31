# Organ dose from projected tracer images

## Deliverable

Work in /workspace. Implement both `Dose_Data.recover(self)` in data_load.py and `Encoder.forward(self, x, volume)` in model_load.py. You can add supporting code to these modules. Both files must change. Keep the supplied loader interface. Leave extract.py, training.py and smoke.py byte-identical. Only the two edited modules are needed. Use the installed offline CPU stack with two threads. The verifier allows 600 seconds for all sites combined. Stay below 3 GiB total working memory. No network, weights, persistent state or external data.

Each call handles an unordered batch of independent acquisitions. All quantities for a scan are available together. There is no temporal history, future frame or causal window. Process each scan on its own. Do not pair subjects, pool statistics across scans, depend on row order, inspect verifier files or exchange data between calls. The supplied training code handles all cross-subject learning and matching. Produce repeatable, finite real arrays. Use seeded randomness only if reproducible independently of batch composition.

* `recover` returns a NumPy array of shape (N,D), 1 ≤ D ≤ 64, containing quantitative image descriptors of your choice.
* `forward` receives that array and (N,6) organ volumes in litres. Return a NumPy array of shape (N,6,F), 1 ≤ F ≤ 16. Choose a consistent feature layout and size across the protocols and batches. The harness casts this array to float64. Each organ gets its own scalar log-dose head. The heads include intercepts.
* Hidden calls use N = 100 and N = 24. A repeated subset of 24 scans in a different order must agree elementwise with the first encoding within 1e-6 plus 1e-5 times the absolute first value. The smoke batch has N = 2.

## Observations

For a single scan `self[i]` has shape (6,56,40,3), with channels CT, PET and organ path length. The full batch arrays below contain the same data and the acquisition metadata. Inputs are float32. Do not mutate them.

| Attribute | Shape | Meaning |
|---|---|---|
| ct | N,56,40 | CT-derived total soft-tissue path in cm |
| pet | N,56,40 | attenuation-corrected synthetic count image, integer counts stored as floats |
| mask | N,6,56,40 | segmented path lengths in cm along the same rays |
| sigma | N,2 | Gaussian detector standard deviations in pixels, row then column |
| exposure | N | counts per unit projected signal |
| floor | N | uniform background in projected signal units before count scaling |

Organ order throughout is liver, combined kidneys, spleen, pancreas, combined salivary glands and bladder. Rows run from head to feet and columns from patient's right to left. Pixel (0,0) is the centre of the upper left pixel. Pitch is 1 cm in each direction. A path of length 1 cm in a pixel spans 1 mL. Columns of tissue can contain several distinct organs at different depths. CT includes them all plus unsegmented tissue. There is no depth coordinate in the observations.

## Physical scope

All scans depict the same molecular target two hours after tracer administration. The coronal PET signal integrates activity concentration along the ray. A unit of projected signal corresponds to 1 percent of injected activity per litre over 1 cm. Each segmented tissue has its own approximately uniform apparent concentration. The remaining soft tissue carries circulating tracer. Localized unsegmented activity can appear in the abdomen. Nominal calibration accounts for exposure and background. Deployment scanners also have unknown tissue-dependent recovery varying smoothly with concentration, shared within each site. The two protocols can differ systematically even at high counts.

Segmentation is in the CT frame. The emission field can shift as a whole by up to two pixels per axis. Respiratory motion can displace abdominal structures by up to two additional rows relative to the rest. Displacements can differ between structures within the abdomen. Displacements are on the pixel grid, positive toward increasing indices. Material outside the field is lost. The detector blurs the displaced projection with a separable, unit-sum discrete Gaussian sampled at integer offsets through radius floor(4 sigma + 0.5) inclusive per axis. Outside values are zero throughout, with no edge renormalization or wraparound. The recorded counts are independent Poisson draws conditional on the image, with mean equal to exposure times the sum of blurred signal and floor. No additional normalization has been applied.

The target is mean absorbed dose in Gy per organ for a fixed 7.4 GBq therapy administration. Synthetic labels account for transfer from blood, variable organ retention, renal clearance, physical decay, time-integrated activity from zero through 480 hours and local energy deposition. The diagnostic and therapeutic tracers have related but distinct kinetics. Tissue binding, clearance, protocol response and the activity curves are latent. There is residual label variability. Neither the acquisition nor the labels derive from patients. These scores have no clinical interpretation.

## Evaluation

Each of twelve sites gets two independent cohorts, each with a fresh run of the supplied training.py. Sites vary in count statistics, resolution, overlap, physiology, calibration, respiratory displacement and focal contamination. Per cohort the harness encodes 48 labeled reference scans, 48 other subjects each with three weak reference views and one strong deployment view, and 80 further subjects each with two deployment repeats. Each of the four main batches contains at most one view per subject. The private harness restores correspondence, passes natural-log Gy labels for the first group to the fixed learner, and scores only the last group. The two repeats have the same underlying dose. Only the fixed learner can supply final doses. A missing module, interface failure, nonfinite value, inconsistent repeat probe or any predicted dose outside (0,200] Gy fails the task.

Let y be positive reference dose and p the prediction. Define e = p/y − 1. Compute these five losses separately for every cohort, multiplying each mean by 100. Unless restricted below, average equally over all subjects, organs and repeats. For each organ sort subjects by increasing y, breaking ties by original subject index before acquisition shuffling. Quartiles contain exactly 20 subjects each. One-sided errors include zero contributions in the denominator.

| Loss | Definition | Pooled ceiling | Every site ceiling |
|---|---|---:|---:|
| Bulk | Mean absolute e for liver, kidneys, spleen and bladder | 7.4 | 10.138 |
| Small | Mean absolute e for pancreas and salivary glands | 20.7 | 28.359 |
| Tails | (2H + C)/3 where H is mean max(−e,0) on the highest quartile and C is mean max(e,0) on the lowest quartile | 9 | 14.4 |
| Repeat | Mean of the absolute repeat difference divided per subject and organ by y, over subjects and organs | 13.6 | 18.632 |
| Balance | Mean absolute difference between predicted and true natural log kidney-to-liver dose ratios, over subjects and repeats | 10.5 | 14.385 |

The site value of each loss is the mean of its two cohort values. The pooled value of each loss is its arithmetic mean over sites. Each site must also satisfy a joint limit. Divide each of its five losses by the corresponding pooled ceiling and take the square root of the arithmetic mean of the five squared ratios. This must be at most 1.28. The individual site ceilings in the table apply separately. The quartile loss has a wider site allowance because it uses smaller samples. Comparisons are inclusive using unrounded float64 results. Reward is one exactly when all module, physical, pooled and site checks pass, otherwise zero.
