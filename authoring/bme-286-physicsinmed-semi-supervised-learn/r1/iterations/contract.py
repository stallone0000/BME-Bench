from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
s=Path('r1/original/task/environment/CONTRACT.md').read_text()
s=s.replace('The verifier allows 600 seconds for all sites combined. Stay below 3 GiB total working memory.', '''The verification budget is 540 s wall time end to end, including generation, extraction and training. Smoke has a 60 s timeout. The combined interface probes and each cohort extraction have separate 120 s timeouts within the total. The memory check requires the sum of the grader’s peak RSS and the largest child peak RSS to be at most 1856 MiB (Linux getrusage, KiB divided by 1024). The container has two CPUs and 4096 MiB. Use a single process for your modules.''')
s=s.replace('Inputs are float32.', 'Scored inputs are float32. Smoke uses float64.').replace('uniform background in projected signal units before count scaling','uniform random coincidence pedestal before detector sensitivity and exposure')
s=s.replace('Nominal calibration accounts for exposure and background.', 'Nominal calibration specifies exposure and the random coincidence pedestal.')
s=s.replace('Displacements can differ between structures within the abdomen.', 'The liver, spleen, pancreas and any unsegmented foci share an additional displacement. The kidneys may have a different one. Other tissue follows the global displacement alone.')
s=s.replace('The recorded counts are independent Poisson draws conditional on the image, with mean equal to exposure times the sum of blurred signal and floor. No additional normalization has been applied.', '''The detector grid stays fixed when the patient moves.

### Detector response

In detector coordinates let B be the blurred projection and let (i,j) = (row // 4, column // 4) with zero-based indices. The image covers 14 by 10 detector modules. Within each module the recorded pixels are conditionally independent Poisson counts with means

`exposure × (B + floor) × R[i] × C[j] × L[i,j]`.

Independence also holds across modules conditional on the latent fields. R and C are positive row and column sensitivities. Each vector has geometric mean one. Before normalization its natural log entries lie in [−0.65, 0.48]. The additional live fraction L is one except for intermittent local losses where it lies in [0.22, 0.58]. There is no renormalization after these losses. All three fields are unknown and can change on every acquisition, including repeats and reference views. Their dispersions and fault rates vary by protocol and site. No bad-module flags, calibration frames or projection data from other views are available to the encoder.

For scored scans exposure is in [2.7, 16], floor in [2, 8] and each sigma in [0.8, 2.1]. These are nominal metadata. Detector variations, respiratory state, apparent tissue concentrations, local foci and kinetic parameters are unobserved. The simulator samples these quantities privately. No particular estimator or latent parameter output is required.''')
s=s.replace('Each of twelve sites gets two independent cohorts','Each of four sites gets eight independent cohorts').replace('Sites vary in count statistics, resolution, overlap, physiology, calibration, respiratory displacement and focal contamination.', '''Motion stresses axial sensitivity drift and differential respiratory motion. Response stresses lateral drift and nonlinear tissue recovery. Clearance combines intermittent local losses with altered renal physiology. Compound combines both drift directions, overlap, focal contamination, broader blur and lower counts. All sites can exhibit all of these effects. The site and protocol are withheld.''')
s=s.replace('Let y be positive', '''Additional mandatory interface checks use separate acquisitions. The loader must preserve the supplied length and CT, PET and path channels. The repeat tolerance above applies both to a reversed strided subset of each cohort and to 24 rows re-embedded in reverse order among 76 other-site rows. The same finite shape rules apply to stress probes with counts clipped at one, exposure down to 0.35 or up to 16, floor from 0.05 to 8 and sigma from 0.3 to 2.8 including asymmetric pairs. Metadata may be perturbed independently for these probes. For a separate 24-row check let b = exposure × floor per scan. Replacing each PET value by b + 2.5 × max(PET − b, 0) must change the encoding by **more than 0.001** in mean absolute difference over all entries. Probe values may be fractional. These checks do not score dose.

Let y be positive''')
s=s.split('| Loss |')[0]+Path('r1/table').read_text()
(t/'environment/CONTRACT.md').write_text(s)
