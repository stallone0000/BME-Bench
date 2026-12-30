# Adaptive dose engine repair, Round 3

## Evidence and scope

The later B audit used adaptive courses. The earlier C audit describes the retired single-plan version. I preserved B’s generator, per-course constraints, scoring formulas, feedback order, worker isolation and trusted engine prefixes. The private source mapping is in PROVENANCE.md. All data are synthetic. These results establish numerical behavior on this benchmark only.

The upstream split selects strict primary support, runs seeded residual decomposition and passes its factors and residual into calibration. The parent fixes the CSR structure and assigns registered fluence and its latent product to the adapted lifted dose expression on every delivery. It also computes the independent dense dose. Only numerical model arrays pass between calibration and planning through the verifier. The planner receives one transfer at a time and four prior-dose ledgers. It never receives future registrations.

## Fix and original limits

On the eight original files identified by B’s SHA-256 manifest the revised oracle passed 12/12. The original receipt uses the archived score module and the other seven unchanged files. Pooled Sensitivity fell from 0.0008047013944 to 0.0006006040102, leaving 22.00% of 0.00077. Maximum Sensitivity was 0.0007145428948. Pooled Burden fell from 0.4620079130 to 0.4474213097 and maximum Burden from 0.4665446401 to 0.4515396310. The original 0.540 and 0.548 ceilings leave 17.14% and 17.60%. Thus the algorithm independently closes both defects.

Calibration jointly refits the supported entries and both low-rank factors with preconditioned L-BFGS. Field, volume-moment and scheduled delivery weights are 40, 950 and 135 with 300 iterations available. High field residual triggers a further 100 iterations with stronger forward weighting. This addresses a pilot where worst Delivery had only 13.52% under a provisional ceiling. The receding quadratic program uses nominal future output, the current measured transfer, a short-course adjustment to terminal tracking and higher regularization on tissue dose and command variation. The cap is applied after conversion to machine units. The controller approximates later slots by a group average. Full-course safety is checked independently on both paths.

## Calibration and validation

The published ceilings reflect the current generator. Both Kernel, Fields, Sensitivity and Delivery ceilings and pooled Target were tightened. Individual Target stayed fixed. The Burden pair moved from 0.540 and 0.548 to 0.548 and 0.555 to put unused capacity above 18% on the validation courses. The table reports final limits. No physical or coverage rule changed. Original and final scoring give identical oracle case measurements on B’s seed.

The development seed is 370081. The pilot is 5913329. Additional validation seeds 8315701 and 20491873 informed the final limits. The independent holdout uses 97512413, first run after fixing the solution and limits. The extra independent stress run uses seed 49273061 with stride 199 to check another draw after the holdout showed wider Delivery variation. All other suites advance by 137 per course. Each suite regenerates geometry, volume, scatter, windows and telemetry. The same six families each contribute two courses. This checks new draws from the generator and does not establish transfer to other simulation models. Repeated runs compare complete case data and pooled values exactly. Docker runs disable networking, use two CPUs, single-thread numerical libraries and a 3 GiB cgroup cap. Harbor 0.28.0 uses the task’s 4096 MB environment and 3 GiB sampled working budget.

All six development axes and all six axes at seed 8315701 have both margins in the 18–24% range. Five axes stay in that band on both post-freeze seeds. Delivery varies more with unseen registrations. On the holdout its mean and maximum margins are 24.98% and 15.95%. On the extra stress suite they are 24.36% and 26.89%. The ceilings were kept fixed through both runs. No result falls below 15% or above 28% on the final limits.
