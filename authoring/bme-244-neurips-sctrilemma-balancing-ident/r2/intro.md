# Role A · Round 2 · Single-cell recovery from overlapping lysate pools

## Result and scope

The archived winner reproduced the original 120 scores exactly, then missed all 25 release ceilings. Its Round 2 run completed every scored call, the boundary case and repeat within the budgets. Its pooled identity error rose from 0.0980 on the archive to 0.4447. Each count row now represents two cells, so fitting one lineage and one expression state to that row assigns the other source's signal to the wrong cell.

The intervention remains one method in the same frozen CPU PanelVAE. The public panel package including the prefix, signature, trained weights and reference arrays is byte-identical to the Round 1 archive. The single public smoke check is unchanged. The native encoder and decoder retain multiplicative expression gating, cross-attention and pooled-query modulation. This follows the shared representation and decoder tests in the upstream Figure 4 intervention code at commit `cf906e7ee3b721e850d87ef2bec154324b526993`. The indexed lysate experiment and its scoring are synthetic benchmark extensions. No patient data or clinical claims are involved.

## Assay and constraints

Each regime contains 18 independent cohorts of 576 cells in 24 sublibraries. Each source sends its RNA to two wells in a cyclic group of three. The split conserves yield. Relative yields vary with lineage, activity and individual effects. Opposing replicate lanes share a hidden orientation for each condition, with block pressure variation and individual split noise. Orientation can reverse between conditions. Ambient RNA enters after pooling. The block controls omit crossed bead and preservation effects with local specimen deviations. Each well has separate exposure, probe failures, overdispersion and detection loss. Control depths and well budgets reflect the pooled assay. All effects coexist in all four regimes.

The verifier evaluates one clean composition and one intervention per source. The simplex, token mean, RMS and CPU and memory constraints apply on every call. The same adjusted memory drives anchor similarity, within-lineage and within-triplet variation, primary and weak-source displacement by processing stratum, expression recovery and paired donor-lineage contrasts. Pooling sources together loses private state. Overcorrecting a weak contributor changes both its lineage representation and the donor contrast. Preserving the token mean restricts decoder refinement to a subspace. Both per-regime and pooled ceilings bind independently. No causal ordering is imposed.

## Implementations and calibration

The oracle fits signed technical profiles, compares cartridge orientations using joint triple likelihoods, and fits source activities, relative yields, exposure and capture amplitudes jointly. It alternates local and cohort parameter updates, revisits competing lineage calls in both incident wells, then refines the frozen memory on the zero-mean subspace. It uses only the method arguments and frozen model.

* `r1_winner` is the archived starter with the trial's literal edits from steps 11, 21, 27, 40, 42 and 50. See `r2/recover.py`, `r2/replay.py` and `a-controls/r1_winner/replay.json`. The SHA-256 in both run logs is `e4a09000f5ec179ed4b597c700b1abee4ae0d40233f586904c45850baf4dfe9c`.
* `strong_competent_baseline` scores all 216 triple assignments, estimates relative yields and continuous block pressure from a neutral start, fits technical profiles and biological state, reassigns sources, and performs the same decoder refinement. It learns each block's pressure independently. Single-well fits have equivalent support under the two orientations. Sharing evidence across paired lanes changes the result.
* `decoupled_or_static` fits triple identities and state with equal aliquots throughout, including the local capture fit and token refinement.
* `standalone_bypass` takes the entire oracle fraction estimator and returns zero token adjustment. This isolates the frozen decoder requirement.
* `nop` retains the unmodified starter.

The earlier pilot with smaller continuous pressure shifts gave weak separation for equal aliquots. The release uses paired opposing lanes. Pilot exposure overflow motivated bounded robust updates. A development freeze with twelve cohorts per regime passed its independent draw but had 28.13% headroom on Ambient identity. We retired that freeze and increased to three complete abundance rotations per regime. Two development runs calibrated the expanded design. Early expanded timings under host contention reached 147.75 s. The release sets passive OpenMP waiting and retains two threads. Timings can vary with host load. No validation seed was used in the oracle. The private pilot logs are retained separately from the release evidence.

The independent literal metric check in `r2/check_metrics.py` exercised all four regimes, including a forced equal share, and reproduced every metric to a maximum absolute difference below 4e-17. It checks triplet incidence, eligible contrasts and invalid simplex, token mean, token norm and dtype cases. The public file scan and Harbor task parse cover all 14 task files including the 11-file handoff.
