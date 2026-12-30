# Role A round 1 | Family sequencing reanalysis

## Disposition

The submitted task passed 47/47 twice on development and twice on the independent validation streams. All six controls scored 0.0. Across all 25 continuous ceilings in both suites the minimum margin was 15.039% and the maximum was 23.835%. The slowest solver and whole-verifier runs left 8.59× and 8.04× respectively.

## Grounding and changes

See PROVENANCE.md for the paper-to-code map. The local repository is pinned at 1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29. The eleven normalized upstream AST comparisons still pass (r1/source.log). The executable driver retains gene and transcript selection, rarity, benign and pathogenic filters, missense and disruptive classes, phase-aware partner indexing and the parental segregation check. The longitudinal review exercise follows the source's repeated classification and review setting. The probabilistic assays, finite allocation policy and synthetic losses are benchmark extensions. They carry no claim of clinical validity.

Each cohort follows 1,650 distinct families through four reviews. The 26,400 family observations are submitted in 16 causally closed batches. The verifier launches a new process at every wave. Only the current evidence, ratings prefix and prior orders are visible. A dispatch permanently spends both endpoint aliquots and has a two-wave lag. Its selected counts enter the next eligible observation even on an approval gap. Independent replay tests eligibility, expiration, original ticket age, reviewed flags, quantity limits, conflicts and exact integer tie-breaking using submitted q. Unavailable orders cannot supply measurements. The verifier rejects invalid dispatches while retaining molecular diagnostics.

A covers distant partners and long bridging molecules. B increases template changes and whole-molecule noise. C emphasizes sibling molecules, sparse sibling counts and high de novo probabilities. D replaces parts of the library at each wave. Scoring always uses the current authorized evidence set. A retired molecule is unavailable even if an earlier decision depended on it. Molecular conditioning excludes order selection by design.

The reference tracks an active molecule's two template states and its persistent junk state. It applies the indicated switch before each later call. At a locus the two origins and inherited or novel status are shared by every sample. The reference conditions separately on four sibling transmission modes and combines them by their full data likelihood. Backward log likelihoods define smoothed transitions. Forward endpoint indicators retain the dependence between opposite origins and joint inherited carriage. The inner calculation scales with simultaneous overlapping evidence intervals, including phase constraints. Physical length alone places no short window on the new molecules.

The independent Python audit instead enumerates origins, novelty and sibling transmission with vectorized arrays and integrates each molecule separately. It covers long linked evidence through 56 sites as well as small and deep boundary cases. The maximum observed absolute difference was 9.88098492e-15. Full cohorts are evaluated directly against latent simulated outcomes. All five costs use their own observation denominators. The independent simulator samples follow-up counts once per locus and reveals only orders due.

## Winning trajectory and controls

The original Harbor session was bme-sol-bme-225-naturemedici-aut-r0-a1-1798632385, trial suffix bpUKVGz. The extractor in a-controls/r0_winner replays its Python patches, C++ heredoc and final C++ patch against clean archived starters. The three files installed by the control compare byte-for-byte with that replay. See r1/trajectory.sha256 and r1/recovered.sha256. Running replay.sh on the archived driver and verifier recovered 82/82 and reward 1.0. Both the new oracle smoke and archived winner smoke passed.

The unchanged winner runs through both original signatures in the new driver. With no dispatch function it makes no requests. Its core and mutation checks passed. It produced complete scores for all four cohorts. The additional adaptive_r0 control adds the exact round 1 order policy to the original code so missing dispatch cannot explain the failure. The strong baseline preserves all calls and processes every consecutive two-call segment with its correct switch model but resets the template and junk state between segments. It keeps joint pedigree inference, exact tickets and matching. The decoupled model estimates phase using proband and parents and uses sibling transmission priors. The bypass uses a standalone event and partner implementation with the exact numerical and dispatch code. Its only failing family is integration. The nop uses the untouched starter.

| Run | Pass / total | Reward | Driver s | Verifier s | Cgroup peak MiB | Failed loss counts A / B / C / D / pooled |
|---|---:|---:|---:|---:|---:|---|
| dev1 | 47 / 47 | 1.0 | 51.77 | 68.53 | 462.7 | 0 / 0 / 0 / 0 / 0 |
| dev2 | 47 / 47 | 1.0 | 52.42 | 69.85 | 462.5 | 0 / 0 / 0 / 0 / 0 |
| fresh1 | 47 / 47 | 1.0 | 51.23 | 67.76 | 465.5 | 0 / 0 / 0 / 0 / 0 |
| fresh2 | 47 / 47 | 1.0 | 55.89 | 74.66 | 465.1 | 0 / 0 / 0 / 0 / 0 |
| r0_winner | 7 / 47 | 0.0 | 34.89 | 52.56 | 510.7 | 5 / 5 / 5 / 5 / 5 |
| adaptive_r0 | 21 / 47 | 0.0 | 38.73 | 55.83 | 509.1 | 5 / 5 / 5 / 5 / 5 |
| strong_competent_baseline | 22 / 47 | 0.0 | 51.05 | 69.51 | 464.8 | 5 / 4 / 5 / 5 / 5 |
| decoupled_or_static | 25 / 47 | 0.0 | 41.29 | 57.94 | 462.9 | 5 / 2 / 5 / 4 / 5 |
| standalone_bypass | 45 / 47 | 0.0 | 39.47 | 55.74 | 463.2 | 0 / 0 / 0 / 0 / 0 |
| nop | 4 / 10 | 0.0 | 0.93 | 7.62 | 338.3 | no scores |

## Calibration and validation

The first timing pilot had heavier interval overlap. The second pilot froze the workload size and observation schedule. Development uses seed 174031 and calibration uses 632743, with a stride of 65537 per cohort. A stress repeat at 109986833 passed but reached 25.05% headroom on one long-bridge axis and 24.99% on another. The earlier thresholds and those repeats remain under r1/preliminary. They are excluded from the independent validation claim.

The second caps use the mean loss of these three calibration streams divided by 0.805, rounded to four decimals and constrained to preserve 15–24% across calibration. The next four independent streams began at 95654829. They all passed. The D spurious-trans margin was 24.164%, outside the requested range. See r1/second. We added the D result to calibration of that one cap, using the same mean-based rule. Its value changed from 0.0661 to 0.0652. All other caps including pooled were locked. We drew an independent replacement D seed 35054379 only after this change. The final validation streams are 95654829, 95720366, 95785903 and 35054379. No result from the first three validation streams was used to set any cap. Only seed assignments change in temporary verifier copies. All repeats match complete unrounded scores and counts within each suite. Headroom is 100 times (1 − loss / cap). These measurements characterize the tested seeds. Other draws can fluctuate.

| Population | Loss | Ceiling | Dev | Margin | Fresh | Margin | R0 | Adaptive R0 | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bridges | origin | 0.0267 | 0.0214337 | 19.724% | 0.0218465 | 18.178% | 0.118300 | 0.098703 | 0.051067 |
| bridges | spurious | 0.0418 | 0.0350152 | 16.232% | 0.0337686 | 19.214% | 0.175429 | 0.127315 | 0.072504 |
| bridges | missed | 0.0416 | 0.0349190 | 16.060% | 0.0338067 | 18.734% | 0.172581 | 0.126776 | 0.072712 |
| bridges | segregation | 0.0392 | 0.0333006 | 15.050% | 0.0312726 | 20.223% | 0.129379 | 0.090136 | 0.056770 |
| bridges | review | 0.1287 | 0.1093452 | 15.039% | 0.1011445 | 21.411% | 0.446413 | 0.308592 | 0.188708 |
| switches | origin | 0.0669 | 0.0530814 | 20.656% | 0.0536326 | 19.832% | 0.123863 | 0.099190 | 0.069635 |
| switches | spurious | 0.0959 | 0.0781901 | 18.467% | 0.0748437 | 21.957% | 0.173578 | 0.128338 | 0.098125 |
| switches | missed | 0.0944 | 0.0757636 | 19.742% | 0.0736664 | 21.964% | 0.171992 | 0.127129 | 0.095770 |
| switches | segregation | 0.0708 | 0.0582980 | 17.658% | 0.0548369 | 22.547% | 0.129239 | 0.089958 | 0.070410 |
| switches | review | 0.2342 | 0.1944180 | 16.986% | 0.1783779 | 23.835% | 0.435806 | 0.301704 | 0.234639 |
| segregation | origin | 0.0477 | 0.0393225 | 17.563% | 0.0400469 | 16.044% | 0.140748 | 0.114164 | 0.069942 |
| segregation | spurious | 0.0702 | 0.0587482 | 16.313% | 0.0580682 | 17.282% | 0.190537 | 0.148263 | 0.098104 |
| segregation | missed | 0.0689 | 0.0575318 | 16.500% | 0.0556866 | 19.178% | 0.186004 | 0.145815 | 0.096054 |
| segregation | segregation | 0.0489 | 0.0399249 | 18.354% | 0.0399542 | 18.294% | 0.109698 | 0.080190 | 0.057744 |
| segregation | review | 0.162 | 0.1310814 | 19.086% | 0.1277397 | 21.148% | 0.348712 | 0.259941 | 0.185208 |
| renewal | origin | 0.0454 | 0.0358388 | 21.060% | 0.0370693 | 18.350% | 0.124412 | 0.099355 | 0.061352 |
| renewal | spurious | 0.0652 | 0.0521350 | 20.038% | 0.0543536 | 16.636% | 0.175710 | 0.127587 | 0.083542 |
| renewal | missed | 0.0646 | 0.0510038 | 21.047% | 0.0525570 | 18.642% | 0.171622 | 0.125621 | 0.081844 |
| renewal | segregation | 0.0522 | 0.0409595 | 21.533% | 0.0411033 | 21.258% | 0.120909 | 0.083935 | 0.059246 |
| renewal | review | 0.1738 | 0.1367842 | 21.298% | 0.1360424 | 21.725% | 0.411786 | 0.284879 | 0.195936 |
| pooled | origin | 0.0452 | 0.0362987 | 19.693% | 0.0369728 | 18.202% | 0.126045 | 0.102389 | 0.062084 |
| pooled | spurious | 0.0685 | 0.0560455 | 18.182% | 0.0553575 | 19.186% | 0.178825 | 0.132891 | 0.088091 |
| pooled | missed | 0.0673 | 0.0547501 | 18.648% | 0.0540424 | 19.699% | 0.175552 | 0.131337 | 0.086565 |
| pooled | segregation | 0.0528 | 0.0431088 | 18.354% | 0.0418649 | 20.710% | 0.122302 | 0.086054 | 0.061036 |
| pooled | review | 0.1741 | 0.1428658 | 17.940% | 0.1360595 | 21.850% | 0.410661 | 0.288773 | 0.201098 |

## Reproduction

Build the environment with the exact r1 tag recorded in check.sh. Run check.sh with the row names in the matrix. The script uses new offline ARM64 containers with automatic removal, two cores, two threads per numerical library and a 3 GiB cgroup. Each r1/<run>.json contains the returned reward, measured counts, diagnostic detail and budgets. The task manifest is r1/freeze.sha256. PUBLIC-HANDOFF.md covers the nine public files. The single public smoke checks types and shapes. The historical B and C reports apply to round 0. Independent round 1 verification remains with Role B.

Docker cleanup is recorded in r1/cleanup.log. During calibration an edit to the host wrapper caused stale shell processes to report a parse error after saving their results. The final matrix uses clean reruns, each with wrapper exit code zero. The final task remained unchanged throughout those reruns.
