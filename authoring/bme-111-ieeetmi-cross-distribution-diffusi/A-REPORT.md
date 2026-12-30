# Role A repair of paired CT reconstruction

The active independent verifier checks 12 two-epoch examinations and 355 mandatory conditions. The older 19-check audit covers a different revision. The independent scans, probes, equations, stage order, fixed assets and error definitions are unchanged. The candidate in panel/run14 passed all 355 original checks before any threshold edits. The release further improves section agreement and reduces variation between channel estimates. The three rows below compare its measurements against the original limits.

## Numerical repair

The original baseline fit left a persistent localized error at a blurred tissue boundary. It carried into the second epoch and largely canceled in the temporal metric. A short iteration pilot also failed on another high-blur scan. The solver now allows more iterations for the first rotation when h exceeds 0.18, where recovering high spatial frequencies is more ill-conditioned. It strengthens the section penalty only in the last continuation stage. The final channel estimate gives 70% weight to the baseline fit, which uses more views. The terminal prior can add small positive air values even on a clean phantom. The solver interpolates its two velocity branches at 0.65 and uses the same guidance for predicting the constrained terminal displacement. Complete detector replay measures the net effect on projection fidelity.

| Reported defect | Original | Repaired | Original ceiling | Repaired margin against original |
|---|---:|---:|---:|---:|
| 5/attenuation | 0.00114046396329 | 0.000830127663349 | 0.00102 | 18.615% |
| 5/section | 0.000929396918357 | 0.000312735428955 | 0.00075 | 58.302% |
| projection | 0.0063026534902 | 0.00565417288304 | 0.00715 | 20.921% |

The release tightens eight ceilings to keep the five pooled errors and their worst-exam limits competitive. The attenuation maximum and projection mean stay fixed. The original data, metrics and verifier logic remain intact. Margins use 100 × (1 − error / ceiling) on unrounded values. The summary tables give the pooled and worst-case margins across all examinations. The individual values make the maximum within each three-exam group independently checkable.

## Execution path

Each rotation uses two sparse fan-beam matrices, a drift-dependent three-bin response, two spectral transmissions, two causal reservoirs and additive channel bias. The solver imputes missing pulse flux, initializes the baseline with conjugate gradients, then optimizes a robust data term in material coordinates with spatial, sectional, temporal and calibration penalties. It differentiates the exposure history in reverse pulse order. The registered contrast scan receives committed baseline memory and offset estimates. No second-epoch information can change a first-epoch score.

The protected parent uses the source-derived FlowNet conditional and null branches and ICPlan velocity-to-score conversion on every update, including the 24 terminal images. All 96 outputs feed the following step or enter scoring. Local predictions in the solver leave the protected calls intact. A separate detector implementation in the verifier recursively replays clean and estimated exposures, including invalid bins. The worker receives only the current epoch and runs a copied pair of editable modules. The oracle installer reads only solution sources and the supplied starter.

Both starter and installed smoke tests passed. Across all 24 rotations, panel/check.log gives maximum errors of 4.27e−14 for inverse transmission, 5.07e−14 for readout, 9.10e−13 for the projected inner-product identity and 9.86e−9 for the central-difference check of the nonlinear pullback. These upper bounds are rounded upward. The contract specifies coordinates, ray precedence at grid ties, per-view padding, reflected response edges, pulse ordering, state boundaries, stage and probe order, locks, exact calibration averaging, inclusive comparisons and handling of tied maxima.


## Role B panel

| Error | Mean | Limit | Margin | Maximum | Limit | Margin | Exam index |
|---|---:|---:|---:|---:|---:|---:|---:|
| attenuation | 0.0007319553296 | 0.00093 | 21.295% | 0.0008301276633 | 0.00102 | 18.615% | 5 |
| temporal | 0.0001766932257 | 0.000225 | 21.470% | 0.0002033206628 | 0.000259 | 21.498% | 9 |
| section | 0.0003236006731 | 0.000423 | 23.499% | 0.0004134343144 | 0.00051 | 18.934% | 9 |
| calibration | 0.001084303885 | 0.00135 | 19.681% | 0.001300319488 | 0.00165 | 21.193% | 0 |
| projection | 0.005654172883 | 0.00715 | 20.921% | 0.006280836377 | 0.00825 | 23.869% | 5 |

| Exam | Attenuation | Temporal | Section | Calibration | Projection |
|---|---:|---:|---:|---:|---:|
| spectrum 0 | 0.000764937143 | 0.000189175564 | 0.000336395765 | 0.00130031949 | 0.00551808202 |
| spectrum 1 | 0.000728362494 | 0.000169351996 | 0.000278217086 | 0.00104968728 | 0.0058314 |
| spectrum 2 | 0.000676779435 | 0.000167317561 | 0.000327254517 | 0.000943345048 | 0.00538550863 |
| persistence 3 | 0.00074625621 | 0.000173897695 | 0.000351473205 | 0.00129351702 | 0.00504425582 |
| persistence 4 | 0.000789208903 | 0.000170555427 | 0.00034779768 | 0.000980943013 | 0.00568662068 |
| persistence 5 | 0.000830127663 | 0.000163524826 | 0.000312735429 | 0.0011416087 | 0.00628083638 |
| dropout 6 | 0.00075644741 | 0.000198168029 | 0.000320529494 | 0.00108248153 | 0.00579465137 |
| dropout 7 | 0.000643616023 | 0.000168709852 | 0.000269430917 | 0.0010818573 | 0.00479942062 |
| dropout 8 | 0.00073159888 | 0.000166025206 | 0.000281031747 | 0.00089743173 | 0.00611323862 |
| sparse 9 | 0.00071917423 | 0.000203320663 | 0.000413434314 | 0.000994925427 | 0.00521253372 |
| sparse 10 | 0.000724053792 | 0.000177313285 | 0.000312811375 | 0.0012631866 | 0.00602680073 |
| sparse 11 | 0.000672901772 | 0.000172958603 | 0.000332096547 | 0.000982343483 | 0.00615672603 |

## Validation panel

| Error | Mean | Limit | Margin | Maximum | Limit | Margin | Exam index |
|---|---:|---:|---:|---:|---:|---:|---:|
| attenuation | 0.0007412338234 | 0.00093 | 20.297% | 0.0008354057612 | 0.00102 | 18.097% | 3 |
| temporal | 0.0001767644688 | 0.000225 | 21.438% | 0.0002190194332 | 0.000259 | 15.437% | 3 |
| section | 0.0003448517485 | 0.000423 | 18.475% | 0.0004150682735 | 0.00051 | 18.614% | 7 |
| calibration | 0.001056411274 | 0.00135 | 21.747% | 0.001351005685 | 0.00165 | 18.121% | 9 |
| projection | 0.005700962313 | 0.00715 | 20.266% | 0.006640101362 | 0.00825 | 19.514% | 11 |

| Exam | Attenuation | Temporal | Section | Calibration | Projection |
|---|---:|---:|---:|---:|---:|
| spectrum 0 | 0.000707355223 | 0.000195231981 | 0.000352407662 | 0.00111136595 | 0.00502786164 |
| spectrum 1 | 0.000688144618 | 0.000182780952 | 0.000303305171 | 0.00101991878 | 0.00494366394 |
| spectrum 2 | 0.000713901518 | 0.000163650897 | 0.000359922651 | 0.000932014982 | 0.00572279384 |
| persistence 3 | 0.000835405761 | 0.000219019433 | 0.000400208502 | 0.00118672702 | 0.00446221444 |
| persistence 4 | 0.000766312661 | 0.000162872043 | 0.000334508501 | 0.00105185692 | 0.00573868371 |
| persistence 5 | 0.000716123335 | 0.000157168111 | 0.000315276225 | 0.00112706204 | 0.00580471456 |
| dropout 6 | 0.000780117244 | 0.000184004599 | 0.000342440376 | 0.00112920141 | 0.00580788445 |
| dropout 7 | 0.000762021788 | 0.000176718638 | 0.000415068274 | 0.00086253559 | 0.00574609915 |
| dropout 8 | 0.000687086708 | 0.000168093422 | 0.000342861401 | 0.000960807825 | 0.00615885849 |
| sparse 9 | 0.000768232983 | 0.000182269797 | 0.000298894289 | 0.00135100569 | 0.00596916611 |
| sparse 10 | 0.000779801798 | 0.000171325964 | 0.000344512281 | 0.00101411708 | 0.00638950606 |
| sparse 11 | 0.000690302244 | 0.000158037788 | 0.000328815648 | 0.000930321991 | 0.00664010136 |

## Unseen stress panel

| Error | Mean | Limit | Margin | Maximum | Limit | Margin | Exam index |
|---|---:|---:|---:|---:|---:|---:|---:|
| attenuation | 0.000745976938 | 0.00093 | 19.787% | 0.0008297897008 | 0.00102 | 18.648% | 9 |
| temporal | 0.0001746833758 | 0.000225 | 22.363% | 0.0001970962216 | 0.000259 | 23.901% | 6 |
| section | 0.0003287329222 | 0.000423 | 22.285% | 0.0003906971325 | 0.00051 | 23.393% | 3 |
| calibration | 0.00104530771 | 0.00135 | 22.570% | 0.001337268845 | 0.00165 | 18.953% | 3 |
| projection | 0.005735085046 | 0.00715 | 19.789% | 0.006758671439 | 0.00825 | 18.077% | 11 |

| Exam | Attenuation | Temporal | Section | Calibration | Projection |
|---|---:|---:|---:|---:|---:|
| spectrum 0 | 0.000781726191 | 0.000193633269 | 0.000333556774 | 0.00128579985 | 0.00568976315 |
| spectrum 1 | 0.000804047721 | 0.000178444546 | 0.000336096648 | 0.0009195614 | 0.00675764012 |
| spectrum 2 | 0.000686473746 | 0.000168376821 | 0.00027421574 | 0.000913374904 | 0.00563957723 |
| persistence 3 | 0.000743385037 | 0.000176893268 | 0.000390697133 | 0.00133726884 | 0.00484212731 |
| persistence 4 | 0.000742965098 | 0.00016135998 | 0.000350242395 | 0.0010332471 | 0.00501696852 |
| persistence 5 | 0.000711897663 | 0.00015190596 | 0.00030142476 | 0.000974234128 | 0.00543968099 |
| dropout 6 | 0.00076256238 | 0.000197096222 | 0.000390571957 | 0.00100078619 | 0.00534903152 |
| dropout 7 | 0.000726712759 | 0.000174537891 | 0.000299920591 | 0.000977510947 | 0.00574327195 |
| dropout 8 | 0.000766240016 | 0.000177415468 | 0.000289764575 | 0.000870898947 | 0.00576073602 |
| sparse 9 | 0.000829789701 | 0.000168717089 | 0.000347716257 | 0.00119541702 | 0.00635529491 |
| sparse 10 | 0.000677451503 | 0.000179436505 | 0.000312875351 | 0.00115276058 | 0.00546825739 |
| sparse 11 | 0.000718471442 | 0.000168383493 | 0.000317712886 | 0.000882832603 | 0.00675867144 |

## Verification and discrimination

| Run | Reward | Pass | Fail | Seconds | Sampled RSS bytes | Failed pooled axes | Failed exam groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 355 | 0 | 107.291 | 1816035328 | 0 | 0 |
| dev2 | 1.0 | 355 | 0 | 66.293 | 1815515136 | 0 | 0 |
| fresh1 | 1.0 | 355 | 0 | 118.034 | 1838071808 | 0 | 0 |
| fresh2 | 1.0 | 355 | 0 | 61.215 | 1809211392 | 0 | 0 |
| blind1 | 1.0 | 355 | 0 | 125.556 | 1820475392 | 0 | 0 |
| blind2 | 1.0 | 355 | 0 | 64.948 | 1782915072 | 0 | 0 |
| blind3 | 1.0 | 355 | 0 | 67.253 | 1775259648 | 0 | 0 |
| nop | 0.0 | 98 | 257 | 32.460 | 1060278272 | 5 | 4 |
| standalone_bypass | 0.0 | 98 | 257 | 36.131 | 1052508160 | 5 | 4 |
| decoupled_or_static | 0.0 | 290 | 65 | 39.091 | 1034653696 | 5 | 4 |
| strong_competent_baseline | 0.0 | 296 | 59 | 189.135 | 1093476352 | 5 | 4 |

| Strong control | Mean | Maximum | Failed exams |
|---|---:|---:|---:|
| attenuation | 0.003449190505 | 0.005712993566 | 12/12 |
| temporal | 0.001210039705 | 0.001754473837 | 12/12 |
| section | 0.0009251028823 | 0.001507642364 | 12/12 |
| calibration | 0.00464414083 | 0.006135354136 | 12/12 |
| projection | 0.008159700974 | 0.01030663228 | 6/12 |

## Execution checks

- dev1 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.
- dev2 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.
- fresh1 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.
- fresh2 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.
- blind1 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.
- blind2 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.
- blind3 passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were 0 and 0 against 1e−7.

Every run also requires the fixed dependency check, 60 examination ceilings, five means and a clean exit. Bounds include finite real arrays, shape, mask, locked encoder equality, drift, channel, token and guidance limits. There is no partial credit. Every repeat matched all 355 case records exactly in its suite.

## Controls and reproduction

The four controls are in a-controls/panel. Nop leaves the workspace untouched. The separate LSQR program uses the public smoke acquisition and saves its own reconstruction without changing the engine. Its failure verifies the submission boundary only. The static solver uses normalized backprojection updates with the encoder fixed. Static and strong are copies of the independent Role B modules. Strong implements the full spectral and causal response, its derivative, free-view calibration and bounded optimization with robust fidelity, spatial and through-plane variation, temporal and flat-field penalties and prior feedback. It allows 380, 450, 530 and 650 iterations at successive stages. Its operator and protocol checks pass.

The development panel is Role B's 12 examinations. An initial validation panel used a disjoint block of 12 acquisition seeds starting at 39174652 and new probe seeds starting at 8135063. The final blind panel starts at 60593219 with probe seeds from 2851077. The reconstruction code was frozen before that panel ran. The final ceilings use its measurements as well as the development and validation panels. Thus its seeds were unseen by the solver design, and it contributed to threshold calibration. The full release was then rerun twice per panel. All three use the four groups of three physical settings. Within each examination anatomy, offsets, drift, view angles, pulse parameters, noise, missing data and outliers are sampled from the simulator. The stress suite uses the same anatomy model, so this is a seed generalization check with limited anatomical diversity. The experiments provide no clinical safety evidence.

From the authoring directory run bash panel/freeze.sh to build the authorized image and run the offline checks. The Docker commands use --rm, no network, two CPU cores, a 3 GiB memory cap and no GPU. The image runs as root and the worker as UID 65534. Harbor allocates 4096 MiB with a separate 3 GiB sampled RSS guard. The native oracle command is in panel/native.sh. The release file hashes are in panel/release.sha256 and public hashes in PUBLIC-HANDOFF.md. The original independent tests remain in panel/frozen and match b-controls/frozen.sha256. The original solver is in panel/original. For comparison run bash panel/run.sh comparison "$PWD/../../tasks/$(basename "$PWD")/solution" "$PWD/panel/frozen" with the release image present.

A pre-release Harbor 0.28.0 run in panel/calibration/jobs returned 1.0 with zero exceptions in 126.106 inner seconds during concurrent testing. This exceeded the 120-second target. The solver was already fixed. Subsequent edits adjusted only error ceilings and their public table. The host is shared and elapsed times vary with contention. Times below refer to the final release. The controls have the same 585 s cleanup cutoff and are measured separately from oracle timing.


Harbor 0.28.0 job native-1798583936, trial bme-111-ieeetmi-cross-distributi__MDRRAiD, completed without exception. The oracle matched all 355 development records with reward 1.0 in 86.637 inner seconds and 1813786624 peak sampled RSS bytes.

The first blind run under concurrent load took 125.556 s. It passed the native resource gates and exceeded the 120 s authoring target. A third blind run followed the second for a consecutive pair under that target. All three receipts are included.

The slowest time across the consecutive pairs and native check was 118.034 s. Including the slow first blind run, the 600 s timeout provided 4.78× headroom. Maximum sampled oracle RSS was 1838071808 bytes. Sampling can miss shorter peaks.
