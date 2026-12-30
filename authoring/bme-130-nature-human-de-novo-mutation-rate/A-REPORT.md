# Role A cohort repair

## Counterexample and resolution

The prior conditional law allowed different case mixes. The active verifier combined the independent draw with earlier loss bounds. I verified the archived modules against r2/controls.sha256 and the B control, then reproduced 896/896 and reward 1.0 in Docker. See r3/logs/before.log and r3/original. On that same draw the winner's pooled inheritance of 0.11152121321104913 and change of 0.07381854961745313 already exceed the new pooled limits of 0.10719 and 0.07200. This comparison uses the same formulas. There is no retrospective assignment of new strata to old panels.

The contract now specifies every covariate range, window spacing and endpoint outage, burst pattern, assay probability, sibling mix and chromosome boundary case. The generator crosses window density, phase stability, clone frequency, assay dropout and offspring linkage with 60 families per combination. Each of ten overlapping levels includes 960 chromosomes. Each chromosome enters the pooled scope once. There are 1920 panel checks, two integration checks and 66 numerical gates. Missing results fail closed.

## System and reference

The public driver constructs sibling subsets, corrects alternative-carriage orientation and derives correspondence distances from the installed transition weights. It evaluates both diploid length orderings for all parental assignments. The reference uses those arrays for joint inference across sibling transmissions, parental phase, tract history, offspring linkages and shared repeat errors. Its signed change calculation allows a tract boundary to cancel a backbone switch. Child probabilities integrate shared allele assignment and parental clone transmission. The trio depth mask applies after inference. The rate denominator counts two transmitted copies per callable locus. PROVENANCE.md maps these operations to the paper and repository and identifies simulator extensions.

The grader stages only the two extended modules and the protected driver. Operator entry and identity checks give execution evidence. They cannot prove how an arbitrary implementation uses intermediate values. Three unprivileged workers with distinct UIDs each receive one 640-panel batch in separate directories. All input streams exclude labels. The parent adds the eight raw totals for each cell before computing any metric. A separate whole-history calculation on a small family agreed with the oracle to within 1.8e-14. Perfect labels gave zero loss on every development panel. Checks covered six malformed outputs, class ties and double penalties for wrong signed calls. See r3/check.log, dense.py and check.py.

## Calibration and verification

The 640-family pilots exposed material variation in losses between random draws. The first two calibration batches (834685 and 871241) gave only 10.58% room on paired rate when checked on 1936773374. Including that third batch in calibration still left just 5.75% room on low-clone change for 3142436251. Both runs passed the binary test. Neither qualifies as independent validation of the final limits. See first/ and second/ for prior limits and receipts.

A two-batch pilot gave a minimum margin of 13.48% on 1818686600 and 2018206802 (pair.log). Those draws also became calibration data. The final suite has three independent 640-family batches sharing the same two CPUs. The development suite uses 834685, 3142436251 and 871241. The first full-size pilot (3094273095, 1006943703, 3794469733) passed but reached only 14.8894% margin on Dense change. I included those measurements in calibration and retired those seeds from validation. For each gate pin.py weights the four single-batch measurements, the paired pilot and the triple pilot by batch count. It divides the weighted average by 0.80 and rounds to five decimals. The final validation suite uses three new independent seeds drawn after freezing. Logs named pilot, pilotStrong and calibrate used temporary nonbinding limits and provide measurements only. The final task manifest is r3/freeze.sha256. Only the generator seed triple changes in the fresh containers. The two runs for each suite must have identical gate records. Headroom is 100 times one minus loss divided by ceiling. All decisions use unrounded losses.

Docker ran offline with two CPUs, memory and memory plus swap both capped at 3 GiB, zero GPU and a 512 MiB limit per worker. Timings cover test.sh through exit. These are direct Docker trials. No new Harbor trial is claimed.

The first four frozen runs used the default CPU placement while other verification jobs were active. Development took 109.113 and 121.050 s. Independent validation took 117.008 and 127.944 s. All checks passed identically, but two timings exceeded the 120 s authoring target. The worst still had 4.53× internal and 4.69× outer timeout room. See r3/concurrent. The follow-up timing runs restricted scheduling to the host's higher-frequency cores (5–9 and 15–19) under the same two-CPU quota. This affinity is private to timing verification. The task has no affinity setting or timing score. Default scheduling under load can exceed 120 s.

Fresh seeds [3672419154, 2364017374, 2914446634]. Across both suites headroom ranges from 17.8224% to 23.6268%. The slowest affinity-limited verification took 82.277 s, giving 7.29× outer and 7.05× internal budget. The maximum container peak was 419831808 bytes and the maximum worker peak was 147128 KiB.

## Runs

| Run (control logs use proof_ prefix) | Checks passed | Failed | Reward | Wall seconds | Container bytes |
|---|---:|---:|---:|---:|---:|
| dev1 | 1988 | 0 | 1.0 | 74.213 | 413822976 |
| dev2 | 1988 | 0 | 1.0 | 74.984 | 399572992 |
| unseen1 | 1988 | 0 | 1.0 | 82.277 | 419831808 |
| unseen2 | 1988 | 0 | 1.0 | 77.203 | 413179904 |
| nop | 1 | 1987 | 0.0 | 3.477 | 294178816 |
| standalone_bypass | 0 | 1988 | 0.0 | 0.221 | 19832832 |
| decoupled_or_static | 1922 | 66 | 0.0 | 19.766 | 354414592 |
| strong | 1966 | 22 | 0.0 | 105.725 | 393125888 |
| winner | 1923 | 65 | 0.0 | 77.931 | 780681216 |
| strongFresh | 1966 | 22 | 0.0 | 102.890 | 390201344 |
| winnerFresh | 1923 | 65 | 0.0 | 88.988 | 787693568 |
| b_strong | 1933 | 55 | 0.0 | 44.856 | 355651584 |

The untouched starter stops at measure. The standalone estimator passes smoke but replaces the protected driver. The decoupled control smooths markers independently and scores repeats locally. Strong is a-controls/strong_competent_baseline. It retains joint sibling and phase inference, contrast, clone and offspring likelihoods and exact prior tract occupancy at each row. It drops temporal dependence between those occupancies. Winner is the digest-verified a-controls/r1_winner. Both complete the full interface and fail inheritance and change in all ten levels plus the pooled scope on both draws. The additional b_strong control uses the independent B modules unchanged. It models flanking comparisons and offspring linkage while approximating tract boundaries and shared repeat variables.

## Gate comparisons

| Level | Loss | Ceiling | Dev | Room | Fresh | Room | Strong dev | Strong fresh | Winner dev | Winner fresh | B strong dev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Separated | Inheritance | 0.10970 | 0.08807294 | 19.715% | 0.08524822 | 22.290% | 0.15475098 | 0.14777036 | 0.19237938 | 0.18876652 | 0.26819909 |
| Separated | Change | 0.07320 | 0.05908140 | 19.288% | 0.05808661 | 20.647% | 0.10754077 | 0.10322109 | 0.12296717 | 0.12178007 | 0.16622981 |
| Separated | Event | 0.05632 | 0.04507931 | 19.959% | 0.04301337 | 23.627% | 0.04670124 | 0.04451696 | 0.07693397 | 0.07364510 | 0.06763882 |
| Separated | Call error | 0.04162 | 0.03355449 | 19.379% | 0.03207102 | 22.943% | 0.03481061 | 0.03317811 | 0.06124474 | 0.05880033 | 0.05066831 |
| Separated | Rate | 0.01889 | 0.01500552 | 20.564% | 0.01452541 | 23.105% | 0.01519193 | 0.01469766 | 0.02089297 | 0.01985082 | 0.01815983 |
| Separated | Recurrence | 0.07996 | 0.06439626 | 19.464% | 0.06219284 | 22.220% | 0.06549561 | 0.06338997 | 0.11883979 | 0.11495583 | 0.08252257 |
| Dense | Inheritance | 0.10502 | 0.08093687 | 22.932% | 0.08612860 | 17.988% | 0.15499291 | 0.15784761 | 0.18495214 | 0.19445127 | 0.26829704 |
| Dense | Change | 0.07094 | 0.05484455 | 22.689% | 0.05777447 | 18.559% | 0.10817186 | 0.10968266 | 0.11942496 | 0.12379416 | 0.16592178 |
| Dense | Event | 0.05611 | 0.04446901 | 20.747% | 0.04437428 | 20.916% | 0.04661947 | 0.04673643 | 0.07708508 | 0.07623204 | 0.06669616 |
| Dense | Call error | 0.04093 | 0.03234876 | 20.966% | 0.03232773 | 21.017% | 0.03416348 | 0.03418486 | 0.06088935 | 0.06010895 | 0.04980169 |
| Dense | Rate | 0.01890 | 0.01515993 | 19.789% | 0.01485648 | 21.394% | 0.01543225 | 0.01520206 | 0.02095237 | 0.02043002 | 0.01795927 |
| Dense | Recurrence | 0.07920 | 0.06244932 | 21.150% | 0.06481115 | 18.168% | 0.06418706 | 0.06669910 | 0.11745089 | 0.11739875 | 0.08151196 |
| Stable | Inheritance | 0.10467 | 0.08243140 | 21.246% | 0.08342071 | 20.301% | 0.15486669 | 0.15086523 | 0.17839943 | 0.18482822 | 0.26582162 |
| Stable | Change | 0.07091 | 0.05623050 | 20.702% | 0.05631520 | 20.582% | 0.10829562 | 0.10525757 | 0.11737429 | 0.11996349 | 0.16511412 |
| Stable | Event | 0.05669 | 0.04534651 | 20.010% | 0.04444125 | 21.607% | 0.04725843 | 0.04623320 | 0.07777858 | 0.07589689 | 0.06734124 |
| Stable | Call error | 0.04156 | 0.03335046 | 19.753% | 0.03293702 | 20.748% | 0.03502353 | 0.03430250 | 0.06126515 | 0.06015006 | 0.05024090 |
| Stable | Rate | 0.01890 | 0.01515118 | 19.835% | 0.01473482 | 22.038% | 0.01537259 | 0.01500071 | 0.02132953 | 0.02037014 | 0.01813455 |
| Stable | Recurrence | 0.08063 | 0.06431077 | 20.240% | 0.06500346 | 19.381% | 0.06584253 | 0.06618550 | 0.11878008 | 0.11709837 | 0.08256163 |
| Unstable | Inheritance | 0.10959 | 0.08588427 | 21.631% | 0.08799543 | 19.705% | 0.15490373 | 0.15598191 | 0.19757748 | 0.19880532 | 0.27063373 |
| Unstable | Change | 0.07304 | 0.05729488 | 21.557% | 0.05947002 | 18.579% | 0.10749100 | 0.10842980 | 0.12450349 | 0.12577324 | 0.16698670 |
| Unstable | Event | 0.05574 | 0.04420473 | 20.695% | 0.04294995 | 22.946% | 0.04606797 | 0.04502639 | 0.07624901 | 0.07398730 | 0.06699103 |
| Unstable | Call error | 0.04098 | 0.03255111 | 20.568% | 0.03146199 | 23.226% | 0.03395293 | 0.03306304 | 0.06086927 | 0.05876264 | 0.05022505 |
| Unstable | Rate | 0.01889 | 0.01501579 | 20.509% | 0.01464977 | 22.447% | 0.01525405 | 0.01490457 | 0.02051234 | 0.01991385 | 0.01798460 |
| Unstable | Recurrence | 0.07852 | 0.06253711 | 20.355% | 0.06199875 | 21.041% | 0.06383520 | 0.06393527 | 0.11751112 | 0.11526849 | 0.08147313 |
| Low clone | Inheritance | 0.10318 | 0.08055777 | 21.925% | 0.08042262 | 22.056% | 0.14741771 | 0.14463097 | 0.17470705 | 0.17623850 | 0.27113975 |
| Low clone | Change | 0.06923 | 0.05460692 | 21.122% | 0.05431446 | 21.545% | 0.10287755 | 0.10060387 | 0.11241062 | 0.11265047 | 0.16826396 |
| Low clone | Event | 0.05321 | 0.04250713 | 20.114% | 0.04132848 | 22.329% | 0.04417640 | 0.04311531 | 0.06246627 | 0.06075074 | 0.06248499 |
| Low clone | Call error | 0.03864 | 0.03100400 | 19.762% | 0.03035604 | 21.439% | 0.03245537 | 0.03172518 | 0.04866923 | 0.04705533 | 0.04650600 |
| Low clone | Rate | 0.01847 | 0.01457088 | 21.111% | 0.01431693 | 22.485% | 0.01476172 | 0.01458367 | 0.01816608 | 0.01733116 | 0.01723124 |
| Low clone | Recurrence | 0.07104 | 0.05668032 | 20.214% | 0.05695431 | 19.828% | 0.05799478 | 0.05866977 | 0.09389579 | 0.09382759 | 0.07332813 |
| High clone | Inheritance | 0.11094 | 0.08765607 | 20.988% | 0.09073419 | 18.213% | 0.16199134 | 0.16176427 | 0.20093046 | 0.20643082 | 0.26534326 |
| High clone | Change | 0.07459 | 0.05884553 | 21.108% | 0.06129630 | 17.822% | 0.11267072 | 0.11275043 | 0.12902453 | 0.13234629 | 0.16382987 |
| High clone | Event | 0.05921 | 0.04703533 | 20.562% | 0.04605222 | 22.222% | 0.04914067 | 0.04813301 | 0.09153454 | 0.08906817 | 0.07183939 |
| High clone | Call error | 0.04390 | 0.03489094 | 20.522% | 0.03403491 | 22.472% | 0.03651298 | 0.03563169 | 0.07344699 | 0.07180024 | 0.05395500 |
| High clone | Rate | 0.01932 | 0.01557822 | 19.367% | 0.01505677 | 22.066% | 0.01584469 | 0.01531126 | 0.02335344 | 0.02259759 | 0.01885010 |
| High clone | Recurrence | 0.08726 | 0.06951187 | 20.339% | 0.06944032 | 20.421% | 0.07102359 | 0.07086972 | 0.13817710 | 0.13480937 | 0.08985881 |
| Paired | Inheritance | 0.10194 | 0.07950527 | 22.008% | 0.08069070 | 20.845% | 0.14851635 | 0.14739211 | 0.18554424 | 0.18243101 | 0.26987243 |
| Paired | Change | 0.06882 | 0.05372608 | 21.932% | 0.05409879 | 21.391% | 0.10363046 | 0.10262714 | 0.11930503 | 0.11676149 | 0.16727372 |
| Paired | Event | 0.04581 | 0.03607981 | 21.240% | 0.03561518 | 22.255% | 0.03802980 | 0.03761978 | 0.06475878 | 0.06295208 | 0.05813386 |
| Paired | Call error | 0.03397 | 0.02672295 | 21.334% | 0.02670221 | 21.395% | 0.02841437 | 0.02825741 | 0.05281510 | 0.05083557 | 0.04416393 |
| Paired | Rate | 0.01685 | 0.01315144 | 21.950% | 0.01322415 | 21.518% | 0.01340390 | 0.01351270 | 0.01837514 | 0.01801737 | 0.01645288 |
| Paired | Recurrence | 0.07180 | 0.05708581 | 20.493% | 0.05673828 | 20.977% | 0.05853602 | 0.05837096 | 0.10949177 | 0.10622595 | 0.07622808 |
| Dropout | Inheritance | 0.11214 | 0.08860429 | 20.988% | 0.09045309 | 19.339% | 0.16098017 | 0.15920358 | 0.19099130 | 0.20090600 | 0.26663077 |
| Dropout | Change | 0.07501 | 0.05964546 | 20.483% | 0.06145409 | 18.072% | 0.11197563 | 0.11087795 | 0.12269219 | 0.12868688 | 0.16483968 |
| Dropout | Event | 0.06654 | 0.05340249 | 19.744% | 0.05167443 | 22.341% | 0.05522786 | 0.05353903 | 0.08917206 | 0.08678128 | 0.07613105 |
| Dropout | Call error | 0.04853 | 0.03912933 | 19.371% | 0.03762785 | 22.465% | 0.04051255 | 0.03904001 | 0.06925740 | 0.06796869 | 0.05625787 |
| Dropout | Rate | 0.02073 | 0.01678258 | 19.042% | 0.01601048 | 22.767% | 0.01699769 | 0.01624985 | 0.02317665 | 0.02204222 | 0.01952384 |
| Dropout | Recurrence | 0.08662 | 0.06914680 | 20.172% | 0.06956932 | 19.684% | 0.07054594 | 0.07106844 | 0.12614789 | 0.12524797 | 0.08738427 |
| Slow relay | Inheritance | 0.10844 | 0.08575997 | 20.915% | 0.08536730 | 21.277% | 0.15568095 | 0.15447797 | 0.18770926 | 0.19174721 | 0.26516853 |
| Slow relay | Change | 0.07287 | 0.05823526 | 20.083% | 0.05759383 | 20.964% | 0.10860659 | 0.10768252 | 0.12044676 | 0.12372152 | 0.16438145 |
| Slow relay | Event | 0.05829 | 0.04739579 | 18.690% | 0.04561082 | 21.752% | 0.04938115 | 0.04765023 | 0.08030118 | 0.07645214 | 0.06996923 |
| Slow relay | Call error | 0.04283 | 0.03497752 | 18.334% | 0.03358178 | 21.593% | 0.03649919 | 0.03504881 | 0.06359044 | 0.06031510 | 0.05238985 |
| Slow relay | Rate | 0.01928 | 0.01537057 | 20.277% | 0.01508664 | 21.750% | 0.01565086 | 0.01536632 | 0.02159253 | 0.02050602 | 0.01841419 |
| Slow relay | Recurrence | 0.08130 | 0.06576336 | 19.110% | 0.06472927 | 20.382% | 0.06709910 | 0.06635006 | 0.12174656 | 0.11719159 | 0.08449624 |
| Fast relay | Inheritance | 0.10587 | 0.08259986 | 21.980% | 0.08610389 | 18.670% | 0.15409412 | 0.15241162 | 0.18886788 | 0.19213473 | 0.27127107 |
| Fast relay | Change | 0.07108 | 0.05527907 | 22.230% | 0.05822907 | 18.080% | 0.10717943 | 0.10602768 | 0.12157186 | 0.12208323 | 0.16770197 |
| Fast relay | Event | 0.05416 | 0.04218075 | 22.118% | 0.04181041 | 22.802% | 0.04397146 | 0.04364094 | 0.07375767 | 0.07345598 | 0.06439453 |
| Fast relay | Call error | 0.03973 | 0.03094404 | 22.114% | 0.03083906 | 22.378% | 0.03249571 | 0.03233822 | 0.05857192 | 0.05861132 | 0.04810161 |
| Fast relay | Rate | 0.01851 | 0.01479394 | 20.076% | 0.01429356 | 22.779% | 0.01497194 | 0.01453404 | 0.02023934 | 0.01977980 | 0.01770174 |
| Fast relay | Recurrence | 0.07782 | 0.06102772 | 21.578% | 0.06230522 | 19.937% | 0.06253071 | 0.06378560 | 0.11447302 | 0.11519003 | 0.07949005 |
| Pooled | Inheritance | 0.10719 | 0.08418630 | 21.461% | 0.08573787 | 20.013% | 0.15488533 | 0.15344410 | 0.18829255 | 0.19194185 | 0.26825347 |
| Pooled | Change | 0.07200 | 0.05676851 | 21.155% | 0.05791361 | 19.564% | 0.10789155 | 0.10685496 | 0.12101362 | 0.12290179 | 0.16605889 |
| Pooled | Event | 0.05621 | 0.04477270 | 20.347% | 0.04369585 | 22.263% | 0.04666016 | 0.04563000 | 0.07700989 | 0.07494242 | 0.06716524 |
| Pooled | Call error | 0.04127 | 0.03294874 | 20.163% | 0.03219976 | 21.978% | 0.03448550 | 0.03368298 | 0.06106620 | 0.05945659 | 0.05023293 |
| Pooled | Rate | 0.01890 | 0.01508329 | 20.194% | 0.01469237 | 22.263% | 0.01531314 | 0.01495274 | 0.02092283 | 0.02014336 | 0.01805935 |
| Pooled | Recurrence | 0.07958 | 0.06342561 | 20.300% | 0.06351939 | 20.182% | 0.06484151 | 0.06507050 | 0.11814406 | 0.11618735 | 0.08201641 |

## Reproduction

From the authoring directory run `bash r3/reproduce.sh`. Raw receipts in r3/logs include loss values and individual check outcomes. The final public file manifest is PUBLIC-HANDOFF.md.
