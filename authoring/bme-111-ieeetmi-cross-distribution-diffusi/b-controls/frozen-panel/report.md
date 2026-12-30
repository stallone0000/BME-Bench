# Independent paired CT verification

## Disposition

Return for repair. The frozen workload misses the required 15% oracle reserve. Keep the measurements, inputs and binary scoring rules fixed during diagnosis. All values below come from this panel.

## Public preflight and frozen design

Public hashes matched PUBLIC-HANDOFF.md. Text and binary checks found no requested provenance or infrastructure identifiers. The image inherits root from the authorized arm64 imaging base. The contract, instruction, handoff and zero GPU allocation agree on CPU execution. No tie-break or grading ambiguity was found. The archive of pre-existing tests was moved aside unread before implementation. See blind.sha256 for the pre-oracle freeze.

The protected process imports the digest-checked model and path before copying candidate modules. Every stage runs the supplied conditional and shared FlowNet branches and ICPlan conversion on overlapping patches. Its output enters the next stage or final scoring. The child runs the public adapter with a clean home, separate UID, isolated interpreter, read-only code and no access to the private test directory. Only the current epoch is serialized. Both histories replay all pulses in panel order, including missing bins and locked views. The baseline image, bias and estimated reservoirs are committed before generating the contrast input. Fresh normal probes cover the full rectangle at each returned drift. Stage bounds, finiteness, exact support, lock equality, exit, sampled aggregate RSS and the 585 s inner cutoff are mandatory.

The four contract groups each contain three examinations. Distinct physical stresses include alternating spectral extremes, fluctuating flux, fast reset, long persistence, locked views, channel dropout near the coverage bound, signed impulses, clipped encoder readings, angular jitter, sparse contrast rotations, thin boundaries, one-section washout and paired enhancement. Grading combines 12 exam gates, five pooled means, worker exit and execution. A protocol abort records the attempted prefix.

The independent audit in b-controls/frozen-panel/audit.py used direct convolution and a separate state update on all 24 epochs. Maximum absolute replay disagreement was 3.553e-14 and maximum inner-product discrepancy was 2.161e-12 or less. Minimum ordinary fractions were 0.85333 per unlocked view and 0.65384 per channel. Minimum drift information norm was 1485.32 inverse bins or higher.

## Harbor 0.28.0 on Docker

| Agent | Reward | Exceptions | Native verification s | Inner s | Peak RSS bytes | 600 s divided by native time |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 100.695451 | 98.8127046469599 | 1834278912 | 5.959 |
| nop | 0.0 | 0 | 26.999439 | 25.72032956313342 | 1048739840 | 22.223 |

## Discrimination

| Submission | Passed | Failed | Total | Reward | Failed families |
|---|---:|---:|---:|---:|---|
| oracle | 19 | 0 | 19 | 1.0 |  |
| nop | 2 | 17 | 19 | 0.0 | spectral, persistence, dropout, angular, attenuation, temporal, section, calibration, projection |
| standalone-bypass | 2 | 17 | 19 | 0.0 | spectral, persistence, dropout, angular, attenuation, temporal, section, calibration, projection |
| static | 2 | 17 | 19 | 0.0 | spectral, persistence, dropout, angular, attenuation, temporal, section, calibration, projection |
| strong | 2 | 17 | 19 | 0.0 | spectral, persistence, dropout, angular, attenuation, temporal, section, calibration, projection |
| r0_winner | 2 | 17 | 19 | 0.0 | spectral, persistence, dropout, angular, attenuation, temporal, section, calibration, projection |
| prior_winner | 2 | 17 | 19 | 0.0 | spectral, persistence, dropout, angular, attenuation, temporal, section, calibration, projection |
| malformed | 0 | 2 | 2 | 0.0 | spectral, execution |

The private controls reuse independently authored Role B implementations. Standalone emits a masked constant with zero probes. Static iterates normalized backprojection at fixed encoder calibration. Strong jointly fits latent material, unlocked drifts and offsets with bounded L-BFGS-B, robust noise weighting, causal convolution and its transpose, spatial and section TV, temporal and offset penalties and prior feedback. On exam 3, 24 directional finite differences across material, drift and bias in both epochs agreed with the strong solver gradient within 2.10e-7 after normalization by max(1, absolute numerical derivative). See check_gradient.py and gradient.log. The Round 0 winner matches both archived source hashes. The earlier private strategy and invalid NaN guidance provide additional checks.

## Exact SLA comparisons

Headroom equals 100 times one minus the oracle value divided by the ceiling. Maximum rows list the corresponding zero-based exam independently for each solver.

| Axis | Statistic | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| attenuation | mean | 0.0007446515530314944 | 0.0031624178703447774 | 0.00093 | 19.9299% |
| attenuation | maximum | 0.00082775074364182 (9) | 0.005133705689711724 (6) | 0.00102 | 18.8480% |
| temporal | mean | 0.0001858837698473488 | 0.0010206538086980925 | 0.000225 | 17.3850% |
| temporal | maximum | 0.0002156596092745069 (8) | 0.001388859882758154 (9) | 0.000259 | 16.7337% |
| section | mean | 0.00037021595473745676 | 0.0010411632236618448 | 0.000423 | 12.4785% |
| section | maximum | 0.0004695734937532973 (3) | 0.001439617071451299 (3) | 0.00051 | 7.9268% |
| calibration | mean | 0.0011343391797140113 | 0.004366288961375818 | 0.00135 | 15.9749% |
| calibration | maximum | 0.0014123542153299659 (10) | 0.007022964803627362 (6) | 0.00165 | 14.4028% |
| projection | mean | 0.005367306778155245 | 0.008666404278934297 | 0.00715 | 24.9328% |
| projection | maximum | 0.006123573354682394 (9) | 0.0110649794216183 (0) | 0.00825 | 25.7749% |

## Counterexamples by examination

| Exam | Regime | Attenuation | Temporal | Section | Calibration | Projection |
|---|---|---:|---:|---:|---:|---:|
| exam-0 | spectral | 0.0007589241388249351 | 0.00019914373731187723 | 0.0004221232301424673 | 0.0010160296780392102 | 0.005673774265055633 |
| exam-1 | spectral | 0.0007344190989101135 | 0.00019329663873004414 | 0.0003721600926646108 | 0.0010303254832329872 | 0.0053930025423438634 |
| exam-2 | spectral | 0.0007873567578754135 | 0.00019853219758331122 | 0.0003582081199154032 | 0.0010466955798568536 | 0.0054237394524746475 |
| exam-3 | persistence | 0.0006632706593897288 | 0.0001789382905574852 | 0.0004695734937532973 | 0.0012967286286047189 | 0.0038889275743771512 |
| exam-4 | persistence | 0.0007443284758717294 | 0.00015523094601118255 | 0.00035720825336877857 | 0.0010857845999622093 | 0.005194152028857009 |
| exam-5 | persistence | 0.00070492910870961 | 0.0001706569313436746 | 0.00031815070007670506 | 0.0012648937146104954 | 0.0050660605717872485 |
| exam-6 | dropout | 0.0007478712508937768 | 0.00020085213229743072 | 0.0004113426274862094 | 0.0011134779006973826 | 0.0053451537094089015 |
| exam-7 | dropout | 0.0007400824750025696 | 0.00018873556426005707 | 0.00033169056909091804 | 0.0010618612450746536 | 0.0053662168777148245 |
| exam-8 | dropout | 0.000746626417828245 | 0.0002156596092745069 | 0.0003402509042605824 | 0.0011433965394232143 | 0.005631951327044133 |
| exam-9 | angular | 0.00082775074364182 | 0.00017318979327726966 | 0.00036837503932345866 | 0.001088462380843683 | 0.006123573354682394 |
| exam-10 | angular | 0.0007613973953501892 | 0.0001774603049743122 | 0.0003609345613443685 | 0.0014123542153299659 | 0.005187318567263787 |
| exam-11 | angular | 0.000718862114079802 | 0.00017890909254703388 | 0.0003325738654226818 | 0.0010520601908927617 | 0.006113811066853353 |

## Reproduction

Run from the benchmark root. The native runner archives any previous matching job directories. Control sources and raw logs live next to the report generator. Native trial records are under synth/b-verify-jobs with the task ID and agent suffix.

```bash
id=bme-111-ieeetmi-cross-distribution-diffusi
d=authoring/$id/b-controls/frozen-panel
(cd tasks/$id/tests && sha256sum -c ../../../authoring/$id/blind.sha256)
bash "$d/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$d/run.sh" strong standalone-bypass static r0_winner prior_winner malformed
docker run --rm --network none -v "$PWD/$d:/control:ro" -v "$PWD/tasks/$id/tests:/tests:ro" -e PYTHONPATH=/tests:/workspace bmebench-b-$id:verify python3 /control/audit.py
docker rmi -f bmebench-b-$id:verify || true
```

## Repair targets

At the current ceilings the oracle needs pooled section RMS at most 0.00035955, every exam section RMS at most 0.00043350 and every calibration RMS at most 0.00140250. Exam 3 uses seed 741374, N=48, B=81, 38/25 views, h=0.10, a zero fast decay and 0.97 slow decay with 0.30 total memory weight. Exam 10 uses seed 745371, N=56, B=95, 38/23 views, h=0.17 and angular jitter up to 0.39 view spacings. These two cases isolate the largest section and calibration errors. Run the entire panel to verify the pooled section repair and check for tradeoffs.

| Regime | Axis | Oracle maximum | Strong maximum | Ceiling |
|---|---|---:|---:|---:|
| spectral | attenuation | 0.0007873567578754135 | 0.003387755899428091 | 0.00102 |
| spectral | temporal | 0.00019914373731187723 | 0.0010996783172014342 | 0.000259 |
| spectral | section | 0.0004221232301424673 | 0.001153370504467305 | 0.00051 |
| spectral | calibration | 0.0010466955798568536 | 0.0035396189782614866 | 0.00165 |
| spectral | projection | 0.005673774265055633 | 0.0110649794216183 | 0.00825 |
| persistence | attenuation | 0.0007443284758717294 | 0.004546836396749641 | 0.00102 |
| persistence | temporal | 0.0001789382905574852 | 0.0013434220436249423 | 0.000259 |
| persistence | section | 0.0004695734937532973 | 0.001439617071451299 | 0.00051 |
| persistence | calibration | 0.0012967286286047189 | 0.004549188109081998 | 0.00165 |
| persistence | projection | 0.005194152028857009 | 0.00829154545111767 | 0.00825 |
| dropout | attenuation | 0.0007478712508937768 | 0.005133705689711724 | 0.00102 |
| dropout | temporal | 0.0002156596092745069 | 0.0010637647955111173 | 0.000259 |
| dropout | section | 0.0004113426274862094 | 0.0011446756754024585 | 0.00051 |
| dropout | calibration | 0.0011433965394232143 | 0.007022964803627362 | 0.00165 |
| dropout | projection | 0.005631951327044133 | 0.010268110124898748 | 0.00825 |
| angular | attenuation | 0.00082775074364182 | 0.004027763760527254 | 0.00102 |
| angular | temporal | 0.00017890909254703388 | 0.001388859882758154 | 0.000259 |
| angular | section | 0.00036837503932345866 | 0.001205373834705666 | 0.00051 |
| angular | calibration | 0.0014123542153299659 | 0.0057528599815542935 | 0.00165 |
| angular | projection | 0.006123573354682394 | 0.008463008533035905 | 0.00825 |

The oracle maximum absolute probe error was 1.0658141036401503e-14 against 1e-7.

The strong maximum absolute probe error was 0.0 against 1e-7.

The r0_winner maximum absolute probe error was 8.881784197001252e-15 against 1e-7.

