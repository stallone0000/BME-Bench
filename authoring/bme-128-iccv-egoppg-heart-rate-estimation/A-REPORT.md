# Role A repair verification

## Result

Native Harbor oracle reward 1.0 with no exception. Verifier duration 60.962 s, giving 9.84× margin against 600 s. Trial evidence lives under repair/jobs/oracle-1798578246. The runtime uses two CPU cores and no GPU. Each direct Docker run had networking disabled and a 3 GiB memory limit. The table reports guard seconds and full cgroup peak bytes. Timing does not contribute to accuracy.

## Reproduction and changes

The original solution scored 115/116 in Docker on the hash-verified frozen independent suite. The old rest Motion of 0.093876 exceeded 0.0466. The independent optical baseline passed all 116. The final solution on that same suite achieved rest Motion 0.021422989 and gait Motion 0.010805845, both below 0.03961. The frozen tests and previous solution remain in repair/frozen and repair/old. The original counterexample is retained for regression only.

Opposing image gradients allowed cancellation by spatial pooling. The new simulator preserves the gradients and adds delayed, same-direction movement of skin relative to the camera, with spatial variation, mount drift, quadratic distortion and broadband vibration. Trim sees the common exposure but stays fixed to the camera. The 12-bit renderer uses intensity-dependent noise of 9–18 counts RMS at 2000 counts. The 12 regimes cover rest, slow pulse, effort, ramp, cadence crossing, gait, slip, exposure flicker, blinks, high noise, recovery and glare. A noisy four-record stress group exceeded the preliminary Motion limit. Development now includes that group and the initial four captures per regime, with equal frequency representation. No difficult cases were removed.

The oracle undoes the acquisition gains and performs robust spatial pooling after exposure compensation. Above-band optical coupling determines regularization. A weighted delayed inertial fit with nonlinear and drifting terms is refined jointly with locally varying pulse harmonics. Spectral tracking and complex phase refinement protect pulse energy near cadence crossings and drive the four-second readout. No profile names, seed values or label data enter the solution.

The grader invokes the fixed upstream-derived difference, spatial gate, IMU-to-optical cross-attention and integration path for every capture. The crossing probe in repair/path.log recorded one ChannelPool, Conv2d, SpatialAttentionGate and MultiheadAttention call each. The RMS difference between calibrated and unit-gain reconstructions was 1.409 times the RMS of the calibrated waveform. The solver runs in separate optical and rate processes with only the latter receiving the integrated waveform. The sensor digest is pinned. Only two changed modules are accepted. This separation is for functional evaluation and does not guarantee security against hostile native code.

## Quantitative gates

Margins equal 100 × (1 − error / limit). The five pooled limits bind simultaneously. Each local column shows the largest of 12 regime means and therefore the minimum margin for that metric. Individual easier regimes have more room. All unrounded comparisons and per-capture errors are in repair/*.json.

|Suite|Axis|Pooled|Limit|Margin|Worst regime|Error|Limit|Margin|
|---|---|---:|---:|---:|---|---:|---:|---:|
|dev|Wave|0.06428381|0.08|19.65%|dim|0.08656891|0.111|22.01%|
|dev|Burst|0.08313854|0.1|16.86%|dim|0.10701412|0.146|26.70%|
|dev|Motion|0.01359242|0.01615|15.84%|dim|0.02029393|0.025|18.82%|
|dev|Rate|0.09508226|0.114|16.59%|dim|0.12503800|0.19|34.19%|
|dev|Change|0.13618656|0.164|16.96%|dim|0.18663056|0.274|31.89%|
|unseen|Wave|0.06349831|0.08|20.63%|dim|0.08662115|0.111|21.96%|
|unseen|Burst|0.07974709|0.1|20.25%|dim|0.10372458|0.146|28.96%|
|unseen|Motion|0.01236419|0.01615|23.44%|rest|0.01808729|0.025|27.65%|
|unseen|Rate|0.09376889|0.114|17.75%|dim|0.14794621|0.19|22.13%|
|unseen|Change|0.13506274|0.164|17.64%|dim|0.20465736|0.274|25.31%|
|blind|Wave|0.06451202|0.08|19.36%|dim|0.09324661|0.111|15.99%|
|blind|Burst|0.08261072|0.1|17.39%|dim|0.12139812|0.146|16.85%|
|blind|Motion|0.01268636|0.01615|21.45%|dim|0.01762423|0.025|29.50%|
|blind|Rate|0.09594195|0.114|15.84%|dim|0.15717082|0.19|17.28%|
|blind|Change|0.13420052|0.164|18.17%|dim|0.23018155|0.274|15.99%|
|holdout|Wave|0.06259177|0.08|21.76%|dim|0.08601242|0.111|22.51%|
|holdout|Burst|0.07798461|0.1|22.02%|dim|0.10467775|0.146|28.30%|
|holdout|Motion|0.01235526|0.01615|23.50%|rest|0.01672356|0.025|33.11%|
|holdout|Rate|0.08880568|0.114|22.10%|dim|0.12276560|0.19|35.39%|
|holdout|Change|0.12604907|0.164|23.14%|dim|0.17831892|0.274|34.92%|

Each oracle run passed all 96 capture checks, 65 error limits, two exact replays and the pipeline check. Capture checks include floating shapes, finiteness, terminal zero, nonzero cropped waveform variance and all 27 rates within bounds. Discrete gates require exact compliance. The two runs per suite had identical case records. Development seed roots are 842917 and 398407213. The independent calibration roots 715621827 and 690392575 informed the final ceilings. The stress roots 530175013 and 870667091 revealed a high-noise deficit. Trim disagreement now controls additional harmonic denoising and brought the local errors below the margin targets before recalibration. The final independent roots 610637791 and 156091123 were evaluated after locking the files in repair/locked.sha256. The algorithm and renderer remained fixed. I then tightened all five pooled and all five local ceilings to avoid excess slack. The final file hashes are in repair/final.sha256. Dev and holdout were each rerun twice against these final limits. The two supplemental rows per metric (unseen and blind) use identical repeated Docker measurements from before the ceiling change, compared here against the final limits. The nonbinding local guards allow more variation between seed groups than the five pooled gates.

## Controls and executions

|Run|Pass|Fail|Reward|Regimes over limit|Axes over limit|Seconds|Peak bytes|
|---|---:|---:|---:|---:|---:|---:|---:|
|dev-oracle1|164|0|1.0|0|0|58.936|598179840|
|dev-oracle2|164|0|1.0|0|0|49.426|595607552|
|holdout-oracle1|164|0|1.0|0|0|55.333|595488768|
|holdout-oracle2|164|0|1.0|0|0|52.227|595881984|
|dev-nop|0|1|0.0|0|0|2.996|75624448|
|dev-standalone_bypass|0|1|0.0|0|0|2.145|85204992|
|dev-decoupled_or_static|99|65|0.0|12|5|29.879|503279616|
|dev-strong_competent_baseline|99|65|0.0|12|5|27.125|588877824|
|dev-lagged_ridge|105|59|0.0|12|5|31.857|591958016|
|frozen-old|115|1|0.0|1|1|16.648|599547904|
|frozen-strong_competent_baseline|116|0|1.0|0|0|9.927|589332480|
|frozen-oracle|116|0|1.0|0|0|33.358|595591168|

The untouched and standalone submissions fail at the module boundary. The latter runs an independent estimator on a synthetic tone before verification. Static uses fixed strips and a windowed periodogram. The strong optical control is byte-identical to Role B's two modules. Its pooled errors were Wave 0.572312, Burst 0.778070, Motion 0.507667, Rate 4.559536, Change 3.586620. It missed at least two limits in 12 regimes. The additional lagged ridge control uses calibrated robust optics, directional FIR terms, quadratic features and the same rate tracker as the oracle. Its pooled errors were Wave 0.184437, Burst 0.254473, Motion 0.088666, Rate 0.269137, Change 0.381987.

Use the authorized dev tag to build the environment, then run run-gate.sh with the suite name followed by the run names, for example `bash run-gate.sh dev oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline lagged_ridge`. Repeat the oracle pair with unseen, blind and holdout. Run path.sh for the execution probe and native-repair.sh for Harbor. The public contract pins sample origins, padding, alignment, unit conventions, error definitions and ties. The public smoke test contains random interface data only. The synthetic workload measures engineering accuracy and does not establish clinical performance.
