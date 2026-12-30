# Role A repair verification

The repaired ARM64 Docker image passed 79/79 checks twice with identical case values, limits and decisions. The slower run took 12.404 s, giving 48.4× headroom under the 600 s verifier timeout. The CPU-only environment uses the authorized base, two CPUs and no network. The Docker gate also caps memory and swap combined at 3 GiB.

## Decoder repair

The fixed export now resolves equal nearest distances by lowest panel row before blank validation. For equal-weight unit codes, the squared distance differs between rows only through the sum of the four selected trace entries. A common binary denominator makes these sums exact for float64 inputs. The normalized distance cutoff, brightness, spatial assignment and scoring limits are unchanged. The verifier pins the revised kernel digest.

The Docker regression in repair/decoder_regression.py used a valid 210-row panel with six equal positive bits. It checked both support orders at active indices 0, 105 and 208 against blank 209, including cell counts and brightness. Increasing one blank-only entry by one float64 step invalidated the whole batch. The public smoke also passed. See repair/decoder.log.

The earlier Harbor 0.28.0 runs under repair/jobs/ predate this decoder change. Their oracle and nop case records agree with the current Docker runs.

## Earlier registration repair and execution

The original sparse failure reproduced at 0/79 with an unsafe warp. The repaired detector estimates local peak width, centre, amplitude and pedestal with shot-noise weighting and a robust contrast test. Reciprocal matches, at least six pairs, a condition bound and full column rank protect the affine fit. Each proposed update must satisfy both the corner displacement bound and constant Jacobian determinant bound. A rejected update preserves the last valid model, initialized to bounded coarse translation. Round zero remains fixed.

Sparse retained 50, 44, 53, 53, 50, 51 and 55 peaks. Maximum component was 3.074027 px and minimum determinant 0.981229. The private regression also passed empty, two-point and collinear sets, excessive initial shifts, narrow dim and broad bright peaks, and unsafe candidate tests. The public smoke passed.

The fixed pipeline calls the upstream phase correlation kernel on seven exposures, combines its translations with the submitted coefficients and applies cubic resampling to every plane and colour. The oracle removes backgrounds, separates colours, fits anisotropic spots and iteratively subtracts and refits overlapping signals. The fixed upstream normalized nearest-code decoder rejects invalid and blank traces. Plane-specific raster membership and the upstream counting loop produce cell profiles. The grader stages only the two submissions alongside digest-checked fixed files. See PROVENANCE.md for the source crosswalk.

## Calibration

The repaired oracle passed the original 79 checks before calibration. Five mean margins exceeded 28%. At that calibration step the only changes to the independent verifier were the two limit vectors, mirrored in the public contract. The original B freeze remains historical. Acquisition, seeds, scoring, safety and worker code are unchanged. Margins are 100 × (1 − error / limit) using unrounded results. Field margins use the largest error among 12 fields.

|Error|Mean|Limit|Margin|Worst field|Error|Limit|Margin|Strong mean|Strong field failures|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
|registration|0.01026574|0.013|21.03%|broad|0.01400166|0.0175|19.99%|0.01026574|0/12|
|miss|0.05297544|0.066|19.73%|mixed|0.06666667|0.083|19.68%|0.12057972|12/12|
|false_discovery|0.01187104|0.015|20.86%|debris|0.02291667|0.029|20.98%|0.04516554|11/12|
|localization|0.11454658|0.143|19.90%|broad|0.13413851|0.168|20.16%|0.21838845|12/12|
|photometry|0.10675992|0.133|19.73%|mixed|0.11433588|0.143|20.04%|0.11986941|0/12|
|cell_profile|0.06914889|0.086|19.59%|mixed|0.08412698|0.105|19.88%|0.16950260|12/12|

All 72 field checks, six means and the binary execution check passed. Execution includes finite arrays, geometry, bounds, valid active labels, positive cell membership, assignment, resource limits and worker completion. Hard validity conditions have no percentage tolerance.

## Docker controls

|Run|Pass|Fail|Execution|Reward|Wall s|Cgroup peak MiB|
|---|---:|---:|---|---:|---:|---:|
|nop|0|79|False|0.0|0.893|93.6|
|standalone_bypass|0|79|False|0.0|0.664|72.9|
|decoupled_or_static|10|69|True|0.0|6.476|198.0|
|strong_competent_baseline|28|51|True|0.0|7.811|207.1|
|oracle1|79|0|True|1.0|10.338|248.2|
|oracle2|79|0|True|1.0|12.404|247.2|

The untouched starter and the standalone program leave the required registration entry point unimplemented. The static control uses coarse shifts and spectral matching at intensity maxima. The strong baseline receives the same repaired registration, background calibration and colour unmixing as the oracle. It fits individual 3D peaks, filters by support and suppresses competing labels. Miss, localization and cell profile fail in every regime. False discovery also fails outside sparse. Both quantitative controls complete all fields.

Raw Docker logs and native trials are under repair/ and repair/jobs/. Run gate.sh from the benchmark root after rebuilding the image. The private regression uses the installed solution with /workspace and /tests on the Python path. See repair/final.sha256 for the current task digest list.
