# Role A review of Round 2

## Grounding and scope

I read the complete prior B report before editing. The previous B and C verdicts apply to Round 1. I checked the archived task against the working tree and verified the upstream checkout at 7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1. See PROVENANCE.md for the upstream code map and license. The existing CPU port still uses quaternion covariance, the perspective Jacobian, activated opacity offsets, linear interpolation and ordered unit-emission transmittance. The original driver, model and renderer starter files, utility code, blank smoke fixture, license and independent C++ rasterizer are byte-identical to Round 1. No clinical validation is claimed.

The harder problem is to distinguish a genuine change in a vessel from changes in the projection and readout. An unobserved roll and magnification process acts on both centers and conic shapes, including abrupt slips. The fixed detector variance remains in detector coordinates. The corresponding positive determinant is (1+g)²+h², at least 0.925². Translation is the movement of the principal point and remains separately scored. Even and odd rows now trail in opposite directions and have four independently switching response histories in total. These operate after nonlinear compositing and before subtraction fields, signed streaks and noisy readout. A retained image is fixed on the detector, while a collateral front follows the scaffold. All four protocols contain these mechanisms.

The oracle uses a sparse conic adjoint through both serial directions and the full exposure history. It jointly estimates flex, translations, response paths, subtraction fields, transverse widths and offset knots. It regularizes slips and switches robustly, uses a soft branch passage fit and allows coherent residual fronts through singular value shrinkage. Intermediate support is coarse, the final pass uses the full cutoff. It retains Jacobian samples in float32 with double accumulation and returns float64. The grader reconstructs clean views in float64 with its own original geometry and renderer. A direct row-wise check matched the reflected-bank implementation within 2.3e−16. The clean objective was below 4e−28. All 11 sampled gradient components agreed with central differences to 9e−8. See r2/check.sh and r2/logs/gradient-fast.log.

## Controls and interpretation

The prior winning study fit included nonlinear least squares, explicit response and line artifact estimation, and preconditioned normal solves. The trial bme-254-ieeejbhi-togs-gaussian-s__7HGUqFH earned 1.0. r2/recover.py reads its trajectory, replays the 14 workspace editing steps against the archived starter and checks every source byte against a-controls/r1_winner. The trajectory SHA-256 is b188284fa6899fb002b3578e149371050cb06fb2196b6b42b9d7adba6bd71f7c. The run script only copies those sources. No interface adaptation or parameter change is needed.

The strong control fits varying flex and translation, the two serial directions and full persistence recurrence. It pools observations from both banks to estimate one time-varying pair of response fractions, reducing variance at the cost of bias. Its adjoint sums the two banks' gradients. The static control retains four separate response paths and moving translations but assumes fixed roll and magnification. Both use the same optimization schedule, background and passage priors as the oracle. The standalone control samples along nominal projected paths and interpolates curves in a replacement driver. The no-op leaves the starter unchanged.

View measures transfer to new times and poses. Thin emphasizes small vessels. Change penalizes loss of bolus timing. Quiet penalizes false or suppressed low enhancement. Width and Motion make it costly to explain residual exposure by inflating a vessel or displacing the detector. Each pooled cap is strictly below the arithmetic mean of the corresponding regime caps. Offline execution, the wall and memory caps and the independently re-renderable scene remain mandatory. There is no streaming requirement.

## Calibration and validation history

The 24-study pilots compared the old single-bank model, the longer full adjoint and the tied response control. Even with opposite readout directions, pooling the response rates caused translation error above 0.11 pixels in every protocol. The faster solver uses 86 iterations across four stages and reduced precision only for cached derivative samples. All calibration and validation runs after those pilots use this same solver.

The first two 16-study-per-regime runs (fast and blind) both passed, with excessive variation on the latter. Both blocks entered a 32-study development cohort. The next independent 32-study cohorts (logs/unseen.json and phase2/fresh.json) also earned 1.0. Their margins did not consistently fit the requested band, particularly motion and width. These are calibration evidence. No solver parameters were changed for these draws.

The final design uses 48 cases per protocol. Each prior 32-case calibration cohort contributes its first contiguous block of 16 cases, in seed order. All 96 prior cases per protocol contributed to the initial calibration averages. No case was ranked by its error. The balanced.sha256 manifest records the pre-validation freeze. The new validation offset in fresh-seed was drawn after this freeze and regenerates every study, including anatomy, bolus, motion, flex, detector responses, camera paths, artifacts, noise and execution order. The verifier withholds the latent quantities and computes the clinical errors independently in the parent process.

The development and unseen cohorts both passed all 53 checks on their initial 192-case runs in 89.299 s and 88.787 s. The largest initial margin was 28.7% on 19-view width. Eleven local ceilings were tightened, including a small rounding adjustment for 19-view thin enhancement. No pooled or local ceiling was relaxed. Only the table in the verifier and the table and line wrapping in the contract changed. The reported headroom reflects this post-validation tightening. It is an observed margin on these cohorts and does not guarantee the same margins on other draws. See adjustments, balanced.table, balanced.sha256 and the raw logs in r2. The release reruns below used fresh containers. r2/proof.py checks the two disjoint sets of 192 seeds, bitwise equality of all 60 numerical scores before and after tightening and the prior grader hash with the original table restored in memory.

The Docker build used the local ARM64 base. I switched to the legacy builder after a stalled BuildKit build. All final runs used the same tagged image. The task tag was removed after the checks, with no remaining task containers. The final gradient log matches the development log exactly.

## Final offline runs

|Run|Reward|Passed / 53|Failed regime families / 4|Failed pooled cells / 6|Seconds|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
|dev|1.0|53|0|0|115.951|146.0|
|validation|1.0|53|0|0|116.707|145.22|
|r1_winner|0.0|41|4|2|99.64|462.57|
|strong_competent_baseline|0.0|48|4|1|79.438|145.85|
|decoupled_or_static|0.0|41|4|2|23.879|145.45|
|standalone_bypass|0.0|31|4|4|5.103|145.84|
|nop|0.0|17|4|6|3.938|145.59|

The no-op fails on the missing implementation. The standalone predictor fails protected-file and call-chain checks. Incomplete families count as failed. All three numerical controls pass every integrity, repeat, blank and budget check on the processed studies.

For runs marked ≥, the verifier stopped after proving that even zero error on every remaining study would violate a common axis across all four regimes. The numbers are lower bounds, never extrapolated estimates. All successful runs covered all studies.

- r1_winner processed 38 studies. Shared failed axes include Width.
- strong_competent_baseline processed 131 studies. Shared failed axes include Motion.
- decoupled_or_static processed 38 studies. Shared failed axes include Width.

|Pooled error|View|Thin|Change|Width|Motion|Quiet|
|---|---:|---:|---:|---:|---:|---:|
|dev|0.037995|0.086545|0.188403|0.020493|0.047958|0.007472|
|validation|0.037898|0.086713|0.188536|0.021139|0.047883|0.007415|
|r1_winner ≥|0.044638|0.094750|0.179469|0.042035|0.078329|0.004347|
|strong_competent_baseline ≥|0.029957|0.068783|0.144890|0.019412|0.075736|0.005361|
|decoupled_or_static ≥|0.041026|0.089497|0.168858|0.036352|0.063310|0.003900|

## Oracle margins

Each percentage is 100 × (1 − error / ceiling), computed before rounding. Runtime factors use the stricter 585 s internal budget. Both seeds also passed the worker repeat check.

|Scope|Metric|Limit|Dev|Dev margin|Validation|Validation margin|
|---|---|---:|---:|---:|---:|---:|
|Pooled|View|0.047187|0.0379955|19.48%|0.0378980|19.69%|
|Pooled|Thin|0.10826|0.0865447|20.06%|0.0867128|19.90%|
|Pooled|Change|0.23616|0.1884033|20.22%|0.1885359|20.17%|
|Pooled|Width|0.025574|0.0204928|19.87%|0.0211389|17.34%|
|Pooled|Motion|0.058772|0.0479576|18.40%|0.0478831|18.53%|
|Pooled|Quiet|0.009386|0.0074719|20.39%|0.0074146|21.00%|
|20|View|0.043894|0.0338724|22.83%|0.0349940|20.28%|
|20|Thin|0.10183|0.0781200|23.28%|0.0805162|20.93%|
|20|Change|0.22394|0.1704221|23.90%|0.1785291|20.28%|
|20|Width|0.024361|0.0187596|22.99%|0.0202659|16.81%|
|20|Motion|0.058359|0.0458323|21.46%|0.0461598|20.90%|
|20|Quiet|0.0089973|0.0068469|23.90%|0.0069684|22.55%|
|19|View|0.046297|0.0362620|21.68%|0.0355110|23.30%|
|19|Thin|0.10685|0.0840933|21.30%|0.0813101|23.90%|
|19|Change|0.23362|0.1843484|21.09%|0.1803956|22.78%|
|19|Width|0.024482|0.0205258|16.16%|0.0186307|23.90%|
|19|Motion|0.063919|0.0511043|20.05%|0.0496266|22.36%|
|19|Quiet|0.0093957|0.0074120|21.11%|0.0073305|21.98%|
|18|View|0.056152|0.0434895|22.55%|0.0428297|23.73%|
|18|Thin|0.12803|0.0989020|22.75%|0.0976684|23.71%|
|18|Change|0.26714|0.2064497|22.72%|0.2032941|23.90%|
|18|Width|0.027375|0.0213687|21.94%|0.0229194|16.28%|
|18|Motion|0.061659|0.0484889|21.36%|0.0507257|17.73%|
|18|Quiet|0.010217|0.0079353|22.33%|0.0077748|23.90%|
|17|View|0.049712|0.0383579|22.84%|0.0382575|23.04%|
|17|Thin|0.11178|0.0850634|23.90%|0.0873566|21.85%|
|17|Change|0.2522|0.1923929|23.71%|0.1919247|23.90%|
|17|Width|0.028012|0.0213169|23.90%|0.0227395|18.82%|
|17|Motion|0.059159|0.0464050|21.56%|0.0450204|23.90%|
|17|Quiet|0.0099666|0.0076934|22.81%|0.0075846|23.90%|

Range 16.16% to 23.90%. Worst measured inner time 116.707 s, giving 5.01×. The verifier compiles its separate C++ reference before this inner timer. Shell timings including that compilation are in r2/logs/*.log.

## Reproduction

Run from the private r2 folder before any further grader changes. The image is built from the public environment. The launcher uses a fresh container, no network, a 4 GiB limit, two CPUs, the four requested two-thread environment variables and a cleanup trap. Each validation run edits only the seed base inside its temporary container. The public manifest has no private results. The private release manifest also covers the verifier and solution.

```bash
./build
./check.sh
./run dev oracle
./run validation oracle "$(cat fresh-seed)"
./run r1_winner r1_winner
./suite
python3 audit.py
python3 verify.py
python3 proof.py
docker rmi -f bmebench-a-bme-254-ieeejbhi-togs-gaussian-splatting-w:r2 || true
```
