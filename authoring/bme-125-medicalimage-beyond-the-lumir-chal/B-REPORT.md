# Independent registration verification

**Needs Role A repair.** The native oracle received 0.0. It passed the numerical probes and failed all six pooled limits. Pair 0 alone reproduces the rejection. Keep the frozen cases for regression. No ceilings were changed.

## Public surface and execution

All eight handoff digests matched before development. The public surface has no paper title, individual author, venue, paper identifier, upstream URL, host, local account, private path or mirror. The MIT notice retains the organization JHU MedImage Reg, so an organizational provenance clue remains. Retain the required copyright notice. The Dockerfile inherits root from the authorized imaging GPU arm64 base. The public contract specifies CPU, no accelerator, and two cores. The task reserves 4096 MB and the verifier enforces the separate 3 GiB working memory limit. The TOML does not explicitly set allow_internet. The grading code uses no network. Manual replays use disabled networking.

The task exercises real PyTorch SpatialTransformer and VecInt modules for dense 3D registration. No standalone prediction is accepted. The contract gives explicit operator semantics and scoring rules. It leaves the anatomy, motion spectrum and cross-scan acquisition differences open. This limits how far calibration on one phantom generator can generalize. The previous tests were moved outside the task without reading them. The independent suite was hashed before inspecting the solution. During audit I found that small positive Gaussian tails let acquisition noise enter background voxels. The only subsequent verifier change records the pre-artifact moving support and zeros the image outside it after blur, ghosting and focal changes. The first freeze is retained in b-controls/independent-v4/first-freeze. I rehashed the corrected suite and repeated the runs. The audit explicitly checks background zeros. Pair 0 has identical inputs in both versions.

## Frozen design

Three equally mandatory operator cases cover both precisions, independent batches, asymmetric shapes, out-of-bounds vector pulls, both gradients and integration at 0, 3 and 7 steps. A fresh isolated Python process runs as UID 65534 for each probe and each pair. The worker imports workspace modules, calls estimate and integrates both signs. The parent recomputes integration from the returned physical velocity and checks every element. Case 4 runs twice. The parent reads fixed-size numeric output, rejects malformed tensors and monitors cgroup working memory. This sampling can miss short spikes. It is functional verification, not a security sandbox against a hostile root agent.

The twelve pairs use consecutive seeds 33819–33830 and landmark seeds 18891–18902. Each pair contributes 1/12 to each pool, each family 1/6 and each direction half of its pair. All gates are mandatory. The families in order are residual rotation and translation, anisotropic sampling, differential bias, reduced contrast with blur and noise, shifted ghost signal, and focal intensity change. Each family has two tissue contrast patterns. The generator uses smooth stationary physical velocities, independent SciPy integration and 16 bilateral labels. The motion includes Gaussian-smoothed random components with 4.1–4.8 voxel smoothing and 1.28 mm within-mask standard deviation before the pose term. Moving intensities are sampled through the negative map. Foreground edges can have partial volume.

Both directions check 11 determinant stencils throughout the grid interior, including background. Scores use 512 stratified landmarks, reflected surface neighborhoods, nearest label pulls with closed bounds, central log determinants, corrected cycles and physical second differences. Private audit.py verified zero reference errors, positive orientation, agreement with independent central gradients, half ties, out-of-range handling and rejection of collapsed or reflected maps. Across 24 directions the central determinant range was 0.5931560608236894 to 1.678912727959477 and smallest label size was 76. The maximum true-pull to identity MSE ratio was 0.49652225. The minimum reverse-pull ratio was 1.8466492.

## Native Harbor 0.28.0 and offline controls

| Run | Pass | Fail | Executed | Reward | Verify s | Exceptions | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 3 | 13 | 16 | 0.0 | 90.016889 | 0 | 756232192 |
| nop | 0 | 1 | 1 | 0.0 | 4.330737 | 0 | 622940160 |
| bypass | 3 | 13 | 16 | 0.0 | — | — | 682082304 |
| static | 3 | 13 | 16 | 0.0 | — | — | 702013440 |
| strong | 3 | 13 | 16 | 0.0 | — | — | 709967872 |
| archived | 3 | 13 | 16 | 0.0 | — | — | 733356032 |
| prior | 3 | 13 | 16 | 0.0 | — | — | 739463168 |
| malformed | 3 | 12 | 15 | 0.0 | — | — | 654479360 |

The verifier budget is 600 s. Four times the measured oracle duration is 360.067556 s. The runtime guard passes on this shared host. The host had 20 CPUs and substantial concurrent load. Recheck timing under controlled load. Early mandatory interface failures stop further dependent evaluation.

Bypass supplies a separate centroid predictor while leaving the imported estimate at zero. Static estimates a single physical translation from the mask centers. Strong uses symmetric midpoint Demons with locally normalized intensities, foreground masks, centroid initialization, three physical scales, gradient-based residual updates and Gaussian regularization over 40 iterations. Archived replays b-controls/archived. Prior uses the incoming evidence/r3/original.py. Malformed returns two channels after repairing the sampler.

## Error ceilings and headroom

Headroom is 100 × (1 − error / ceiling). Required headroom is at least 15% for every row. Worst pair indices are zero-based and selected separately for each solver.

| Scope | Error | Oracle | Pair | Strong | Pair | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|---:|---:|
| pool | landmark | 1.1678694363482698 | — | 1.0933346565966042 | — | 0.405 | -188.363% |
| pool | surface | 3.035465622215158 | — | 3.7103206998665055 | — | 0.85 | -257.114% |
| pool | overlap | 0.1009137334842497 | — | 0.08873539393427594 | — | 0.029 | -247.978% |
| pool | volume | 1.4405676599732857 | — | 2.592978164555101 | — | 0.26 | -454.064% |
| pool | cycle | 0.008815297053749007 | — | 0.07486656320599691 | — | 0.00169 | -421.615% |
| pool | bending | 0.9167117493813773 | — | 6.373517646555114 | — | 0.461 | -98.853% |
| worst pair | landmark | 1.3980833757140998 | 10 | 1.2628503981235368 | 8 | 0.55 | -154.197% |
| worst pair | surface | 3.944560813871223 | 2 | 5.147826747558237 | 2 | 1.015 | -288.627% |
| worst pair | overlap | 0.1406098930564904 | 3 | 0.1173273329568133 | 8 | 0.045 | -212.466% |
| worst pair | volume | 1.9173361267667848 | 4 | 3.769995456569223 | 8 | 0.445 | -330.862% |
| worst pair | cycle | 0.01206711807872303 | 6 | 0.10152978373462195 | 2 | 0.00243 | -396.589% |
| worst pair | bending | 0.9789779553320457 | 6 | 9.684922702911468 | 8 | 0.635 | -54.170% |

## Counterexample and repair

Pair 0 uses shape (40, 46, 42), spacing (174/40, 202/46, 174/42) mm, pose plus a smooth deformation, a moving intensity factor of 0.97 with a small spatial bias and additive noise. Reproduce with generate(0) in tests/phantom.py and score(0, fields, truth, labels, spacing) in tests/metrics.py. The table below gives every result before threshold rounding.

| Pair | Seed | Solver | Landmark | Surface | Overlap | Volume | Cycle | Bending |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 33819 | oracle | 1.1175713483096512 | 3.162930738749105 | 0.09908924875774205 | 1.658940353239998 | 0.009376458810504158 | 0.93418733703912 |
| 0 | 33819 | strong | 1.207063993426617 | 4.5543936809610255 | 0.09781748477762908 | 2.939608595805642 | 0.082798793929234 | 7.201373724718756 |
| 1 | 33820 | oracle | 1.2038309602326525 | 2.542558926822823 | 0.07607680800637229 | 1.2010251287525289 | 0.009031192598876983 | 0.9024269619795269 |
| 1 | 33820 | strong | 0.9319171835056628 | 2.45719924397153 | 0.06727619127606677 | 2.168813962523811 | 0.055742639837892446 | 4.842641679813298 |
| 2 | 33821 | oracle | 1.2488524623501691 | 3.944560813871223 | 0.108174450651004 | 1.7811458630804669 | 0.0075795171721161625 | 0.932885444738963 |
| 2 | 33821 | strong | 1.1866935475700355 | 5.147826747558237 | 0.08901663505556123 | 2.983332517063131 | 0.10152978373462195 | 8.407127189588422 |
| 3 | 33822 | oracle | 1.3113557482414597 | 2.70490000357882 | 0.1406098930564904 | 1.2402695622399862 | 0.009556270994620475 | 0.8881195006686289 |
| 3 | 33822 | strong | 1.1542987792983297 | 2.9615054517698858 | 0.08429220524303527 | 2.4481895718753854 | 0.08065615211627383 | 5.489701533755577 |
| 4 | 33823 | oracle | 1.1660322351186396 | 3.315990166697598 | 0.11447426745773281 | 1.9173361267667848 | 0.008911719911217524 | 0.9371894860135438 |
| 4 | 33823 | strong | 1.182646302113643 | 4.57789800035974 | 0.09735622137242533 | 3.4993164301388395 | 0.08754959732638753 | 8.244297352168958 |
| 5 | 33824 | oracle | 0.9760817929416012 | 2.5350761994692297 | 0.07157214197066808 | 1.129060222081828 | 0.007069760101525145 | 0.8807029897746574 |
| 5 | 33824 | strong | 0.8906868673431911 | 2.442110437313078 | 0.066025170146362 | 1.886801141988357 | 0.04984887905568362 | 5.942204940965841 |
| 6 | 33825 | oracle | 1.3444826127347338 | 3.7998226604820813 | 0.12213574372137365 | 1.4183897435587762 | 0.01206711807872303 | 0.9789779553320457 |
| 6 | 33825 | strong | 1.2591504560710485 | 4.596513336248853 | 0.10678908291985917 | 2.474792455290441 | 0.09368192809775236 | 5.093694876587934 |
| 7 | 33826 | oracle | 1.1022193957796491 | 2.5568491452313404 | 0.11527348643997143 | 1.2220025867683115 | 0.00804011289587738 | 0.8946877484659611 |
| 7 | 33826 | strong | 0.9947972977519001 | 2.9491228647764895 | 0.08567480623668983 | 2.260654365051897 | 0.06579446415715792 | 6.036819235863331 |
| 8 | 33827 | oracle | 1.0502120807271176 | 3.1939847730238218 | 0.10004035685040746 | 1.8855994916457104 | 0.007419064142423703 | 0.892456235043666 |
| 8 | 33827 | strong | 1.2628503981235368 | 5.1144265502233 | 0.1173273329568133 | 3.769995456569223 | 0.0896839543487002 | 9.684922702911468 |
| 9 | 33828 | oracle | 1.0568094601858373 | 2.6573261913524915 | 0.08918506758390327 | 1.1508801963413728 | 0.010404654552516577 | 0.9210070562175728 |
| 9 | 33828 | strong | 0.9820540455412534 | 2.683952124499638 | 0.08957999057278149 | 2.0251989820212524 | 0.05765362113933399 | 4.865619699696718 |
| 10 | 33829 | oracle | 1.3980833757140998 | 3.673095604994976 | 0.09974498401146337 | 1.6179843053371488 | 0.00914165961681623 | 0.9660784054696823 |
| 10 | 33829 | strong | 1.15720233639111 | 4.5750968398964655 | 0.0897082414668195 | 2.644291750140239 | 0.07794341604118873 | 5.556541296549145 |
| 11 | 33830 | oracle | 1.038901763843626 | 2.3384922423083863 | 0.07458835330386737 | 1.0641783398665177 | 0.007186035769770734 | 0.8718218718331616 |
| 11 | 33830 | strong | 0.9106546720229219 | 2.46380312081982 | 0.07396136518726804 | 2.014742746192997 | 0.05551552868773611 | 5.117267526041919 |

Inspect the fidelity of the fitted velocity basis at shorter spatial scales and the response of the binary outline feature to interpolated foreground halos. These are diagnostic hypotheses. Compare image residuals, Jacobians and second differences together. Recalibrate on independently generated motions and acquisitions, retaining the discrimination controls. If the intended task depends on a narrower generative prior, state that prior in the public contract and regenerate the handoff before another blind run.

## Replay from the repository root

The control sources, results, audit and this report generator are in authoring/bme-125-medicalimage-beyond-the-lumir-chal/b-controls/verified-v4. Native trials are in synth/b-verify-jobs/bme-125-medicalimage-beyond-the-lumir-chal-oracle and the corresponding -nop directory.

```bash
id=bme-125-medicalimage-beyond-the-lumir-chal
b=authoring/$id/b-controls/verified-v4
sha256sum -c "$b/../freeze.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" bypass static strong archived prior malformed
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b:/audit:ro" bmebench-b-$id:verify python3 -B /audit/audit.py
docker rmi -f bmebench-b-$id:verify
source /data/shared/envs/harbor-bench/bin/activate
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$PWD/synth/b-verify-jobs" --job-name "$id-$agent-replay-$(date +%s)"
done
```
