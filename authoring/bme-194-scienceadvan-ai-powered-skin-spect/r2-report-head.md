# Role A engineering report, Round 2

## Scope and provenance

This is one offline inverse problem on the two-CPU physics-robotics stack, in T10_TDST. I read B-REPORT.md before editing. That report and the B and C status files describe the prior round. The earlier A handoff, status, report and controls are in round1/. The previous task under easy-pool is unchanged.

I checked the upstream revision eb1498abd13aa8ec31cc4bff036e99273739b4a1 and the frozen payload against PROVENANCE.md. The .dat and .dpic readers, white and dark calibration, column/row conventions, parameter images, masked L1-normalized crop, bilinear resampling, 100-band ResNeSt-14d feature tensors and two logits remain in the execution path. All paired acquisitions are synthetic. The added filter, optical registration, physiology and detector dynamics are instrument and phantom assumptions. No patient records, clinical endpoints or claims of vendor equivalence are involved.

## Physical changes

Both acquired planes now depend on cumulative dose with a pixel-specific exponential oxygen loss. The same transfer must appear as a gain in deoxygenated load at every native pixel. Stationarity and closed haemoglobin balance are checked over the full field, even outside the scoring mask.

Two spectral arms sample different rows before line mixing. Stretch acts on the displaced arm as well as the reference arm. Stretched geometry and filter transmission are uncertain on return. The filter mode overlaps the haemoglobin contrast. Detector history includes both per-band persistence and a saturable reservoir driven by short-wave light. These states decay differently over turnaround. A clipped observation leaves both histories intact.

The public driver still accepts the same two method implementations and writes the same arrays. The smoke contains a single small, noiseless, stationary interface fixture. The hidden verifier extends the previous verifier to four groups of 24 independent pairs. The groups emphasize turnaround, tracker bias and slips, strongly dispersive mixing over dense vessels, and monitor blocks with readout defects. Each group has its own six ceilings. The six pooled limits are stricter than the mean local ceilings. Every limit is public. Renamed reversed execution, immutable inputs, pre/post AST and file checks, hard feasibility, peak RSS and time limits are independent gates.

## Reference and challengers

The reference estimates the joint illumination, filter, displacement, stretch, half-dose tissue and local loss rate. Its robust count objective includes two spatial derivative orders with cross-channel regularization. A compiled adjoint follows both detector histories backwards and accumulates lamp, tissue and motion derivatives. The final conversion enforces physically feasible endpoints. The private probe compares the C loss with the verifier's separate NumPy simulator and checks the image, motion, illumination and entire objective gradients by finite differences in every regime. Both public smoke modes also run there.

The exact Round 1 winner is in a-controls/r1_winner. replay_r1.py restores the starter from the archive and replays the recorded six workspace-writing commands, including template string escaping. Only the resulting two hook modules and reconstruction.py are installed. It fits the original two sweeps, models column persistence across the pause, and uses a coupled illumination preconditioner. The original replay matched all full-precision scores in the archived Harbor trial. The numerical failure on the upgraded task occurs after the same solver passes the driver and conservation checks.

The strong baseline estimates translation and stretch by robust two-scale registration on apparent total haemoglobin with both sensor priors. It also fits the return filter separately, projecting the paired log contrast off the two arm-specific tissue subspaces with robust weights, combining across rows and fusing with the pilot under a curvature penalty. It freezes those calibration and registration estimates in the full nonlinear count fit of tissue kinetics, lamp corrections and both detector states. The static control uses the moving dual-arm count model with time-invariant tissue. The independent executable reads the binary measurements, estimates illumination, fits tissue and projects the endpoints. A direct run checks that its outputs are valid. It supplies no implementations of the two required methods. The no-op leaves the workspace intact.
