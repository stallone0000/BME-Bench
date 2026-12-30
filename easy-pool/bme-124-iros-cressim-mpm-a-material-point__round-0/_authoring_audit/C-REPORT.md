# Role C independent audit

**Ready for Luna · 96/100 · No blocking defects.** Task `bme-124-iros-cressim-mpm-a-material-point`, T09_BRB, physics-robotics.

## Grounding and execution

- The seed gives 2025. The linked local files resolve. pdfinfo parsed eight pages with matching title and authors. The 41,431-character text includes the July 2025 v3 identifier, Algorithm 1, equation (19) and the authors' repository link. The checkout is clean, origin matches that link and HEAD equals the seed pin `09aa5009b8580351f516b6df7660e87821fc5eb6`.
- PROVENANCE.md maps III.B (9)–(12) and Algorithm 1 to src/solver/mls_mpm_algorithm.h and IV.C (19) to include/geometry_utils/sdf.h and src/solver/mpm_rigid_contact.h. I compared the scatter, quadratic weights, affine gather and finite arc/strand queries with the extracted code. The documented spacing correction uses 4/h². Relaxation, compliant coupling and the sensor model are benchmark extensions.
- The driver invokes the 512-particle CPU simulation. Each frame passes stress through core/transfer.h to a 16³ grid, queries both geometries, applies simultaneous impulses, accumulates rigid reactions and gathers velocity and deformation. The inverse fit repeatedly calls this simulation. Serialization carries physical inputs and outputs. Neither a generic training wrapper nor a standalone answer generator satisfies the host checks.
- Dockerfile uses the specified bmebench-base-physics-robotics:arm64 and preserves root. The CPU implementation needs no GPU or Compose file. Fixed fixtures, a static C++17 build with contraction disabled and deterministic fitting require no network. The grader drops privileges and runs each fit/replay in a fresh chroot. The oracle script edits only the two headers and identify.cpp. No test reads or stored answers found.

## Resource evidence and anonymity

- I assessed the 3 GiB criterion as workload usage. Harbor allocates 4096 MB in task.toml. That setting does not enforce a 3 GiB aggregate cap. The offline 3 GiB runs in round3/final-oracle{1,2}.log peaked at 527,163,392 and 526,233,600 bytes. B's blind4 joint-fixed run peaked at 518,967,296 bytes. No VRAM is used. The grader limits address space to 3072 MiB per build process and 768 MiB per execution. The native receipts do not independently measure aggregate peak usage. This evidence limitation accounts for the four-point deduction.
- No paper, author, venue, identifier or repository URL matches in instruction.md or environment. No root README exists. The full task scan including fixtures found none of the specified accounts, host, group, paths or mirrors. The assigned external task ID must stay outside the participant view. Metadata names BME-Bench and has no verifier.environment section.

## Native receipts and controls

I inspected the two existing synth/b-verify-jobs directories with the task ID and suffixes below. Both job locks specify Harbor 0.28.0. Docker trial locks share task digest `125e8892228851e5394a11aab26ea37759d26440a876a494464230e70170b85d`. Both trial results have null exception_info and valid rewards matching verifier/reward.txt. No Harbor rerun.

| Job | Trial suffix | Reward | Passed | Failed |
|---|---|---:|---:|---:|
| -oracle | dCZp9TF | 1.0 | 91 | 0 |
| -nop | G9iWtye | 0.0 | 1 | 90 |

Both verifier/results.json files cover the build, 14 checks per family across six families and six pooled checks. Only the build passed for nop. All 19 frozen verifier hashes and 17 fixed workspace hashes matched.

I checked B-REPORT.md against b-controls/blind4 logs, JSON and control code. The standalone driver ran and then failed the driver.cpp digest, earning 0.0. The corrected joint Gauss–Newton fit estimates signed delay, phase, drift and physical parameters with robust weights. It passed 65 checks but failed all 24 specimen reaction checks and both pooled reaction checks, earning 0.0 across all six families. The prior winning Cauchy strategy failed 64 checks across all six families and the archived baseline failed 78. Both earned 0.0. Unknown preload, complementary-phase faults and independent replay prevent self-certification from a calibration residual. The contract gives the physical law and acquisition distribution without prescribing an inverse solver.

## Fairness and ground truth

1. **Contact.** The observer reconstructs opposite tool impulse and arm cross impulse, updates the node from both tools and uses final tool-minus-node velocity. Squared bounds 1e-16 inactive and 4e-8 active match norms 1e-8 and 0.0002. The reference uses both resistances in one nodal inverse. The engine checks position and positive volume every step, with replay extrema constrained to [0.65,1.45].
2. **Timing.** The generator writes sample k at exposure t plus signed delay and assigns disjoint corruptions among jointly visible readings. The grader mixes the first 12 channels with the prior raw row, zero at frame zero. Only the phase index wraps. All 72 marker channels stay raw. The midpoint comparison includes all outputs with tolerance 0.0003 + 0.00002 times absolute reference. Maximum oracle tolerance ratio was zero.
3. **Metrics.** The ten box widths, 6/4 split, world-frame channel order and row-major final F minus identity agree with the public contract. The grader skips XYZ before each matrix and subtracts one at indices 0, 4 and 8. All twelve inclusive thresholds match. I recomputed the six arithmetic means and checked all individual and pooled margins. The tightest was marker-10 at 0.005216725 against 0.0064, leaving 18.489%. Timing is a safety timeout only.

No task edits or repairs required.
