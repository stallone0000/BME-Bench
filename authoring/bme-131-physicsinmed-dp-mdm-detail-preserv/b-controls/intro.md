## Independent design and audit

I matched all eleven public hashes and read the public contract, code, notice and image definition first. No identifying paper or machine details appeared. The license links and anonymous attribution are retained. The arm64 imaging base inherits root. Both the contract and task configuration require CPU execution with zero GPUs. The supplied operators preserve multicoil complex FFTs, a structured patch lift and rank projection, weighted predictor and corrector steps, and phase-corrected measured samples. After freezing the verifier I checked the upstream checkout and operator mapping against the private provenance record. The system is a genuine adapted MR reconstruction loop.

The original verifier was set aside unread. The replacement has its own generator and double precision forward model. The freeze manifest is in `b-controls/frozen.sha256`. Each scan uses one independently seeded subpixel phantom with curved boundaries, cavities, small inclusions, a fine high-signal track and smooth complex phase. Seeds are 921713 + 101 times the zero-based table row + replica index 0 through 2. The contract leaves noise and density open. These are my choices for compliant workloads.

| Family | Grid | Coils | Shots | Peripheral sampling | Main SD before coil scaling | Navigator SD | Spike probability |
|---|---|---:|---:|---|---:|---:|---:|
| compact | 32 × 36 | 6 | 2 | 82% | .00055 | .004 | .001 |
| oblique | 58 × 46 | 8 | 5 | 71%, diagonal shot assignment | .00070 | .009 | .003 |
| periodic | 64 × 72 | 10 | 6 | two thirds, row, column or diagonal | .00063 | .008 | .002 |
| impulses | 60 × 56 | 9 | 4 | 78% | .00068 | .007 | .009 |
| navigator | 72 × 68 | 8 | 9 | 79%, last shot at all three bounds | .00060 | .016 | .002 |
| variable | 80 × 84 | 12 | 7 | 42–98% radial | .00078 | .009 | .003 |

Every scan has equal weight. The twenty reported checks comprise eighteen scan maxima, one six-axis mean check and a fresh byte replay of oblique1. Submission integrity gates all scoring. The parent computes the six metrics and peak with private support, spike and phase truth. The independent truth check in `b-controls/truth.txt` verifies the acquisition mask, normalized maps and spike exclusion. Even a perfect reconstruction gives nonzero inlier residuals from 0.005433455239 to 0.011023372639.

The grader copies only regular, size-bounded files with matching fixed hashes and starts a separate unprivileged interpreter per scan in a read-only directory. The fixed engine validates ranges and shapes. Wrappers check one projection and 150 calls each to the prior, reverse mean and receiver. Malformed submissions and outputs fail closed. The contract defines no behavior for malformed scanner input, so every scored input is valid. The process monitor samples the worker high-water mark and cgroup working set against 3 GiB. Harbor alone enforces the 600-second suite deadline. The shell writes a zero reward and an interrupted-run JSON record before starting any workers. This is instrumentation for ordinary Python submissions. It cannot guarantee containment of hostile in-process code or detection of every transient allocation.

## Controls and Harbor 0.28.0

The bypass replaces the engine with a standalone adjoint and fails integrity. The naive solver fits bounded navigator phases once and trusts all measurements. The independent strong implementation jointly refines bounded shot parameters by robust Gauss–Newton updates, anneals residual weights, applies SENSE projections, suppresses background and smooths phase locally. Adaptive replays the previously winning complex TV strategy. Archived replays the previous reference separately. Docker controls used two cores and disabled networking. Harbor ran both agents in fresh jobs using the shared main-container verifier. Manual times below are internal grader times. Harbor times use the trial verifier timestamps. Reserve is 100 × (1 − measured / ceiling). Comparisons use unrounded values.

