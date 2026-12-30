# Differential EEG telemetry

## Submission boundary

Complete the class methods below the exact line `    # EXTENSION` in each of `stripes.py` and `instrument.py`. Keep each file through that line byte-for-byte unchanged, including its newline. Keep `bench.py` unchanged. These protected bytes define the reference instrument. Extra Python files under /workspace are allowed. Only the three method returns count. Leave the model weights, evaluation mode, input values, harness and process settings intact.

Use only the supplied tensors, scalar arguments and instrument for each recording. No file-based answers, test inspection, process interaction, network, fitting across recordings, changing library behavior or replacing the supplied forward operators. Helper imports from /workspace and installed packages are allowed. Run deterministically within two CPU cores, 3 GiB total memory including verification and 600 seconds total verifier time. The harness starts with one Torch thread. A fresh model is constructed for each recording. The entire recording is available at once. There is no causal, streaming or inter-record state. No GPU or external signal files are needed.

## Coordinates and calibration

All indices start at zero. A patch has exactly 200 voltage samples at 200 Hz. Sample n of patch p is at p + n/200 seconds from the trigger, with the interval ending just before p+1. There are no partial patches, guard samples, overlaps or gaps. Rows follow instrument order, including for spatial kernels. Every supplied basis field and pilot already uses the same common-average reference across the full electrode set. A missing patch keeps its position. A true mask entry replaces the entire input patch with the fixed token, including under perturbation. Keep the padding, normalization, FFT conventions, evaluation-mode layers and boundary behavior of the installed model exactly. In particular there is no temporal wrap and no permutation or renormalization of surviving channels.

For the following definitions C is the lead count, P the seconds per trial, M the compressed line count, K the repeat count, G the candidate event count and H the nuisance count. D = 3G + H. Sizes can vary by recording. Graded recordings use 12–20 leads, 3–8 s, 48–96 lines, 128–256 repeats, 80–256 candidate events and 3–9 nuisance fields. The public smoke test is smaller and uses arbitrary tensors for schema checking.

Read `bench.measure` for the calling convention. Inputs and outputs are finite CPU PyTorch tensors. Calibration uses float32 except the final transfer matrix. Leading singleton batch axes below are significant. For a scalar product of tensors sum over every aligned element. Use the real derivative, including the model's zero derivative of magnitude at a zero spectrum. The chart of the instrument is its supplied PyTorch forward in evaluation mode. No training or weight import is involved.

* `pilot[1,C,P,200]` is the calibration EEG in µV. `mask[1,C,P]` is boolean. The instrument input is voltage divided by 100 µV.
* `readout[M,C,P,200]` contains linear output weights supported on missing patches. Line m is the scalar product of row m with the full model output at batch 0. The output is in instrument units. `basis[D,C,P,200]` contains additive perturbations in µV per coefficient, including their withheld samples. All patches of a row belong to a single response.
* `TransformerEncoder.pullback(embedded, probes)` gets the patch embedding at the masked pilot, shape `[1,C,P,200]`, and output covectors `[M,C,P,200]` in encoder feature coordinates. Return float32 `[M,C,P,200]`. Row m is the gradient with respect to the embedding at batch 0 of the scalar product of probe m with the encoder output at batch 0. The harness already accounts for the final projection in these probes.
* `ArrayModel.transfer(pilot, mask, cotangent, basis)` gets the preceding result as cotangent. Return float64 `[M,D]`. Entry m,d is the derivative at zero of line m for voltage `pilot + ε basis[d]`, with fixed mask and readout. Equivalently, the relevant embedding covector is cotangent m. The line offset is absent. Units are instrument units per coefficient.
* For each of these two returns on every recording, the Frobenius norm of the error divided by the Frobenius norm of the independently differentiated reference must be at most 0.00003. Reference norms are positive. The reference uses float32 model arithmetic and converts the final directional sensitivities to float64.

## Trial model and reconstruction

`ArrayModel.recover(response, data, sigma, active, faults, groups)` receives your transfer matrix, measured lines `data[M,K]` in float64, scalar standard deviation sigma > 0 in instrument units, integer active event count S, integer faulty line count R and integer G. H is D − 3G. The following measurement definition uses the true calibration matrix, partitioned into the first 3G columns A and final H columns B.

Each group g is a candidate dipole site and transient waveform. Its three consecutive columns 3g through 3g+2 are the responses to orthogonal Cartesian components in the provided basis (x toward the right, y anterior, z superior). Coefficients include the scale of the given field normalization. The final H fields represent non-neural ocular and muscle responses. All waveforms and their latencies are given by the basis, with no additional shifts. For each k the experiment measures the **linear differential** response. The pilot is excluded from all targets.

    data = A X + B U + F + N

* X has shape (3G,K). Exactly S groups are nonzero. Each active 3-by-K block has rank one, representing a fixed spatial direction and a varying signed drive across repeats. The directions and supports are unknown. Drives may be strongly correlated across events and have independent variation. The active drives have full row rank. Different sites can have the same waveform.
* U has shape (H,K) with unrestricted varying nuisance amplitudes. F is additive corruption on exactly R whole readout rows, common row support across repeats, varying amplitudes. These are different from masked EEG patches. N is independent zero-mean Gaussian line noise with standard deviation sigma. The signal and corrupted lines may both be strong. S and R are positive, S < G and S + R + H < M.
* Return a pair `(Xhat, Uhat)` of float64 tensors in the stated shapes and coefficient order. Report coefficients themselves. No sign, rotation, rescaling or permutation is applied by the grader.

### Hard checks on each recording

1. Exactly S estimated blocks must have at least one nonzero entry. Others must be exactly zero. On each nonzero block the second singular value must be at most 0.000001 times the first. Absolute neural coefficients may not exceed 25 and absolute nuisance coefficients may not exceed 40.
2. The reconstructed neural voltage alone at each missing sample of every repeat must have absolute value at most 100 µV. For any neural coefficient matrix Z, voltage is the sum of the first 3G basis fields weighted by each column of Z, with no further masking, filtering or re-referencing. The pilot and nuisance are excluded.
3. Rank the rows of `data − A Xhat − B Uhat` by descending Euclidean norm over repeats, smaller index first for exact ties. The first R indices as a set must equal the true faulty lines.

## Noise-normalized error

The five linear readouts L below act on a pair of coefficient matrices (Z,V). Every norm is Frobenius, including over all repeats. Let W(Z) denote the neural voltage on exactly the missing patches in the preceding definition.

| Error | L(Z,V) |
|---|---|
| Missing voltage | W(Z) |
| Fast changes | W(Z) at sample n+1 minus sample n for n=0 through 198 within each patch, without padding or cross-boundary differences |
| Source components | Z |
| Nuisance separation | B V on all M lines |
| Clean neural telemetry | A Z on all M lines |

Each error is the norm of L(Xhat − X, Uhat − U) divided by the corresponding recording-specific unit-noise response times sigma. This accounts for the geometry and sensitivity of the instrument. The following specifies the denominator completely. It is computed privately at the true solution and is never required as output.

Use the linear space of perturbations (Z,V) at the truth. V is arbitrary. Z vanishes on inactive groups. For each true active block written as a unit column d times a row w, the allowed block variation is `d a + b w`, for arbitrary row a and three-vector b perpendicular to d. The sign choice for d has no effect. Let J be the matrix of `(Z,V) ↦ A Z + B V` restricted to this space and to the nonfaulty rows. Let L also denote its specified readout matrix on the same space, retaining all specified output entries. Use any orthonormal coordinates in that space with Euclidean entrywise norms and consistent flattening. The unit-noise response is `||L J⁺||_F`, where ⁺ means the Moore–Penrose inverse. The graded designs have full column rank on this space and positive denominators. Equivalently this is the root expected squared output norm from the local least-squares response to independent unit-variance noise in every healthy line and repeat.

There are 12 equally weighted recordings. For **each** error, the arithmetic mean of its 12 ratios must be **≤ 1.22** and every individual ratio must be **≤ 1.29**. Apply comparisons before rounding. All interface, calibration, hard and numerical checks are conjunctive. Passing yields 1.0, any failure yields 0.0.
