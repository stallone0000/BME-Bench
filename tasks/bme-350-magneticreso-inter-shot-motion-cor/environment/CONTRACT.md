# Segmented 3D perfusion reconstruction

This is an offline inverse problem. Each call concerns one independent scan of a synthetic head, with one tag volume and one control volume. They share a reference frame. The small signed control minus tag difference is the perfusion-weighted signal. All signal values are in common normalized scanner units. There is no unknown global scale. The supplied maps include the receive phase reference.

## Submission and execution

Complete both of these functions in place. You may add Python helpers under mrtk/. The worker copies pipeline.py and regular .py files under mrtk/ into a clean temporary directory and runs with the installed Python 3 packages on CPU as an unprivileged user. Use only those sources and array inputs. Do not change pipeline.py, mrtk/recon/mrop.py or mrtk/math/fft_utils.py (byte-checked), replace their behavior at runtime, access tests, write files or use external data. No subprocesses, network, or state learned across calls. Return deterministic arrays, with no need for a CLI. Budget 2 CPUs and 3 GiB total working memory, 600 s for all verification including startup, generation and checks.

* mrtk/math/rigid_transform.py — build_trilinear_interpolation_matrix(shape, T) returns a real SciPy sparse matrix of shape (N,N), N=X Y Z. T is a float64 4×4 homogeneous pull matrix acting on **uncentered array index columns** [i,j,k,1]. Its first three output coordinates give the reference sampling position of that scanner voxel. Both matrix axes use NumPy C flattening, z fastest. The current implementation is unreliable. The operator must be linear on complex fields too. Independent identity and rigid probes include nonsymmetric grids, arbitrary complex data and boundaries, with maximum absolute error ≤1e-9 on unit-scale fields.
* mrtk/recon/mr3d.py — ASL.reconstruct(self, adjoint) returns (images, state). Keep the constructor interface. Both outputs must be finite NumPy float64 arrays. images has shape (2,X,Y,Z) in tag then control order, with each value in [0,2]. state has shape (8,10) in chronological order. Each row is (rx,ry,rz,tx,ty,tz,b,gx,gy,gz). Componentwise absolute bounds in that order are (0.3,0.3,0.3,3,3,3,1.5,0.15,0.15,0.15). Row zero must be exactly zero, including phase. Return the original physical units. No rescaling, spatial alignment, sign flip or permutation is performed before scoring.

Run python3 smoke.py in /workspace to check imports and output shapes on a single small noiseless interface example. This example is outside the scored size range. A successful smoke check gives no evidence of accuracy.

## Geometry and clock

Each spatial array has axes (x readout, y phase encoding, z partition) in a right-handed basis, 3.6 mm isotropic. Indices start at zero. Scored dimensions are multiples of four in [12,24]. No array flips. The geometric center c=((X−1)/2,(Y−1)/2,(Z−1)/2) can be half-integral. It differs from the Fourier DC index.

Shot l=0,...,7 starts at 4l seconds. Motion and phase are constant within it. All eight are available at once. self.condition is an int64 vector of length eight with 0 for tag and 1 for control. Each contrast covers four complementary masks once each. Their order is arbitrary. Acquisition either alternates tag and control for each mask, or takes all tag shots followed by all control shots in the same mask order. Shot zero defines the common frame.

The rotation vector r is a right-handed active axis-angle vector in radians (axis r/||r||, angle ||r||, identity at zero). R is its rotation matrix. A centered reference point u moves to R u + t in centered scanner coordinates, with t in voxels, applied after rotation. At scanner index n, the corresponding reference index is c + Rᵀ(n−c−t). Sample there by trilinear interpolation. For each coordinate q the two integer neighbors are floor(q) and floor(q)+1 with weights 1−frac(q) and frac(q). Multiply the three axis weights. Each out-of-range neighbor contributes zero independently, including for points just outside a face. No wrap or clamping. This rule also defines the required sparse pull for general T. For actual shots pipeline.pull constructs T with the center already included.

## Data model

* self.shape is (X,Y,Z). self.maps is a known complex128 array (8,X,Y,Z) of stationary scanner-frame sensitivities, with sum of squared magnitudes one per voxel. The eight virtual channels can separate shifted copies quite unevenly.
* self.mask is a boolean array (X,Y,Z,8) in centered Fourier order, constant along x. True means sampled. Shot lattices use (Ry,Rz,D) equal to (1,4,2) or (2,2,1). At zero-based array indices y,z the lattice label is y mod Ry + Ry times ((z − D floor(y/Ry)) mod Rz). Each shot selects a single label. Use the supplied shot order.
* F acts on the three spatial axes only. It is fftshift(fftn(ifftshift(v), norm="ortho")) with negative forward exponent, DC at floor(shape/2), no padding. F* is the corresponding inverse. S multiplies by self.maps and S* sums over coils with conjugate weights. M_l is multiplication by the shot mask over all coils.
* Let v_l be the pull of the real image selected by condition[l]. The noiseless k-space for this shot is Y_l = M_l F S (v_l exp(i (b_l + g_l·(n−c)))). Phase offset b is in radians, phase slopes g in radians per voxel in scanner coordinates. Add independent zero-mean Gaussian noise of standard deviation self.sigma (float, per real or imaginary component) at each acquired complex sample. Unsampled bins remain zero.
* The argument adjoint is complex128 (X,Y,Z,8). Its last-axis slice l equals S* F* M_l applied to the noisy shot. No additional normalization, trajectory weights, phase correction or motion correction has been applied. This is the only measurement array passed to the method.

The reference anatomy has spatial texture, partial-volume boundaries, ventricular regions and a peripheral grey-matter layer. Typical tissue intensities are of order one. Perfusion is of order one percent, with stronger cortical than deep white-matter signal, local deficits or enhancements, and spatial variability even at similar intensities. Neither a tissue mask nor a motion trace is supplied. Motion can drift, oscillate or jump. The output bounds above cover the true states. The only degradations after interpolation are the indicated phase, coil encoding, masking and thermal noise.

## Acceptance

The fixed pipeline encodes the returned images and states through the submitted sparse pull. Every complex bin of that prediction must agree to absolute error ≤1e-8 with independent encoding of the same submitted arrays. Contract and physical checks must hold on every scan.

Let X be the pair of true images, D=X[1]−X[0], Y the stack of noiseless masked k-space over all shots, and hats denote corresponding predictions. For any array A, E(A)=||Â−A||₂/||A||₂ over **all** elements (complex modulus where appropriate). Denominators are nonzero. G concatenates all first forward differences along each spatial axis separately, in index units, omitting the final index of that axis and using no padding. For motion, average the squared Euclidean distance between predicted and true moved points R_l u+t_l uniformly over l=1,...,7 and all N centered reference grid points u=n−c, then take the square root. This is a distance in voxels.

There are 12 hidden physical regimes, each with four scans. Compute each error separately per scan, then its arithmetic mean within each regime. The pooled score is the arithmetic mean of those 12 means. Pass requires **both** columns on **every** row. The second column of limits applies individually to each regime. Comparisons are inclusive, without rounding. Reward is 1 for a full pass and 0 otherwise.

| Error | Pooled maximum | Each regime maximum |
|---|---:|---:|
| Pair E(X) | 0.0081 | 0.01055 |
| Perfusion E(D) | 0.176 | 0.190 |
| Perfusion detail E(GD) | 0.310 | 0.336 |
| Clean acquisition E(Y) | 0.0048 | 0.00545 |
| Motion RMS | 0.00596 | 0.00710 |
