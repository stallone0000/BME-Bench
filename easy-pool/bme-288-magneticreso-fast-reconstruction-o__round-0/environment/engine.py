"""Single slice, integer readout, absolute amplitude calibration."""
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from torch import nn

@dataclass
class gridding_params:
    num_inputs: Optional[int] = 5
    kern_width: Optional[float] = 2.0
    oversamp_grid: Optional[float] = 1.0
    interp_readout: Optional[bool] = False
    uniform_readout: Optional[bool] = True
    use_noise_cov: Optional[bool] = False
    grid: Optional[bool] = True
    greedy_radius: Optional[float] = None


def _readout_offsets(num_inputs: int, device: torch.device) -> torch.Tensor:
    return torch.arange(num_inputs, device=device, dtype=torch.float32) - (num_inputs - 1) / 2


def choose_source_target(
    trj: torch.Tensor,
    grid_params: gridding_params,
    batch_size: Optional[int] = 500,
    verbose: Optional[bool] = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build source indices and source-to-target vectors for local kernel training/inference.
    """

    nro = trj.shape[0]
    d = trj.shape[-1]
    num_inputs = grid_params.num_inputs
    readout_spacing = grid_params.kern_width / max(num_inputs - 1, 1)
    device = trj.device

    trj_flt = trj.reshape((nro, -1, d)).swapaxes(0, 1)
    src_inds = torch.zeros((*trj_flt.shape[:-1], num_inputs), dtype=torch.float32, device=device)
    src_vecs = torch.zeros((*src_inds.shape, d), dtype=torch.float32, device=device)

    zero = torch.tensor([0], device=device)
    ro_max = torch.tensor([nro - 1], device=device)
    ro_inputs = _readout_offsets(num_inputs, device)

    n_batches = src_inds.shape[0]
    for k in range(0, n_batches, batch_size):
        n1 = k
        n2 = min(k + batch_size, n_batches)

        trj_batch = trj_flt[n1:n2]
        if grid_params.grid:
            trj_batch_grd = torch.round(trj_batch * grid_params.oversamp_grid) / grid_params.oversamp_grid
        else:
            trj_batch_grd = trj_batch.clone()

        delta_k_readout = torch.diff(trj_batch, dim=1)
        delta_k_readout = torch.cat((delta_k_readout, delta_k_readout[:, -1:, :]), dim=1)

        closest_inds = torch.arange(nro, device=device, dtype=torch.float32)[None, :]
        delta_k_len = torch.linalg.norm(delta_k_readout, dim=-1)
        projections = torch.sum((trj_batch_grd - trj_batch) * delta_k_readout, dim=-1)
        projections = projections / delta_k_len.square().clamp_min(1e-12)
        if grid_params.interp_readout:
            closest_inds = closest_inds + projections
        closest_inds = closest_inds[..., None]

        if grid_params.uniform_readout:
            spacing = readout_spacing / delta_k_len[..., None].clamp_min(1e-12)
        else:
            spacing = torch.ones_like(delta_k_len[..., None])

        src_inds_batch = closest_inds + spacing * ro_inputs[None, None, :]
        src_inds_batch = torch.minimum(torch.maximum(src_inds_batch, zero), ro_max)
        if not grid_params.interp_readout:
            src_inds_batch = src_inds_batch.round()

        # Integer source specialization
        trj_inputs = trj_batch[torch.arange(n2-n1)[:, None, None], src_inds_batch.long()]
        src_inds[n1:n2] = src_inds_batch
        src_vecs[n1:n2] = trj_inputs - trj_batch_grd[..., None, :]

    src_inds = torch.moveaxis(src_inds, 0, 1).reshape((*trj.shape[:-1], num_inputs))
    src_vecs = torch.moveaxis(src_vecs, 0, 1).reshape((*trj.shape[:-1], num_inputs, d))
    return src_inds, src_vecs


def grid_data(
    kernel_model: nn.Module,
    ksp: torch.Tensor,
    src_inds: torch.Tensor,
    feature_vecs: torch.Tensor,
    b0_map: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = 100,
    verbose: Optional[bool] = False,
) -> torch.Tensor:
    """
    Apply a trained local kernel model to k-space data.
    """

    nc = ksp.shape[0]
    nro = ksp.shape[1]
    num_inputs = src_inds.shape[-1]
    device = ksp.device

    if b0_map is not None:
        b0_map = b0_map.to(device)

    ksp_flt = ksp.transpose(1,2)
    feature_vecs_flt = feature_vecs.transpose(0,1)
    src_inds_flt = src_inds.transpose(0,1).to(device)

    ksp_new = torch.zeros_like(ksp_flt)
    n_batches = ksp_flt.shape[1]
    for i in range(0, n_batches, batch_size):
        n1 = i
        n2 = min(i + batch_size, n_batches)

        batch_inds = torch.arange(n1, n2, device=device) - n1
        feature_vecs_batch = feature_vecs_flt[n1:n2].to(device)
        src_inds_batch = src_inds_flt[n1:n2]

        ksp_interp = ksp_flt[:, n1:n2].permute(1,2,0)[
            batch_inds[:,None,None], src_inds_batch.long()].reshape(-1,num_inputs,nc)
        feature_vecs_batch_rs = feature_vecs_batch.reshape((n2-n1)*nro,-1)
        if b0_map is not None:
            ksp_output, _ = kernel_model(feature_vecs_batch_rs, ksp_interp, b0_map=b0_map)
        else:
            ksp_output, _ = kernel_model(feature_vecs_batch_rs, ksp_interp)

        ksp_output = ksp_output.reshape(n2-n1,nro,nc).permute(2,0,1)
        ksp_new[: ksp_output.shape[0], n1:n2, :] = ksp_output

    ksp_new = ksp_new.swapaxes(-2, -1).reshape(ksp.shape)
    return ksp_new

class KernelBank(nn.Module):
    def forward(self, feature_vecs, source_pts):
        kernel = feature_vecs.reshape(len(source_pts),source_pts.shape[-1],-1)
        # Apply to source points
        source_pts = source_pts.flatten(1).unsqueeze(-1)
        target = (kernel @ source_pts)[..., 0]

        return target, kernel
    

def conjugate_gradient(AHA: nn.Module, 
                       AHb: torch.Tensor, 
                       P: Optional[nn.Module] = None,
                       num_iters: Optional[int] = 10, 
                       lamda_l2: Optional[float] = 0.0,
                       tolerance: Optional[float] = 1e-8,
                       return_resids: Optional[bool] = False,
                       weights: Optional[torch.Tensor] = None,
                       verbose=True) -> torch.Tensor:
    """Conjugate gradient for complex numbers. The output is also complex.
    Solve for argmin ||Ax - b||^2. Inspired by sigpy!
    
    Parameters:
    -----------
    AHA : nn.Module 
        Linear operator representing the gram/normal operator of A
    AHb : torch.tensor
        The A hermitian transpose times b
    P : nn.Module
        Preconditioner 
    num_iters : int 
        Max number of iterations.
    lamda_l2 : float
        Replaces AHA with AHA + lamda_l2 * I
    tolerance : float 
        Used as stopping criteria
    return_resids : bool
        toggles return of residuals
    verbose : bool
        toggles print statements
    
    Returns:
    ---------
    x : torch.tensor <complex>
        least squares estimate of x, same shape as x0 if provided    
    """

    # Default preconditioner is identity matrix
    if P is None:
        P = lambda x : x
    
    # Tikonov regularization
    if weights is not None:
        AHA_wrapper = lambda x : AHA(x) + lamda_l2 * weights * x
    else:
        AHA_wrapper = lambda x : AHA(x) + lamda_l2 * x

    # Start at AHb
    x0 = AHb.clone()
    if num_iters == 0:
        return x0

    # Define iterative vars
    r = AHb - AHA_wrapper(x0)
    z = P(r)
    p = z.clone()

    if return_resids:
        resids = []
        xs = [x0.clone()]

    # Main loop
    for i in range(num_iters):
        
        # Apply model
        Ap = AHA_wrapper(p)
        pAp = torch.real(torch.sum(p.conj() * Ap)).item()

        if pAp <= 0: break
        # Update x
        # assert pAp > 0, 'A is not Semi-Definite'
        rz = torch.real(torch.sum(r.conj() * z))
        alpha = rz / pAp
        x0 = x0 + alpha * p

        # Update r
        r = r - alpha * Ap
        rnrm = torch.norm(r)
        if return_resids:
            resids.append(rnrm.item())
            xs.append(x0.clone())
        if rnrm < tolerance:
            break

        # Update z
        z = P(r)

        # Update p
        beta = torch.real(torch.sum(r.conj() * z)) / rz
        p = z + beta * p
    
    if return_resids:
        return resids, xs
    else:
        return x0

def geometry(trj):
    params = gridding_params(uniform_readout=False)
    inds, vecs = choose_source_target(trj, params)
    return inds, vecs, trj.round()


def reconstruct(samples, targets, maps):
    """Centered Cartesian reconstruction retaining sample multiplicities."""
    n = maps.shape[-1]
    x, y = (targets.long() + n//2).unbind(-1)
    address = (y % n)*n + x % n

    def adjoint(data):
        grid = torch.zeros_like(maps).flatten(1)
        grid.index_add_(1, address.flatten(), data.flatten(1))
        img = torch.fft.ifft2(torch.fft.ifftshift(grid.view_as(maps), dim=(-2,-1)), norm='ortho')
        return (torch.fft.fftshift(img, dim=(-2,-1))*maps.conj()).sum(0)

    def normal(img):
        coils = torch.fft.ifftshift(maps*img, dim=(-2,-1))
        spec = torch.fft.fftshift(torch.fft.fft2(coils, norm='ortho'), dim=(-2,-1))
        return adjoint(spec.flatten(1)[:,address])

    return conjugate_gradient(normal, adjoint(samples), num_iters=16, lamda_l2=.025)
