"""Diagonal kernels for full-epoch inference."""
from collections import defaultdict
from typing import Optional, Mapping, Tuple, Union
import logging
from functools import partial
import math
import numpy as np
from scipy import special as ss
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat, reduce
log = logging.getLogger(__name__)
contract = torch.einsum
_conj = lambda x: torch.cat([x, x.conj()], dim=-1)
_c2r = torch.view_as_real
_r2c = torch.view_as_complex
if tuple(map(int, torch.__version__.split('.')[:2])) >= (1, 10):
    _resolve_conj = lambda x: x.conj().resolve_conj()
else:
    _resolve_conj = lambda x: x.conj()

def log_vandermonde_naive(v, x, L, conj=True):
    vandermonde_matrix = torch.exp(x.unsqueeze(-1) * torch.arange(L).to(x))
    vandermonde_prod = contract('... n, ... n l -> ... l', v, vandermonde_matrix)
    return 2 * vandermonde_prod.real

def Activation(activation=None, dim=-1):
    if activation in [None, 'id', 'identity', 'linear']:
        return nn.Identity()
    elif activation == 'tanh':
        return nn.Tanh()
    elif activation == 'relu':
        return nn.ReLU()
    elif activation == 'gelu':
        return nn.GELU()
    elif activation == 'elu':
        return nn.ELU()
    elif activation in ['swish', 'silu']:
        return nn.SiLU()
    elif activation == 'glu':
        return nn.GLU(dim=dim)
    elif activation == 'sigmoid':
        return nn.Sigmoid()
    elif activation == 'softplus':
        return nn.Softplus()
    else:
        raise NotImplementedError("hidden activation '{}' is not implemented".format(activation))

def dplr(init='lin', N=64, rank=1, H=1, dtype=torch.float, real_random=False, real_scale=1.0, imag_random=False, imag_scale=1.0, B_random=False, B_init='constant', B_scale=1.0, P_scale=1.0, normalize=False):
    assert dtype == torch.float or dtype == torch.double
    dtype = torch.cfloat if dtype == torch.float else torch.cdouble
    pi = torch.tensor(math.pi)
    if real_random:
        real_part = torch.rand(H, N // 2)
    else:
        real_part = 0.5 * torch.ones(H, N // 2)
    real_part = real_scale * real_part
    if imag_random:
        imag_part = N // 2 * torch.rand(H, N // 2)
    else:
        imag_part = repeat(torch.arange(N // 2), 'n -> h n', h=H)
    if init in ['random', 'rand']:
        imag_part = torch.exp(torch.randn(H, N // 2))
    elif init == 'real':
        imag_part = 0 * imag_part
        if real_random:
            real_part = torch.rand(H, N // 2) * N // 2
        else:
            real_part = 1 + repeat(torch.arange(N // 2), 'n -> h n', h=H)
    elif init in ['linear', 'lin']:
        imag_part = pi * imag_part
    elif init in ['inverse', 'inv']:
        imag_part = 1 / pi * N * (N / (1 + 2 * imag_part) - 1)
    elif init in ['inverse2', 'inv2']:
        imag_part = 1 / pi * N * (N / (1 + imag_part) - 1)
    elif init in ['quadratic', 'quad']:
        imag_part = 1 / pi * (1 + 2 * imag_part) ** 2



    else:
        raise NotImplementedError
    imag_part = imag_scale * imag_part
    A = -real_part - 1j * imag_part
    assert torch.all(A.real < 0.0001) and torch.all(A.imag <= 0.0)
    if B_random:
        log.warning("'B_random' is deprecated in favor of B_init='random' and will be deprecated in a future version.")




    if B_init == 'constant':
        B = torch.ones(H, N // 2, dtype=dtype)
    elif B_init == 'random':
        B = torch.randn(H, N // 2, dtype=dtype)
    elif B_init == 'alternating':
        B = torch.ones(H, N // 4, 2, dtype=dtype)
        B[:, :, 1] *= -1
        B = B.view(H, N // 2)
    elif B_init == 'unit-cw':
        z = torch.tensor(torch.exp(-2j * pi / N), dtype=dtype)
        B = z ** torch.arange(0, N // 2)
        B = repeat(B, 'n -> h n', h=H).clone().contiguous()
    elif B_init == 'unit-ccw':
        z = torch.tensor(torch.exp(2j * pi / N), dtype=dtype)
        B = z ** torch.arange(0, N // 2)
        B = repeat(B, 'n -> h n', h=H).clone().contiguous()
    else:
        raise NotImplementedError
    B *= B_scale
    if normalize:
        norm = -B / A
        zeta = 2 * torch.sum(torch.abs(norm) ** 2, dim=-1, keepdim=True)
        B = B / zeta ** 0.5
    if B_init in ['legs', 'hippo']:
        P = repeat(P, 'r n -> r h n', h=H).clone().contiguous()
    else:
        P = torch.randn(rank, H, N // 2, dtype=dtype)
        P = P * P_scale
    V = torch.eye(N, dtype=dtype)[:, :N // 2]
    V = repeat(V, 'n m -> h n m', h=H)
    return (A, P, B, V)

def ssm(init, N, R, H, **ssm_args):
    if init.startswith('diag') or init.startswith('dplr'):
        if init.startswith('diag'):
            ssm_args['P_scale'] = 0.0
        args = init[4:].split('-')
        assert args[0] == ''
        if len(args) > 1:
            ssm_args['init'] = args[1]
        A, P, B, V = dplr(N=N, rank=R, H=H, **ssm_args)
    else:
        raise ValueError("Expected diagonal initialization")




    return (A, P, B, V)
combinations = {'diag': ['diag-inv','diag-lin']}

def combination(inits, N, R, S, **ssm_args):
    if isinstance(inits, str):
        inits = combinations[inits] if inits in combinations else [inits]
    assert S % len(inits) == 0, f'{S} independent trainable SSM copies must be multiple of {len(inits)} different inits'
    A, P, B, V = zip(*[ssm(init, N, R, S // len(inits), **ssm_args) for init in inits])
    A = torch.cat(A, dim=0)
    P = torch.cat(P, dim=1)
    B = torch.cat(B, dim=0)
    V = torch.cat(V, dim=0)
    return (A, P, B, V)

def inv_transform(param, transform='none'):
    param = torch.clamp(param, min=0.0001)
    if transform == 'none':
        return param
    elif transform == 'exp':
        return torch.log(param)
    elif transform == 'relu':
        return param
    elif transform == 'sigmoid':
        return torch.logit(param)
    elif transform == 'softplus':
        return torch.log(torch.exp(param) - 1)
    else:
        raise NotImplementedError

def param_transform(param, transform='none'):
    if transform == 'none':
        p = param
    elif transform == 'exp':
        p = torch.exp(param)
    elif transform == 'relu':
        p = F.relu(param) + 0.0001
    elif transform == 'sigmoid':
        p = F.sigmoid(param)
    elif transform == 'softplus':
        p = F.softplus(param)
    else:
        raise NotImplementedError
    return p

class Kernel(nn.Module):

    def __init__(self, d_model: int=0, channels: int=1, l_max: Optional[int]=None, lr: Union[float, Optional[Mapping]]=None, wd: Union[float, Optional[Mapping]]=0.0, verbose: bool=True, **kwargs):
        super().__init__()
        assert d_model > 0
        self.H = self.d_model = d_model
        self.L = self.l_max = l_max
        self.channels = channels
        self.lr = lr
        self.wd = wd
        self.verbose = verbose
        if self.verbose and len(kwargs) > 0:
            log.info(f'{type(self)} extra kwargs: {kwargs}')
        if self.lr is None or isinstance(self.lr, float):
            self.lr_dict = defaultdict(lambda: self.lr)
        else:
            self.lr_dict = defaultdict(lambda: None)
            self.lr_dict.update(self.lr)
        if self.wd is None or isinstance(self.wd, float):
            self.wd_dict = defaultdict(lambda: self.wd)
        else:
            self.wd_dict = defaultdict(lambda: None)
            self.wd_dict.update(self.wd)

    def register(self, name, tensor, lr=None, wd=0.0):
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            optim = {}
            if lr is not None:
                optim['lr'] = lr
            if wd is not None:
                optim['weight_decay'] = wd
            setattr(getattr(self, name), '_optim', optim)

class SSMKernel(Kernel):

    def init_dt(self):
        if self.deterministic:
            assert self.dt_tie, 'Deterministic dt initialization is tied'
            assert self.dt_transform == 'exp', "Deterministic dt transform should be 'exp' for simplicity"
            inv_dt = torch.exp(torch.linspace(math.log(self.dt_min), math.log(self.dt_max), self.H)).unsqueeze(-1)
        else:
            shape = (self.H, 1) if self.dt_tie else (self.H, self.N // 2)
            inv_dt = torch.rand(*shape, dtype=self.dtype) * (math.log(self.dt_max) - math.log(self.dt_min)) + math.log(self.dt_min)
            if self.dt_transform != 'exp':
                inv_dt = inv_transform(torch.exp(inv_dt), self.dt_transform)
        return inv_dt

    def init_ssm_real(self):
        A, B = transition(self.init, self.N)
        A = torch.as_tensor(A, dtype=self.dtype)
        B = torch.as_tensor(B, dtype=self.dtype)[:, 0]
        B = repeat(B, 'n -> v n', v=self.n_ssm).clone().contiguous()
        A = repeat(A, 'n m -> v n m', v=self.n_ssm).clone().contiguous()
        if self.deterministic:
            C = torch.zeros(self.channels, self.H, self.N, dtype=self.dtype)
            C[..., :1] = 1.0
        else:
            C = torch.randn(self.channels, self.H, self.N, dtype=self.dtype)
        return (A, B, C)

    def init_ssm_dplr(self):
        A, P, B, V = combination(self.init, self.N, self.rank, self.n_ssm, **self.init_args)
        if self.deterministic:
            C = torch.zeros(self.channels, self.n_ssm, self.N, dtype=self.cdtype)
            C[:, :, :1] = 1.0
            C = contract('hmn, chn -> chm', V.conj().transpose(-1, -2), C)
            C = repeat(C, 'c t n -> c (v t) n', v=self.H // C.size(-2)).clone().contiguous()
        else:
            C = torch.randn(self.channels, self.H, self.N // 2, dtype=self.cdtype)
        assert self.n_ssm % B.size(-2) == 0 and self.n_ssm % P.size(-2) == 0 and (self.n_ssm % A.size(-2) == 0)
        B = repeat(B, 't n -> (v t) n', v=self.n_ssm // B.size(-2)).clone().contiguous()
        P = repeat(P, 'r t n -> r (v t) n', v=self.n_ssm // P.size(-2)).clone().contiguous()
        A = repeat(A, 't n -> (v t) n', v=self.n_ssm // A.size(-2)).clone().contiguous()
        self.N //= 2
        return (A, P, B, C)

    def __init__(self, d_model: int=0, channels: int=1, l_max: Optional[int]=None, lr: Union[float, Optional[Mapping]]=None, wd: Union[float, Optional[Mapping]]=0.0, verbose: bool=True, d_state: int=64, deterministic: bool=False, dt_min: float=0.001, dt_max: float=0.1, dt_tie: bool=True, dt_transform: str='exp', rank: int=1, n_ssm: Optional[int]=None, measure: Optional[str]=None, init: Optional[str]='legs', **init_args):
        super().__init__(d_model=d_model, channels=channels, l_max=l_max, lr=lr, wd=wd, verbose=verbose)
        self.N = d_state
        self.dtype, self.cdtype = (torch.float, torch.cfloat)
        self.deterministic = deterministic
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_tie = dt_tie
        self.dt_transform = dt_transform
        self.rank = rank
        self.n_ssm = n_ssm if n_ssm is not None else self.H
        if measure is not None:
            log.warning("Warning: 'measure' option changed to 'init' and will be removed in a future version.")
            assert init is None, "'measure' and 'init' cannot both be passed into SSMKernel"
            init, measure = (measure, init)
        self.init = init
        self.init_args = init_args

class SSMKernelDiag(SSMKernel):

    def __init__(self, disc: str='zoh', dt_fast: bool=False, real_transform: str='exp', imag_transform: str='none', bandlimit: Optional[float]=None, backend: str='naive', is_real: bool=False, **kwargs):
        if is_real and 'd_state' in kwargs:
            kwargs['d_state'] = kwargs['d_state'] * 2
        super().__init__(**kwargs)
        self.disc = disc
        self.dt_fast = dt_fast
        self.real_transform = real_transform
        self.imag_transform = imag_transform
        self.bandlimit = bandlimit
        self.backend = backend
        self.is_real = is_real
        inv_dt = self.init_dt()
        A, P, B, C = self.init_ssm_dplr()
        self.register_params(A, B, C, inv_dt, P)

    def register_params(self, A, B, C, inv_dt, P):
        assert self.backend in ['cuda', 'keops', 'naive']
        if self.dt_fast:
            inv_dt = torch.asinh(inv_dt)
        assert self.H == inv_dt.size(0)
        assert self.N == A.size(-1) == B.size(-1) == C.size(-1)
        assert self.n_ssm == A.size(-2) == B.size(-2)
        self.repeat = self.H // A.size(0)
        assert torch.all(A.real < 0.0001) and torch.all(A.imag <= 0.0)
        C = C.expand(torch.broadcast_shapes(C.shape, (1, self.H, self.N)))
        B = B.unsqueeze(0)
        assert self.channels == C.shape[0]
        self.register('inv_dt', inv_dt, self.lr_dict['dt'], self.wd_dict['dt'])
        if self.is_real:
            self.register('C', C.real, self.lr_dict['C'], None)
            self.register('B', B.real, self.lr_dict['B'], self.wd_dict['B'])
            self.register('A_real', inv_transform(-A.real, self.real_transform), self.lr_dict['A'], self.wd_dict['A'])
        else:
            self.register('C', _c2r(_resolve_conj(C)), self.lr_dict['C'], None)
            self.register('B', _c2r(B), self.lr_dict['B'], self.wd_dict['B'])
            self.register('A_real', inv_transform(-A.real, self.real_transform), self.lr_dict['A'], self.wd_dict['A'])
            self.register('A_imag', inv_transform(-A.imag, self.imag_transform), self.lr_dict['A'], self.wd_dict['A'])

    def _get_params(self, rate=1.0):
        if self.is_real:
            A = -param_transform(self.A_real, self.real_transform)
            B = self.B
            C = self.C
        else:
            A = -param_transform(self.A_real, self.real_transform) - 1j * param_transform(self.A_imag, self.imag_transform)
            B = _r2c(self.B)
            C = _r2c(self.C)
        if self.dt_fast:
            inv_dt = torch.sinh(self.inv_dt)
        else:
            inv_dt = self.inv_dt
        dt = param_transform(inv_dt, self.dt_transform) * rate
        if self.bandlimit is not None:
            freqs = dt / rate * A.imag.abs() / (2 * math.pi)
            mask = torch.where(freqs < self.bandlimit * 0.5, 1, 0)
            C = C * mask
        A = repeat(A, 't n -> (v t) n', v=self.repeat)
        B = repeat(B, 'b t n -> b (v t) n', v=self.repeat)
        dtA = dt * A
        return (dt, A, B, C)

    def forward(self, L, state=None, rate=1.0):
        dt, A, B, C = self._get_params(rate)
        dtA = dt * A
        if state is not None:
            s = state / dt
            if self.disc == 'bilinear':
                s = s * (1.0 + dtA / 2)
            elif self.disc == 'zoh':
                s = s * dtA * dtA.exp() / (dtA.exp() - 1.0)
            B = torch.cat([s, B], dim=-3)
        C = (B[:, None, :, :] * C).view(-1, self.H, self.N)
        log_vandermonde = log_vandermonde_naive
        if self.disc == 'zoh':
            C = C * (torch.exp(dtA) - 1.0) / A
            K = log_vandermonde(C, dtA, L)
        elif self.disc == 'bilinear':
            C = C * (1.0 - dtA / 2).reciprocal() * dt
            dA = (1.0 + dtA / 2) / (1.0 - dtA / 2)
            K = log_vandermonde(C, dA.log(), L)
        elif self.disc == 'dss':
            P = dtA.unsqueeze(-1) * torch.arange(L, device=C.device)
            A_gt_0 = A.real > 0
            if A_gt_0.any():
                with torch.no_grad():
                    P_max = dtA * (A_gt_0 * (L - 1))
                P = P - P_max.unsqueeze(-1)
            S = P.exp()
            dtA_neg = dtA * (1 - 2 * A_gt_0)
            num = dtA_neg.exp() - 1
            den = (dtA_neg * L).exp() - 1
            x = den * A
            x_conj = _resolve_conj(x)
            r = x_conj / (x * x_conj + 1e-07)
            C = C * num * r
            K = contract('chn,hnl->chl', C, S).float()
        else:
            raise ValueError(f'Discretization {self.disc} not supported')
        K = K.view(-1, self.channels, self.H, L)
        if state is not None:
            K_state = K[:-1, :, :, :]
        else:
            K_state = None
        K = K[-1, :, :, :]
        return (K, K_state)
kernel_registry = {'diag': SSMKernelDiag}

class FFTConv(nn.Module):

    def __init__(self, d_model, l_max=None, channels=1, swap_channels=False, bidirectional=False, activation='gelu', transposed=True, dropout=0.0, tie_dropout=False, drop_kernel=0.0, mode='diag', kernel=None, **kernel_args):
        super().__init__()
        self.d_model = d_model
        self.L = self.l_max = l_max
        self.bidirectional = bidirectional
        self.channels = channels
        self.transposed = transposed
        self.swap_channels = swap_channels
        if activation is not None and activation.startswith('glu'):
            channels *= 2
        self.activation = Activation(activation, dim=1 if self.transposed else -1)
        self.D = nn.Parameter(torch.randn(channels, self.d_model))
        if self.bidirectional:
            channels *= 2
        if mode is not None:
            assert kernel is None, 'Pass either mode or kernel but not both'
            kernel, mode = (mode, kernel)
        kernel_cls = kernel_registry[kernel]
        self.kernel = kernel_cls(d_model=self.d_model, l_max=self.l_max, channels=channels, **kernel_args)
        if tie_dropout: raise ValueError("Unsupported dropout")
        dropout_fn = nn.Dropout
        self.drop = dropout_fn(dropout) if dropout > 0.0 else nn.Identity()
        self.drop_kernel = nn.Dropout(drop_kernel) if drop_kernel > 0.0 else nn.Identity()

    def forward(self, x, state=None, rate=1.0, **kwargs):
        if not self.transposed:
            x = x.transpose(-1, -2)
        L = x.size(-1)
        l_kernel = L if self.L is None else min(L, round(self.L / rate))
        k, k_state = self.kernel(L=l_kernel, rate=rate, state=state)
        if self.bidirectional:
            k0, k1 = rearrange(k, '(s c) h l -> s c h l', s=2)
            k = F.pad(k0, (0, L)) + F.pad(k1.flip(-1), (L, 0))
        k = self.drop_kernel(k)
        k_f = torch.fft.rfft(k, n=l_kernel + L)
        x_f = torch.fft.rfft(x, n=l_kernel + L)
        y_f = contract('bhl,chl->bchl', x_f, k_f)
        y = torch.fft.irfft(y_f, n=l_kernel + L)[..., :L]
        y = y + contract('bhl,ch->bchl', x, self.D)
        if state is not None:
            assert not self.bidirectional, 'Bidirectional not supported with state forwarding'
            y = y + k_state
            raise ValueError("Full epochs only")
        else:
            next_state = None
        if self.swap_channels:
            y = rearrange(y, 'b c h l -> b (h c) l')
        else:
            y = rearrange(y, 'b c h l -> b (c h) l')
        y = self.drop(y)
        if not self.transposed:
            y = y.transpose(-1, -2)
        y = self.activation(y)
        return (y, next_state)
