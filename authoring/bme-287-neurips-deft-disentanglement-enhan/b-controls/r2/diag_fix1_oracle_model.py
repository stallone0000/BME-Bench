from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianInferenceLayer(nn.Module):
    """Diagonal Gaussian inference with either static or content-aware transition."""

    def __init__(
        self,
        d_model: int,
        *,
        transition: Literal["identity", "content_aware"] = "identity",
        num_transition_components: int = 16,
        transition_hidden: Optional[int] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.transition = str(transition)
        self.num_transition_components = int(num_transition_components)
        self.eps = float(eps)

        self.obs_log_precision = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.d_model))
        # Start with high observation precision so inference behaves close to identity initially.
        obs_last = self.obs_log_precision[-1]
        if isinstance(obs_last, nn.Linear):
            nn.init.zeros_(obs_last.weight)
            nn.init.constant_(obs_last.bias, 4.0)

        self.prior_mean = nn.Parameter(torch.zeros(self.d_model))
        self.prior_log_precision = nn.Parameter(torch.full((self.d_model,), -4.0))

        self.transition_bank: Optional[nn.Parameter] = None
        self.transition_diag_logits: Optional[nn.Parameter] = None
        self.filter_generator: Optional[nn.Module] = None
        if self.transition == "content_aware":
            if self.num_transition_components <= 0:
                raise ValueError("num_transition_components must be > 0 for content_aware transition.")
            bank = torch.eye(self.d_model).unsqueeze(0).repeat(self.num_transition_components, 1, 1)
            self.transition_bank = nn.Parameter(bank)
            self.transition_diag_logits = nn.Parameter(torch.zeros(self.num_transition_components, self.d_model))

            hidden_dim = int(transition_hidden or self.d_model * 2)
            self.filter_generator = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, self.num_transition_components),
            )
            fg_last = self.filter_generator[-1]
            if isinstance(fg_last, nn.Linear):
                nn.init.zeros_(fg_last.weight)
                nn.init.zeros_(fg_last.bias)
        elif self.transition != "identity":
            raise ValueError(f"Unsupported transition={self.transition!r}")

    def _predict(self, mean_prev: torch.Tensor, log_precision_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.transition == "identity":
            return mean_prev, log_precision_prev
        if self.transition_bank is None or self.transition_diag_logits is None or self.filter_generator is None:
            raise RuntimeError("content_aware transition is not initialized correctly.")

        weights = torch.softmax(self.filter_generator(mean_prev), dim=-1)  # (B,N)
        transition = torch.einsum("bn,nij->bij", weights, self.transition_bank)  # (B,D,D)
        mean_pred = torch.einsum("bij,bj->bi", transition, mean_prev)  # (B,D)

        diag_scale_bank = F.softplus(self.transition_diag_logits) + 1e-3  # (N,D), positive
        diag_scale = torch.einsum("bn,nd->bd", weights, diag_scale_bank).clamp_min(self.eps)  # (B,D)
        log_precision_pred = log_precision_prev + torch.log(diag_scale)
        return mean_pred, log_precision_pred

    def forward(
        self,
        z_seq: torch.Tensor,
        *,
        remove_mean: Optional[torch.Tensor] = None,
        remove_log_precision: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if z_seq.dim() != 3:
            raise ValueError(f"GaussianInferenceLayer expects z_seq (B,S,D), got {tuple(z_seq.shape)}")
        if z_seq.size(-1) != self.d_model:
            raise ValueError(f"Expected z_seq last dim {self.d_model}, got {z_seq.size(-1)}")
        if remove_mean is not None and remove_mean.shape != z_seq.shape:
            raise ValueError(f"remove_mean shape mismatch: expected {tuple(z_seq.shape)}, got {tuple(remove_mean.shape)}")
        if remove_log_precision is not None and remove_log_precision.shape != z_seq.shape:
            raise ValueError(
                "remove_log_precision shape mismatch: "
                f"expected {tuple(z_seq.shape)}, got {tuple(remove_log_precision.shape)}"
            )

        bsz, steps, _ = z_seq.shape
        device_type = "cuda" if z_seq.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            z = z_seq.float()
            obs_log_precision = self.sensor_precision if hasattr(self, "sensor_precision") else self.obs_log_precision(z).float()  # (B,S,D)
            z_obs = z if remove_mean is None else z - remove_mean.float()

            if remove_log_precision is not None:
                obs_precision = torch.exp(obs_log_precision)
                remove_precision = torch.exp(remove_log_precision.float()).clamp_min(self.eps)
                # Harmonic-mean fusion for counterpart uncertainty.
                obs_precision = (obs_precision * remove_precision) / (obs_precision + remove_precision + self.eps)
                obs_log_precision = torch.log(obs_precision + self.eps)

            mean_prev = self.initial if hasattr(self, "initial") else self.prior_mean.float().unsqueeze(0).expand(bsz, -1)
            log_precision_prev = self.prior_log_precision.float().unsqueeze(0).expand(bsz, -1)

            post_means = []
            post_logs = []
            pred_means = []
            pred_logs = []

            for t in range(steps):
                mean_pred, log_precision_pred = self._predict(mean_prev, log_precision_prev)  # (B,D), (B,D)
                pred_means.append(mean_pred.unsqueeze(1))
                pred_logs.append(log_precision_pred.unsqueeze(1))

                gate_logits = torch.stack([obs_log_precision[:, t, :], log_precision_pred], dim=-1)  # (B,D,2)
                gains = torch.softmax(gate_logits, dim=-1)
                gain_obs = gains[..., 0]
                gain_prev = gains[..., 1]

                mean_post = gain_obs * z_obs[:, t, :] + gain_prev * mean_pred
                log_precision_post = torch.logsumexp(gate_logits, dim=-1)

                post_means.append(mean_post.unsqueeze(1))
                post_logs.append(log_precision_post.unsqueeze(1))
                mean_prev = mean_post
                log_precision_prev = log_precision_post

            posterior_mean = torch.cat(post_means, dim=1)
            posterior_log_precision = torch.cat(post_logs, dim=1)
            predict_mean = torch.cat(pred_means, dim=1)
            predict_log_precision = torch.cat(pred_logs, dim=1)

        return {
            "posterior_mean": posterior_mean.to(dtype=z_seq.dtype),
            "posterior_log_precision": posterior_log_precision.to(dtype=z_seq.dtype),
            "predict_mean": predict_mean.to(dtype=z_seq.dtype),
            "predict_log_precision": predict_log_precision.to(dtype=z_seq.dtype),
            "obs_log_precision": obs_log_precision.to(dtype=z_seq.dtype),
        }


class GaussianBranchDisentangler(nn.Module):
    """Four-layer Gaussian disentangler: static -> dynamic -> static -> dynamic."""

    def __init__(
        self,
        d_model: int,
        *,
        num_transition_components: int = 16,
        transition_hidden: Optional[int] = None,
        remove_gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.window_norm = nn.Identity()
        self.layer1_static = GaussianInferenceLayer(d_model, transition="identity")
        self.layer2_dynamic = GaussianInferenceLayer(
            d_model,
            transition="content_aware",
            num_transition_components=num_transition_components,
            transition_hidden=transition_hidden,
        )
        self.layer3_static = GaussianInferenceLayer(d_model, transition="identity")
        self.layer4_dynamic = GaussianInferenceLayer(
            d_model,
            transition="content_aware",
            num_transition_components=num_transition_components,
            transition_hidden=transition_hidden,
        )
        self.remove_gate_12_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))
        self.remove_gate_23_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))
        self.remove_gate_34_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))

    def forward(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        if feats.dim() != 4:
            raise ValueError(f"GaussianBranchDisentangler expects feats (B,C,S,D), got {tuple(feats.shape)}")
        mixed_windows = feats.mean(dim=1)  # (B,S,D)
        z_seq = self.window_norm(mixed_windows)

        layer1 = self.layer1_static(z_seq)

        gate12 = torch.sigmoid(self.remove_gate_12_logit)
        log_gate12 = torch.log(gate12.clamp_min(1e-6))
        layer2 = self.layer2_dynamic(
            z_seq,
            remove_mean=gate12 * layer1["predict_mean"],
            remove_log_precision=layer1["predict_log_precision"] + log_gate12,
        )

        gate23 = torch.sigmoid(self.remove_gate_23_logit)
        log_gate23 = torch.log(gate23.clamp_min(1e-6))
        layer3 = self.layer3_static(
            z_seq,
            remove_mean=gate23 * layer2["predict_mean"],
            remove_log_precision=layer2["predict_log_precision"] + log_gate23,
        )

        gate34 = torch.sigmoid(self.remove_gate_34_logit)
        log_gate34 = torch.log(gate34.clamp_min(1e-6))
        layer4 = self.layer4_dynamic(
            z_seq,
            remove_mean=gate34 * layer3["predict_mean"],
            remove_log_precision=layer3["predict_log_precision"] + log_gate34,
        )

        dynamic_windows = layer4["posterior_mean"]
        static_windows = layer3["posterior_mean"]

        return {
            "mixed_windows": mixed_windows,
            "dynamic_windows": dynamic_windows,
            "static_windows": static_windows,
            "layer1_mean": layer1["posterior_mean"],
            "layer2_mean": layer2["posterior_mean"],
            "layer3_mean": layer3["posterior_mean"],
            "layer4_mean": layer4["posterior_mean"],
            "remove_gate_12": gate12.to(dtype=feats.dtype),
            "remove_gate_23": gate23.to(dtype=feats.dtype),
            "remove_gate_34": gate34.to(dtype=feats.dtype),
        }


    @torch.no_grad()
    def decode(self, grid, prior, logp):
        """Fixed deployment path, CPU float32."""
        for layer in (self.layer1_static, self.layer3_static):
            layer.initial = prior
            layer.prior_log_precision.fill_(8.0)
            layer.sensor_precision = logp
        for layer in (self.layer2_dynamic, self.layer4_dynamic):
            layer.sensor_precision = logp
            layer.transition_bank[0].mul_(0.9)
            layer.transition_diag_logits[0].fill_(-2.6)
            layer.transition_diag_logits[1].fill_(-1.65)
            # Larger excursions are more persistent.
            gate = layer.filter_generator
            gate[0] = nn.Identity()
            gate[1].weight.copy_(torch.cat([torch.eye(6), -torch.eye(6)]))
            gate[1].bias.zero_()
            gate[-1].weight[1].fill_(1.5)
            gate[-1].bias[1].fill_(-1.0)
        result = self(grid)
        s = result["static_windows"].mean(1)
        c = result["dynamic_windows"] * torch.exp(-0.5 * s[:, None])
        return c, s

    # BEGIN EDITABLE
    @staticmethod
    def prepare(eeg, maps, calibration):
        return _fix1_prepare(eeg, maps, calibration)

"""Inference for a cap with contact telemetry and reference pickup."""
import numpy as np
from itertools import permutations
from scipy.linalg import hadamard

REF = np.repeat([8.,5.],3)
r,c = np.divmod(np.arange(16), 4)
i,j = np.nonzero(np.triu(abs(r[:,None]-r)+abs(c[:,None]-c)==1))
code = hadamard(8)[(r+2*c)%5] / np.sqrt(8.)
edge = np.eye(16)[i] - np.eye(16)[j]


def transfer(p, good, sigma):
    # Symmetric neighbor transfer. Estimate the axis of the two-channel
    # pilot response for each edge, pooling endpoints over a common epoch.
    u = (p @ code.T) * good[...,None]
    d = u.diagonal(axis1=2,axis2=3)
    a,b = d[...,i], d[...,j]
    x,y = u[...,i,j], u[...,j,i]
    moments = np.stack([a*a+b*b-x*x-y*y, 2*(a*x+b*y)], -1)
    cum = moments.cumsum(1)
    blocks = np.stack([cum[:,3:12],cum[:,-1:]-cum[:,3:12]],2)
    cos,sin = np.moveaxis(blocks,-1,0)
    angle = np.clip(.5*np.arctan2(sin,cos),0,.55)
    gain = .5*(np.hypot(cos,sin)-cos)
    h = np.tan(angle)/(1+np.tan(angle))
    evidence = np.where((h>.078)&(sin>0),np.maximum(gain-12*sigma,0.),0.)
    best = evidence.sum((2,3)).argmax(1)
    idx = np.arange(len(p)),best
    strength = np.where(evidence[idx]>0, np.clip(h[idx],.115,.37),0.)
    # Drop weaker candidates that would share a contact.
    scores = evidence[idx]
    incident = np.max(scores[...,None]*abs(edge),axis=2)
    strength *= scores>=np.maximum(incident[...,i],incident[...,j])
    mat = np.eye(16) - (edge.T*strength[...,None,:]) @ edge
    return np.where((np.arange(16)<best[:,None]+4)[...,None,None],mat[:,:1],mat[:,1:])


def unmix(x):
    """Profile a shared change in the two nuisance fields.

    A different weighting per band is essential when cortical power falls.
    Use the distribution of residual energy over the ten quadratures, then
    refit conditional on the inferred boundary and propagate leverage.
    """
    n = len(x)
    data = x[:,:,:5].reshape(n,16,5,2,10).swapaxes(2,3)
    data = data / np.array([8.,5.])[None,None,:,None,None]
    source, art = data[:,:,:,:3],data[:,:,:,3:]
    transpose = art.swapaxes(-1,-2)
    gram = art @ transpose
    cross = source @ transpose
    # Reject isolated gross failures of the sensor fit.
    base = 1 / np.maximum(1.,np.trace(gram,axis1=-2,axis2=-1)/180.)
    weight = base[...,None]*np.ones(3)
    ridge = np.eye(2)*1.7
    def split(total):
        acc = total.cumsum(1)
        return np.stack([acc[:,3:12],acc[:,-1:]-acc[:,3:12]],2)

    for step in range(3):
        a = split((weight[...,None,None]*gram[:,:,:,None]).sum(2))
        b = split((weight[...,None]*cross).sum(2))
        inverse = np.linalg.inv(a+ridge)
        coef = (inverse @ b[...,None])[...,0].clip(-.56,.56)
        # Compare hypotheses after profiling cortical energy. The same
        # posture should explain all three projections and both bands.
        score = np.sum(coef*b,axis=(2,3,4))
        cut = np.argmax(score,axis=1)
        def expand(v):
            sides = v[np.arange(n),cut]
            return sides[np.arange(n)[:,None],(np.arange(16)>=cut[:,None]+4).astype(int)]
        field = expand(coef)
        cleaned = source-field[:,:,None]@art
        energy = np.sum(cleaned**2,-1)
        if step<2:
            typical = np.median(energy,axis=1,keepdims=True)
            weight = base[...,None]/(.13 + .66*energy + .21*typical)
    h = expand(inverse)
    influence = np.einsum('nwbij,nwdij->nwbd',gram,h)
    # First-order loss in neural degrees of freedom and residual field drift.
    dof = np.minimum(.24,weight*influence/10)
    power = energy/(1-dof)
    variance = (.0006*gram.trace(axis1=-2,axis2=-1)[...,None] + .058*influence)
    return power.reshape(n,16,6)*REF**2, variance.reshape(n,16,6)*REF**2


def transient(obs,var):
    """Marginalize over transient spectral imbalance and preserve focal changes."""
    n = len(obs)
    delta = .5*(obs[:,:,:3]-obs[:,:,3:])
    v = .25*(var[:,:,:3]+var[:,:,3:])+.0012
    mid = np.arange(.09,.291,.01)
    levels = np.r_[0.,mid,-mid]
    dist = (delta[...,None]-levels)**2/v[...,None]
    score = (-1.6*np.log1p(dist/2.2)).sum(2)
    step = np.arange(11)
    events = np.array([(step>=a)&(step<b) for a in range(11)
                       for b in range(a+2,min(11,a+6)+1)],float)
    gain = events @ (score[:,:,1:]-score[:,:,:1])
    logprob = gain.reshape(n,-1)-np.log(gain.shape[1]*gain.shape[2]/4)
    logprob = np.column_stack((np.zeros(n),logprob))
    prob = np.exp(logprob-logprob.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    marginal = events.T @ prob[:,1:].reshape(gain.shape)
    mean = marginal @ levels[1:]
    unc = marginal @ levels[1:]**2 - mean**2
    return mean[...,None]*np.r_[1.,1.,1.,-1.,-1.,-1.], unc[...,None]


def estimate(eeg,maps):
    n,w,m,_ = eeg.shape
    spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2)/200)
    def quad(bins):
        z = spec[...,bins]
        return np.stack([z.real,-z.imag],-1).reshape(n,w,m,-1).astype(float)
    y = quad(np.r_[8:13,18:23])
    pilot = quad([31,37,43,49])
    power = np.mean(abs(spec[...,54:98])**2,-1)/2
    noise = max(np.median(power),1.e-5)
    own_p = (pilot * (2.25*code)[None,None]).sum(-1) / (2.25**2)
    good = (power>.1*noise)&(power<3*noise)&(own_p>0.18)
    mix = transfer(pilot,good,noise)
    model = mix @ maps[:,None]
    pattern = 2.25*(mix @ code)
    precision = (pattern**2).sum(-1)
    initial = ((pattern*pilot).sum(-1)/precision).clip(.28,3)
    g = initial.copy()
    # Project out the five fields and a free common reference. Profile
    # their amplitudes out again for every linearization of the gains.
    eye = np.eye(16)
    pen = np.diag([.002]*3+[.0003]*2+[.002])
    weights = good.astype(float)
    for step in range(6):
        design = np.concatenate([g[...,None]*model,np.ones_like(g[...,None])],-1)
        right = (design*weights[...,None]).swapaxes(-1,-2)
        filt = np.linalg.solve(right@design + pen*noise,right)
        x = filt@y
        resid = y-design@x
        if step==5:
            break
        proj = weights[...,None]*(eye-design@filt)
        if step==0:
            # Studentized leave-one-electrode residual localizes spectrally
            # silent contact pops even when the channel has high leverage.
            score = np.sum(resid**2,-1)*good/np.maximum(proj.diagonal(axis1=-2,axis2=-1),.01)
            peak = score.max(2,keepdims=True)
            weights *= ~((score==peak)&(peak>15.))
            continue
        signal = model @ x[...,:5,:]
        gram = signal @ signal.swapaxes(-1,-2)
        delta = np.sum(signal*resid,-1)*weights + precision*(initial-g)
        system = proj*gram + eye*precision[...,None]
        g = (g+np.linalg.solve(system,delta[...,None])[...,0]).clip(.3,2.95)
    p, field_noise = unmix(x)
    v = noise*np.tile((filt[:,:,:3]**2).sum(-1),(1,1,2))
    z = .5*np.log(np.maximum(p-8*v-.10*field_noise,.16)/REF**2)
    err = np.mean((resid*weights[...,None])**2,(-2,-1))
    inflation = np.clip(err/noise,1,18)
    var = (.0011+(1.5*v+.14*field_noise)/np.maximum(p-8*v-.10*field_noise,.25))*inflation[...,None]
    return z,var


def _fix1_prepare(eeg,maps,calibration):
    z,var = estimate(eeg,maps)
    ez,ev = estimate(*calibration[:2])
    c,s = (x.astype(float) for x in calibration[2:])
    residual = (ez-s[:,None]-np.exp(.5*s[:,None])*c).reshape(len(c),16,2,3)
    wt = 1/ev.reshape(residual.shape)
    bias = np.median(residual,(0,3),keepdims=True)
    wt /= 1+((residual-bias)/.15)**2
    bias += ((residual-bias)*wt).sum((0,3),keepdims=True)/wt.sum((0,3),keepdims=True)
    # Calibrators can have private excursions too. A paired contrast
    # estimates that nuisance without subtracting true cortical changes.
    centered = residual - bias
    vcal = ev[:,3:14]
    tilt,_ = transient(centered[:,3:14].reshape(len(c),11,6),vcal)
    residual[:,3:14] -= tilt.reshape(len(c),11,2,3)
    wt = 1/(ev.reshape(residual.shape)+.001)
    for _ in range(2):
        robust = wt / (1+((residual-bias)/.10)**2)
        bias += ((residual-bias)*robust).sum((0,3),keepdims=True)/robust.sum((0,3),keepdims=True)
    z -= np.repeat(bias.reshape(1,16,2),3,-1)
    ref = calibration[2].astype(float)
    # Fit a population covariance in response coordinates with paired spatial
    # permutations, onset jitter and independent source noise.
    ref = np.concatenate([ref[:,:,[*idx,*(j+3 for j in idx)]] for idx in permutations(range(3))])
    ref = np.concatenate([ref, ref, np.roll(ref,1,1), np.roll(ref,-1,1)])
    examples = ref[:,3:14].reshape(len(ref),-1)
    mu = examples.mean(0)
    cov = 1.10*np.cov(examples.T)+.0007*np.eye(66)
    rest = np.r_[:3,14:16]
    r = z[:,rest]
    rvar = var[:,rest]
    s = np.median(r,1)
    for _ in range(3):
        # A high-power artifact can make the plug-in log variance too
        # optimistic. Limit leverage in both tails, especially for spikes.
        delta = r - s[:, None]
        tail = 4 * delta**4 + 2 * np.maximum(delta, 0.)**4
        wr = 1 / (rvar + .16*delta**2 + tail)
        s = (r*wr).sum(1)/wr.sum(1)
    vs = 1/wr.sum(1)
    active = z[:,3:14]-s[:,None]
    correction,unc = transient(active,var[:,3:14]+vs[:,None])
    z[:,3:14] -= correction
    var[:,3:14] += unc
    scale = np.exp(.5*s[:,None])
    obs = ((z[:,3:14]-s[:,None])/scale).reshape(len(s),-1)
    v = (var[:,3:14]/scale**2).reshape(len(s),-1)
    # In gross motion failures several otherwise precise channels can jump
    # together. Positive excursions far beyond calibration rebounds get
    # bounded influence before allowing them to move the baseline.
    upper = np.percentile(examples,99.5,axis=0)
    excess = np.maximum(obs-upper-.12,0)
    shock = np.mean(excess.reshape(len(s),11,6)**2,axis=2)
    v += 5*excess**2 + np.repeat(.4*shock,6,axis=1)
    eye = np.eye(66)
    col = np.tile(np.eye(6),(11,1))
    offset = (col*(vs/scale[:,0]**2)[:,None]) @ col.T
    for k in range(2):
        system = cov + offset + eye*v[...,None]
        alpha = np.linalg.solve(system,(obs-mu)[...,None])
        content = mu + (cov@alpha)[...,0]
        v = v + .05*(obs-content)**2
    # Condition a second prior on the local strength of the event. Quiet
    # regions need stronger shrinkage than short focal suppressions. Share
    # support in time but let the two bands separate.
    amplitude = abs(content.reshape(len(s),11,6))
    nearby = np.pad(amplitude,((0,0),(1,1),(0,0)))
    support = np.maximum(amplitude,.65*np.maximum(nearby[:,2:],nearby[:,:-2]))
    support = np.maximum(support,.42*np.roll(support,3,axis=-1))
    stretch = np.clip(.27+4.3*support.reshape(len(s),-1),.32,1.8)
    local = stretch[:,:,None]*cov*stretch[:,None,:] + eye*.00055
    center = stretch*mu
    alpha = np.linalg.solve(local+offset+eye*v[...,None],(obs-center)[...,None])
    selected = center + (local@alpha)[...,0]
    content = .22*content + .78*selected
    style = s + vs/scale[:,0] * (col.T@alpha)[...,0]
    content += .045*np.minimum(content+.13,0.)
    style = style.clip(-1.45,1.45)
    content = content.clip(-1.55,1.0)
    clean = np.broadcast_to(style[:,None],z.shape).copy()
    clean[:,3:14] += content.reshape(len(s),11,6)*np.exp(.5*style[:,None])
    # Partial phase lead for the downstream recurrent filter.
    clean[:,1:] += .085*np.diff(clean,axis=1)
    logp = np.log(np.clip(1/(.007+var*.09),65,150))
    return np.clip(clean[:,None],-5,5), np.clip(style,-2,2),logp
