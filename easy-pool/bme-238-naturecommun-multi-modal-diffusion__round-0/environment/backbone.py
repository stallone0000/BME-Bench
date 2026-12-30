"""Paired assay operators. The bundled license is in the verification package."""
import numpy as np
import torch as th
from torch import nn
import torch.nn.functional as F


class GaussianDiffusion:
    def __init__(self):
        betas = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.

        In other words, sample from q(x_t | x_0).

        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """

    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps]
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


class CrossAttentionBlock_cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim = 64


        self.q_rna = nn.Linear(1,self.feature_dim,bias=False)
        self.k_rna = nn.Linear(1,self.feature_dim,bias=False)
        self.v_rna = nn.Linear(1,self.feature_dim,bias=False)

        self.q_atac = nn.Linear(1,self.feature_dim,bias=False)
        self.k_atac = nn.Linear(1,self.feature_dim,bias=False)
        self.v_atac = nn.Linear(1,self.feature_dim,bias=False)

        self.trans_rna = nn.Linear(self.feature_dim,1,bias=False)
        self.trans_atac = nn.Linear(self.feature_dim,1,bias=False)

    def _forward(self, video, audio):


        video_old1 = video
        audio_old1 = audio

        video = video.transpose(-1,-2)
        audio = audio.transpose(-1,-2)

        q_rna = self.q_rna(video)
        k_rna = self.k_rna(video)
        v_rna = self.v_rna(video)

        q_atac = self.q_atac(audio)
        k_atac = self.k_atac(audio)
        v_atac = self.v_atac(audio)

        att_rna_atac = F.softmax(th.matmul(q_rna, k_atac.transpose(-1,-2))/th.tensor(self.feature_dim).sqrt().to(device=q_rna.device),dim=-1)
        rna_new = th.matmul(att_rna_atac,v_atac)     # RNA borrow information from ATAC
        att_atac_rna = F.softmax(th.matmul(q_atac, k_rna.transpose(-1,-2))/th.tensor(self.feature_dim).sqrt().to(device=q_atac.device),dim=-1)
        atac_new = th.matmul(att_atac_rna,v_rna)     # ATAC borrow information from RNA

        video_old2 = att_rna_atac
        audio_old2 = att_atac_rna
        video = video + self.trans_rna(rna_new)
        audio = audio + self.trans_atac(atac_new)

        video = video.transpose(-1,-2)
        audio = audio.transpose(-1,-2)
        return video, audio, video_old1, audio_old1, video_old2, audio_old2


class Decoder(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.multimodal = True
        self.encoder_multimodal_joint_layers = False
        self.is_binarized = True
        self.decoder = nn.ModuleDict(heads)
        self.modality_list = list(heads)

    def decode(self, x, size_factor):
        """
        Decodes encoded data.

        Args:
            x (tensor or dict): Encoded data.
            size_factor (tensor or dict): Size factor.

        Returns:
            mu_hat (tensor or dict): Decoded data.

        """
        if not self.multimodal:
            if self.encoder_type == "learnt_autoencoder":
                x = self.decoder(x)
            mu_hat = F.softmax(x, dim=1)
            mu_hat = mu_hat * size_factor  # assume single modality is RNA
        else:
            mu_hat = {}
            for mod in self.modality_list:
                if not self.encoder_multimodal_joint_layers:
                    x_mod = self.decoder[mod](x[mod])
                else:
                    x_mod = self.decoder[mod](x)

                if mod != "atac" or (mod == "atac" and not self.is_binarized):
                    mu_hat_mod = F.softmax(x_mod, dim=1)  # for Poisson counts the parameterization is similar to RNA
                    mu_hat_mod = mu_hat_mod * size_factor[mod]
                else:
                    mu_hat_mod = F.sigmoid(x_mod)
                mu_hat[mod] = mu_hat_mod
        return mu_hat
