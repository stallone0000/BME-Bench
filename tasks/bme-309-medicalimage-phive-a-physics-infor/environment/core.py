"""Fixed CPU spectral decoder and moment reduction."""
import math
import numpy as np
import torch
from scipy.interpolate import CubicSpline

N = 512
DWELL = 0.00036
MHZ = 298.08
TIME = np.arange(N) * DWELL
NAMES = ('tCr', 'tNAA', 'Glx', 'tCho', 'mIns', 'Tau', 'GSH')
SCALE = np.array([1., 1.7, 1.55, .29, 1.14, .38, .31])

def ppm2p(trnfreq,t_step, r, len):
    r = 4.7 - r
    return int(((trnfreq * r) / (1 / (t_step * len))) + len / 2)
def wighted_var(x, w, **kwargs):
    w_mean = (np.average(x, 0, weights=w,**kwargs))
    w_var = np.average((x - w_mean) ** 2, 0, weights=w,**kwargs)
    return w_var

P1, P2 = [ppm2p(MHZ, DWELL, ppm, N) for ppm in (3.88, 1.8)]
L = P2 - P1

# Effective proton groups, relative integrated response per concentration.
LINES = (
    [(3.027,1), (3.918,.51)],
    [(2.009,1), (2.49,.095), (2.67,.089), (2.047,.08)],
    [(2.33,.26), (2.356,.39), (2.383,.24), (2.116,.18), (2.14,.14),
     (2.446,.18), (3.745,.16), (3.766,.15)],
    [(3.208,2.27), (3.223,.73), (3.68,.17)],
    [(3.519,.38), (3.542,.32), (3.61,.29), (3.638,.33), (3.268,.21)],
    [(3.247,.29), (3.27,.56), (3.294,.29), (3.402,.3), (3.425,.6), (3.448,.3)],
    [(2.922,.32), (2.951,.28), (2.55,.18), (2.533,.24), (3.774,.32), (3.792,.28)],
    [(1.72,1.4), (2.052,1), (2.276,.89), (2.987,.84), (3.207,.53), (3.81,.76)]
)


def basis():
    return np.column_stack([
        sum(a * np.exp((2j*np.pi*MHZ*(4.7-ppm) - decay)*TIME) for ppm, a in lines)
        for lines, decay in zip(LINES, [9, 8, 13, 9, 12, 10, 14, 179])
    ])


def spline_matrix(length):
    dx = L / (length-2)
    t = np.linspace(0, L + dx, length)
    spline = CubicSpline(t, np.eye(length), bc_type='natural')
    return spline(np.linspace(dx, dx + L-1, L))


class Decoder:
    def __init__(self, k):
        self.param = self
        self.parameters = dict(spline=True, numofsplines=k, domain='freq',
                               zero_fill=[False], fbound=[True, 1.8, 3.88])
        self.numOfSig, self.numOfMM = 7, 1
        self.MM, self.MM_type, self.in_shape = True, 'single', 'real'
        self.trnfreq, self.t_step, self.truncSigLen = MHZ, DWELL, N
        self.t = torch.from_numpy(TIME[:, None])
        b = torch.from_numpy(basis())
        self.basis, self.mm = b[:, :7], b[:, 7]
        self.design = torch.from_numpy(spline_matrix(k))

    def bspline(self, coeff, cond):
        return coeff @ self.design.T

    def components(self, z):
        f, d, p = z[:, -3:].T
        enc = np.column_stack((z[:, :8], f, p, d, z[:, 8:20], f, d, p))
        values = self.model_decoder(torch.from_numpy(enc), None)
        met = self.inputSig(values[4])[:, 0]
        mm = self.inputSig(values[3])[:, 0]
        return met.numpy(), mm.numpy(), values[7].numpy()

    def model_decoder(self,enc,cond):
        """
        Decode the encoder output to reconstruct the spectral signal.

        This method:
        - Extracts model parameters from encoder output
        - Reconstructs metabolite signals
        - Adds macromolecular contributions
        - Adds B-spline baseline if enabled

        Args:
            enc: Encoder output
            cond: Conditional parameter for B-spline

        Returns:
            tuple: Reconstructed signal components
        """
        fr, damp,ph,ample_met,ample_MM,mm_f,mm_damp, mm_phase, spline_coeff = self.get_model_parameters(enc)
        dec = self.lc_met(fr, damp,ph,ample_met,ample_MM,mm_f,mm_damp, mm_phase)
        mm_rec = torch.Tensor(0)
        b_spline_rec = 0
        if self.param.parameters['spline']:
            b_spline_rec_im = 0
            if self.param.in_shape == 'real':
                b_spline_rec = self.bspline(spline_coeff[:, 0:self.param.parameters['numofsplines']], cond)
        if self.param.MM:
            mm_rec,mm_rec_param = self.lc_mm(fr, damp, ph, ample_met, ample_MM, mm_f, mm_damp, mm_phase)

        return fr, damp, ph, mm_rec+mm_rec_param, dec, ample_met, mm_phase,b_spline_rec,spline_coeff,b_spline_rec_im

    def get_model_parameters(self,enc):
        """
        Extract model parameters from encoder output.

        Args:
            enc: Encoder output tensor

        Returns:
            tuple: Extracted parameters (fr, damp, ph, ample_met, ample_MM, mm_f, mm_damp, mm_phase, spline_coeff)
        """
        fr = torch.unsqueeze(enc[:, -3],1)
        damp = torch.unsqueeze(enc[:, -2],1)
        ph = torch.unsqueeze(enc[:, - 1],1)
        ample_met =(enc[:, 0:(self.param.numOfSig)])

        ample_MM = (enc[:, (self.param.numOfSig):(self.param.numOfSig)+self.param.numOfMM])
        mm_f = enc[:, (self.param.numOfSig)+self.param.numOfMM:(self.param.numOfSig)+self.param.numOfMM*2]
        mm_phase = enc[:, (self.param.numOfSig)+self.param.numOfMM*2:(self.param.numOfSig)+self.param.numOfMM*3]
        mm_damp = enc[:, (self.param.numOfSig)+self.param.numOfMM*3:(self.param.numOfSig)+self.param.numOfMM*4]
        spline_coeff = 0
        if self.param.parameters['spline']:
            spline_coeff = enc[:,
                      (self.param.numOfSig) + self.param.numOfMM * 4:self.param.parameters['numofsplines']+(self.param.numOfSig) + self.param.numOfMM * 4]
        return fr, damp,ph,ample_met,ample_MM,mm_f,mm_damp, mm_phase,spline_coeff
    def lc_met(self,fr, damp,ph,ample_met,ample_MM,mm_f,mm_damp, mm_phase):
        """
        Linear combination of metabolite signals.

        Args:
            fr: Frequency shift
            damp: Damping factor
            ph: Phase
            ample_met: Metabolite amplitudes
            ample_MM: Macromolecular amplitudes (unused in this method)
            mm_f: Macromolecular frequencies (unused in this method)
            mm_damp: Macromolecular damping (unused in this method)
            mm_phase: Macromolecular phase (unused in this method)

        Returns:
            torch.Tensor: Metabolite signal
        """
        sSignal = torch.matmul(ample_met[:, 0:(self.param.numOfSig)] + 0 * 1j, self.basis.T)
        dec = torch.multiply(sSignal, torch.exp(-2 * math.pi * (fr) * self.t.T * 1j))
        dec = torch.multiply(dec, torch.exp((-1 * damp) * self.t.T))
        dec = (dec * torch.exp(ph * 1j))
        return dec
    def lc_mm(self,f, damp,phase,ample_met, ample_MM,mm_f,mm_damp, mm_phase):
        mm_rec_param = 0
        mm_rec = 0
        if (self.param.MM == True):
            if self.param.MM_type == 'single' or self.param.MM_type == 'single_param':
                mm_enc = (ample_MM)
                mm_rec = (mm_enc[:]) * self.mm
                mm_rec = torch.multiply(mm_rec, torch.exp(-2 * math.pi * (mm_f) * self.t.T * 1j))
                mm_rec = torch.multiply(mm_rec, torch.exp((-1 * mm_damp) * self.t.T))
                mm_rec = mm_rec * torch.exp(mm_phase * 1j)
        return mm_rec, mm_rec_param
    def inputSig(self,x,p1=None,p2=None):
        """
        Prepare input signal for the neural network.

        This method handles:
        - Zero-filling if specified
        - FFT transformation for frequency domain processing
        - Frequency range selection
        - Complex/real data formatting

        Args:
            x: Input spectral data
            p1: Start frequency index (optional)
            p2: End frequency index (optional)

        Returns:
            torch.Tensor: Formatted input signal for the neural network
        """
        if self.parameters['domain'] == 'freq':
            x = torch.fft.fftshift(torch.fft.fft(x, dim=1), dim=1)
            if p1==None and p2==None:
                p1 = int(ppm2p(self.trnfreq,self.t_step,self.parameters['fbound'][2], (self.truncSigLen)))
                p2 = int(ppm2p(self.trnfreq,self.t_step,self.parameters['fbound'][1], (self.truncSigLen)))
            x = x[:, p1:p2]

            if self.in_shape == 'real':
                return torch.unsqueeze(x.real, 1)


def process_ens(mean, logvar, weights):
    ampl = np.average(mean, 0, weights=weights)
    var = np.exp(logvar)
    aleatoric_unc = np.average(var, 0, weights=weights)
    epistemic_unc = wighted_var(mean, weights)
    return ampl, np.sqrt(aleatoric_unc + epistemic_unc)
