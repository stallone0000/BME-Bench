import torch.nn as nn
import torch
import math
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """
    Base lora class
    """

    def __init__(
            self,
            r,
            lora_alpha,
    ):
        super().__init__()
        self.r = r
        self.lora_alpha = lora_alpha
        self.merged = False

    def reset_parameters(self):
        raise NotImplementedError

    def train(self, mode: bool = True):
        raise NotImplementedError

    def eval(self):
        raise NotImplementedError


class LoRALinear(LoRALayer):
    def __init__(self, r, lora_alpha, linear_layer):
        """
        LoRA class for nn.Linear class
        :param r: low rank dimension
        :param lora_alpha: scaling factor
        :param linear_layer: target nn.Linear layer for applying Lora
        """
        super().__init__(r, lora_alpha)
        self.linear = linear_layer

        in_features = self.linear.in_features
        out_features = self.linear.out_features

        self.lora_A = nn.Parameter(self.linear.weight.new_zeros((r, in_features)))
        self.lora_B = nn.Parameter(self.linear.weight.new_zeros((out_features, r)))

        self.scaling = self.lora_alpha / self.r
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def get_task_weights(self):
        return (self.lora_B @ self.lora_A).transpose(0, 1) * self.scaling

    def train(self, mode: bool = True):
        return nn.Module.train(self, mode)

    def eval(self):
        return self.train(False)

    def forward(self, x):
        result = F.linear(
            input=x,
            weight=(self.lora_B @ self.lora_A) * self.scaling, bias=self.linear.bias
        )
        return result


class MLoraLinear(LoRALayer):
    def __init__(self, r, lora_alpha, linear_layer, num_E=3):
        """
        Gated linear bank
        """
        super().__init__(r, lora_alpha)
        self.linear = linear_layer

        self.num_E = num_E

        self.experts = []
        self.gates = []

        for _ in range(self.num_E):
            self.experts.append(LoRALinear(r, lora_alpha, linear_layer))

            self.gates.append(nn.Sequential(
                nn.Linear(self.linear.in_features, self.linear.out_features),
                nn.LayerNorm(self.linear.out_features),
                nn.Dropout(0.1),
                nn.Sigmoid()
            ))
        self.experts = nn.ModuleList(self.experts)
        self.gates = nn.ModuleList(self.gates)

    def get_query(self, x):
        self.query = x

    def self_gate(self, x):
        return x * torch.sigmoid(x)

    def get_task_weights(self):
        return [self.experts[i].get_task_weights() for i in range(self.num_E)]

    def train(self, mode: bool = True):
        return nn.Module.train(self, mode)

    def eval(self):
        return self.train(False)

    def forward(self, x):
        results = self.linear(x)
        results += torch.mul(2 * self.gates[0](self.query), self.experts[0](x))
        for i in range(1, self.num_E):
            results += torch.mul(2 * self.gates[i](self.query), self.experts[i](x))
        return results


    def recover(self, observation, sensitivity, position):
        """Reconstruct the three pulsatile optical traces. See CONTRACT.md."""

        import numpy as np
        from scipy.ndimage import gaussian_filter1d as blur, median_filter
        from scipy.signal import butter,sosfiltfilt,hilbert
        # Orthogonal contrasts suppress achromatic motion.
        Q=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
        A=np.column_stack([np.ones(25),position])
        X=np.zeros((25,2,8))
        X[:,0,:3]=X[:,1,3:6]=A
        X[:,:,6]=sensitivity[:,0,None]*Q[:,0]
        X[:,:,7]=(2*sensitivity[:,1,None]*Q[:,1]+sensitivity[:,2,None]*Q[:,2])
        X=X.reshape(50,8)
        Y=(observation@Q.T).transpose(1,0,2).reshape(-1,50)
        w=np.ones_like(Y)
        for it in range(9):
            M=X.T@(w[:,:,None]*X)
            fit=np.linalg.solve(M,(X.T@(w*Y)[:,:,None]))[:,:,0]
            err=(Y-fit@X.T).reshape(-1,25,2)
            power=(err**2).mean(2)
            var=np.maximum(np.median(power,axis=0)/.693,1e-9)
            factor=blur(power/var,1.8,axis=0)
            weight=(np.median(var)/var)/(1+factor/5)**1.5
            w=weight.repeat(2,axis=1)
        red,blue=fit[:,-2:].T
        confidence=np.minimum(1,weight.sum(1)/12)
        t=np.arange(len(blue))
        good=confidence>.28
        def fill(x):
            return np.interp(t,t[good],x[good])
        def band(x,lo,hi):
            return sosfiltfilt(butter(3,[lo,hi],fs=30,btype='bandpass',output='sos'),x)
        blue=fill(blue)
        red=fill(red)
        ratio=blur(red*blue*confidence,26)/np.maximum(blur(blue**2*confidence,26),1e-12)
        ratio=ratio.clip(.45,1.5)
        pulse=(blue+.25*ratio*red)/(1+.25*ratio**2)
        # Local frequency from overlapping spectra. Demodulate three harmonics.
        frames=np.arange(0,len(t),12)
        padded=np.pad(pulse,90,mode='reflect')
        spec=abs(np.fft.rfft(np.stack([padded[i:i+180] for i in frames])*np.hanning(180),2048))
        f=np.fft.rfftfreq(2048,1/30)
        carrier=f[(spec*((f>.72)&(f<2.8))).argmax(1)]
        phase=np.cumsum(np.interp(t,frames,median_filter(carrier,3)))*2*np.pi/30
        result=np.zeros(len(t))
        for k in (1,2,3):
            osc=np.exp(1j*k*phase)
            amp=blur(pulse*osc.conj()*confidence,13)/np.maximum(blur(confidence,13),1e-6)
            result+=2*(amp*osc).real
        return np.stack([ratio*result,2*result,result]).clip(-.08,.08)
