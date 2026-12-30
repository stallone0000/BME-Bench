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
        from scipy.signal import butter,sosfiltfilt
        A=np.column_stack([np.ones(25),position])
        g=sensitivity-A@np.linalg.lstsq(A,sensitivity,rcond=None)[0]
        y=np.einsum('rc,rtc->ct',g,observation)/(g*g).sum(0)[:,None]
        return sosfiltfilt(butter(3,[.65,5.5],fs=30,btype='bandpass',output='sos'),y).clip(-.08,.08)
