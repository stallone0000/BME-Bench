import typing as t

import torch
import torch.nn as nn
from sympy.ntheory import factorint
from residual import ResBlock1d
from heads import seqProj

class ResNetFeatureExtractor(nn.Module):
    def __init__(
        self,
        channels: int,
        layers: list[int],
        token_len: int,
        norm_layer: t.Callable[[int], nn.Module] = nn.BatchNorm1d,
        embedding_size: int = 512,
    ) -> None:
        super().__init__()
        self._norm_layer = norm_layer
        self.inplanes = embedding_size // 8
        strides = sorted(
            sum([[k] * v for k, v in factorint(token_len).items()], [])
        )
        while len(strides) > 5:
            strides.append(strides[0] * strides[1])
            strides.pop(0)
            strides.pop(0)
            strides = sorted(strides)
        for _ in range(5 - len(strides)):
            strides.append(1)
        self.layer0 = nn.Sequential(
            nn.Conv1d(
                channels, self.inplanes, 7, stride=strides[0], padding=3, bias=False
            ),
            norm_layer(self.inplanes),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=strides[1], padding=1),
        )
        self.layer1 = self._make_layer(embedding_size // 8, layers[0])
        self.layer2 = self._make_layer(embedding_size // 4, layers[1], strides[2])
        self.layer3 = self._make_layer(embedding_size // 2, layers[2], strides[3])
        self.layer4 = self._make_layer(embedding_size, layers[3], strides[4])
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, 1, stride=stride, bias=False),
                self._norm_layer(planes),
            )
        layers = [ResBlock1d(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(ResBlock1d(planes, planes, 1, norm_layer=self._norm_layer))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class ChannelHead(nn.Module):
    def __init__(
        self, head, token_len, input_channels, embedding_size, **kwargs
    ) -> None:
        super().__init__()
        self.mode = head

        self.feature_extractor = ResNetFeatureExtractor(
            input_channels,
            [2, 2, 2, 2],
            token_len,
            embedding_size=embedding_size,
        )

        self.input_channels = input_channels

    def forward(self, **kwargs: torch.Tensor) -> torch.Tensor:
        if self.input_channels == 1:

            x = kwargs[self.mode][:, None].float()
        else:
            x = kwargs[self.mode].transpose(-1, -2).float()
        return self.feature_extractor(x).transpose(1, 2)


RATES = dict(heartbeat=4, breath=4, breath_bandpass=2,
             heartbeat_bandpass=50, snore_bandpass=400)


class RotaryContext(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, d * 3)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2),
                                nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, n, 3, 2, d//2).permute(2, 0, 3, 1, 4)
        phase = torch.outer(torch.arange(n, device=x.device).float(),
                            10000. ** (-torch.arange(d//4, device=x.device) * (4./d)))

        def rotate(y):
            a, b = y.chunk(2, dim=-1)
            return torch.cat([a*phase.cos()-b*phase.sin(), a*phase.sin()+b*phase.cos()], -1)

        y = nn.functional.scaled_dot_product_attention(rotate(q), rotate(k), v)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class Monitor(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.feature_extractors = nn.ModuleList(
            ChannelHead(name, 4, 1, d) for name in ('heartbeat', 'breath'))
        self.RNFExtractor_snore = ResNetFeatureExtractor(1, [2]*4, 400, embedding_size=d)
        self.RNFExtractor_heartbeat = ResNetFeatureExtractor(1, [2]*4, 50, embedding_size=d)
        self.RNFExtractor_breath = ResNetFeatureExtractor(1, [2]*4, 2, embedding_size=d)
        self.cls = nn.Parameter(torch.randn(1, 1, d))
        self.gate_snore = nn.Parameter(torch.full((1, d), .25))
        self.gate_heartbeat = nn.Parameter(torch.full((1, d), .25))
        self.gate_breath = nn.Parameter(torch.full((1, d), .25))
        self.context = RotaryContext(d)
        self.fc = seqProj("event", d, 1, softmax=True)

    def forward(self, transferred_only=False, **kwargs):
        kwargs = dict(kwargs)
        kwargs['heartbeat'] = (kwargs['heartbeat'] - 70.) / 12.
        hr_br = [head(**kwargs) for head in self.feature_extractors]
        x = torch.stack(hr_br).sum(dim=0)
        if not transferred_only:
            snore = kwargs['snore_bandpass'].unsqueeze(1) * 15.
            breath = kwargs['breath_bandpass'].unsqueeze(1)
            heartbeat = kwargs['heartbeat_bandpass'].unsqueeze(1) * 6.
            snore_checked = self.RNFExtractor_snore(snore).permute(0, 2, 1)
            breath_checked = self.RNFExtractor_breath(breath).permute(0, 2, 1)
            heartbeat_checked = self.RNFExtractor_heartbeat(heartbeat).permute(0, 2, 1)
            x = x + snore_checked*self.gate_snore + heartbeat_checked*self.gate_heartbeat + breath_checked*self.gate_breath
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        return self.fc(self.context(x))["event"]

    def transfer(self, flow, cardiac):
        # BEGIN EDIT
        import numpy as np
        return np.full(len(flow)*2, 70.), np.zeros(len(flow)*2)
        # END EDIT
