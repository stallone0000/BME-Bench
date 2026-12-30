from torch import nn
import torch


class seqProj(nn.Module):
    def __init__(
        self,
        output_name,
        hidden_size,
        num_classes: int = 5,
        token_len: int = 1,
        softmax: bool = False,
    ) -> None:
        super().__init__()
        self.token_len = token_len
        self.num_classes = num_classes
        self.fc = nn.Linear(hidden_size, self.num_classes * self.token_len)
        self.softmax = softmax
        self.output_name = output_name

    def forward(self, x, **kwargs):
        x = x[:, 1:, :]
        x = self.fc(x)
        if self.token_len != 1:
            x = x.reshape(x.shape[0], -1, self.num_classes)
        if self.num_classes == 1 and self.softmax:
            return {self.output_name: torch.sigmoid(x).squeeze(-1)}
        elif self.num_classes == 1:
            return {self.output_name: x.squeeze(-1)}
        elif self.softmax:
            return {self.output_name: torch.softmax(x, dim=-1)}
        else:
            return {self.output_name: x}


