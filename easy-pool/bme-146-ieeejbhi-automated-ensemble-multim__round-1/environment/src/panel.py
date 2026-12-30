# Modified for in-memory tensor batches and fixed acquisition filters.
from types import SimpleNamespace
import torch
from src.models import Classifier, ImageTabularClassifier


class Camera(torch.nn.Module):
    def __init__(self, filters, offsets):
        super().__init__()
        self.width = len(filters)
        self.register_buffer("filters", filters)
        self.register_buffer("offsets", offsets)

    def forward(self, image, return_features=True):
        values = image.flatten(1) @ self.filters.T + self.offsets
        return SimpleNamespace(hidden_states=values.relu())


def late_fusion_predict_prob(val_prob_df_img, val_prob_df_tab):
    val_prob_df = (val_prob_df_img + val_prob_df_tab) / 2

    return val_prob_df


class Panel(torch.nn.Module):
    def __init__(self, fixed, adapted):
        super().__init__()
        self.fixed = fixed
        self.chart = Classifier(27, 6)
        self.photo = Classifier(fixed.width, 6)
        self.early = Classifier(27 + fixed.width, 6)
        self.joint = ImageTabularClassifier(adapted, 27, 6)
        self.double().eval().requires_grad_(False)

    def forward(self, image, chart):
        z = self.fixed(image).hidden_states
        a = self.chart(chart).logits
        b = self.photo(z).logits
        c = self.early(torch.cat((chart, z), 1)).logits
        d = self.joint(image, chart).logits
        return torch.stack((a, b, c, d), 0)

    def predict(self, image, chart):
        a, b, c, d = self(image, chart).softmax(-1)
        return torch.stack((a, b, c, d, late_fusion_predict_prob(a, b)), 0)
