# Modified for offline CPU inference. Training and remote encoders removed.
from types import SimpleNamespace
from collections import OrderedDict
import torch
from torch.nn import Module as LightningModule


def get_hidden_size(model):
    return model.width


class BaseClassifier(LightningModule):
    def __init__(
        self, model, num_labels, weights=None, return_features=False, **kwargs
    ):
        super().__init__()
        self.model = model
        self.num_labels = num_labels
        self.return_features = return_features
        # assign all kwargs to self
        {setattr(self, k, v) for k, v in kwargs.items()}
        if weights is None:
            weights = torch.ones(num_labels)
        self.loss = torch.nn.CrossEntropyLoss(weight=weights)
        self.validation_step_outputs = []

        nan_layers = [
            name for name, param in self.named_parameters() if torch.isnan(param).any()
        ]
        if nan_layers:
            raise ValueError(f"Model has NaNs in layers: {nan_layers}")

class Classifier(BaseClassifier):
    def __init__(
        self,
        num_features,
        num_labels,
        activation_fn=torch.nn.ReLU,
        dropout_prob=0.5,
        **kwargs,
    ):
        model = torch.nn.Sequential(
            torch.nn.Linear(num_features, 32),
            activation_fn(),
            torch.nn.Dropout(dropout_prob),
            torch.nn.Linear(32, num_labels),
        )
        super().__init__(model, num_labels, **kwargs)
        self.init_weights()

    def init_weights(self):
        for module in self.model:
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)

    def forward(self, x, output_hidden_states=False):
        if output_hidden_states:
            raise ValueError("Hidden states not supported for this model")
        logits = self.model(x)
        return SimpleNamespace(**dict(logits=logits))


class ImageTabularClassifier(LightningModule):
    def __init__(
        self,
        imaging_model,
        tabular_input_size,
        num_labels,
        weights=None,
        activation_fn=torch.nn.ReLU,
        dropout_prob=0.5,
        **kwargs,
    ):
        super().__init__()
        self.imaging_model = imaging_model
        self.num_labels = num_labels

        imaging_model_hidden_size = get_hidden_size(self.imaging_model)
        combined_input_size = imaging_model_hidden_size + tabular_input_size

        hidden_size = 32
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(combined_input_size, hidden_size),
            activation_fn(),
            torch.nn.Dropout(dropout_prob),
            torch.nn.Linear(hidden_size, num_labels),
        )

        self.model = torch.nn.Sequential(
            OrderedDict(
                [
                    ("imaging_model", self.imaging_model),
                    ("classifier", self.classifier),
                ]
            )
        )
        if weights is None:
            weights = torch.ones(num_labels)
        self.loss = torch.nn.CrossEntropyLoss(weight=weights)
        self.validation_step_outputs = []
        {setattr(self, k, v) for k, v in kwargs.items()}

    def forward(self, image, tabular_data):
        imaging_output = self.imaging_model(image, return_features=True)
        hidden_state = imaging_output.hidden_states

        combined_features = torch.cat((hidden_state, tabular_data), dim=1)
        logits = self.classifier(combined_features)

        return SimpleNamespace(logits=logits, hidden_states=hidden_state)

