"""Fixed localizer-based readout. All predictions are in raw feature space."""
import numpy as np
import sklearn.linear_model as skl
import torch
from torch import nn


class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_prob=0):
        super(GRUModel, self).__init__()

        self.lstm1 = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.ln_lstm1 = nn.LayerNorm(hidden_size*2)

        self.dropout_lstm_1_2 = nn.Dropout(dropout_prob)

        self.lstm2 = nn.GRU(hidden_size*2, hidden_size, batch_first=True, bidirectional=True)
        self.ln_lstm2 = nn.LayerNorm(hidden_size*2)

        self.fc_final = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.BatchNorm1d(hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size*2, output_size),

        )

    def forward(self, x):
        x = torch.unsqueeze(x, 1)

        x, _ = self.lstm1(x)
        x = self.ln_lstm1(x)

        x = self.dropout_lstm_1_2(x)
        x, _ = self.lstm2(x)
        x = self.ln_lstm2(x)

        x = self.fc_final(x)

        return x


def features(train_betas, test_betas, structure, train_clip):
    torch.manual_seed(85)
    torch.set_num_threads(2)
    model = GRUModel(train_betas.shape[1], 96, structure.shape[1]).eval()
    # Calibrate the output projection without iterative training.
    with torch.no_grad():
        hidden = model.fc_final[-1]
        model.fc_final[-1] = nn.Identity()
        x = model(torch.tensor(train_betas, dtype=torch.float32)).numpy()
        fit = skl.Ridge(alpha=0.06).fit(x, structure)
        hidden.weight.copy_(torch.as_tensor(fit.coef_))
        hidden.bias.copy_(torch.as_tensor(fit.intercept_))
        model.fc_final[-1] = hidden
        visual = model(torch.tensor(test_betas, dtype=torch.float32)).numpy()
    num_samples, num_embed, num_dim = train_clip.shape
    best_alphas = np.full(num_embed, 6.)
    pred_clip_nozscore = np.zeros((len(test_betas), num_embed, num_dim))
    for i in range(num_embed):
        reg = skl.Ridge(alpha=best_alphas[i], max_iter=50000, fit_intercept=True)
        reg.fit(train_betas, train_clip[:,i])
        pred_test_clips = reg.predict(test_betas)
        pred_clip_nozscore[:, i] = pred_test_clips
    return visual.astype(float), pred_clip_nozscore
