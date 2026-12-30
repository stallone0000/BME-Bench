import torch
from torch.nn import functional as F

from models.lstm_based import LSTMBasedModel


class ReplayEncoder(LSTMBasedModel):
    def responses(self, decoder, critic, demo, x, y, domain):
        """Return four per-stay response matrices in contract order."""
        with torch.enable_grad():
            series = x.detach().requires_grad_(True)
            hidden, _ = self.ts_encoder(series)
            context = self.demo_encoder(demo)
            fused = torch.cat(
                (context[:, None, :].expand(-1, x.shape[1], -1),
                 self.leaky_relu(hidden)), dim=-1
            )

            with torch.no_grad():
                forecast_error = decoder(fused[:, :-1]) - x[:, 1:]
                forecast = torch.cat([
                    forecast_error[:, start:stop].mean(dim=1)
                    * (2.0 / x.shape[-1])
                    for start, stop in ((0, 8), (8, 16), (16, 23))
                ], dim=-1)

            predictor_features = self.predictor[:-1](fused[:, (11, 23)])
            logits = self.predictor[-1](predictor_features)
            with torch.no_grad():
                logit_gradient = logits.sigmoid() - y[:, None, None]
                mortality = torch.cat(
                    (logit_gradient * predictor_features, logit_gradient), dim=-1
                ).flatten(1)

            joint = torch.cat((fused[:, -1], critic.pred_embedder(logits[:, -1])), dim=-1)
            first_linear = critic.predictor[0]
            # The derivative with respect to a shared bias is the sum of the
            # per-stay derivatives with respect to these preactivations.
            preactivation = first_linear(joint)
            critic_logits = critic.predictor[1:](preactivation)
            loss = F.cross_entropy(critic_logits, domain, reduction="sum")
            series_gradient, domain_gradient = torch.autograd.grad(
                loss, (series, preactivation)
            )
            calibration = -series_gradient.reshape(x.shape[0], 3, 8, -1).sum(dim=2)

        return tuple(response.detach().numpy() for response in (
            forecast, mortality, calibration.flatten(1), domain_gradient
        ))
