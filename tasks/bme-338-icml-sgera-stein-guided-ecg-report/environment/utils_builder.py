import torch
import torch.nn as nn
import torch.nn.functional as F


class PairKernel(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_type = 'rbf'
        self.adaptive_bandwidth = True
        self.min_bandwidth = 0.1
        self.max_bandwidth = 10.0
        self.bandwidth_factor = 1.0
        self.register_buffer('bandwidth', torch.tensor(1.0))
        self.chunk_size = 256

    def update_bandwidth(self, x, y):
        with torch.no_grad():
            sample_size = x.size(0)
            x_sample = x[:sample_size]
            y_sample = y[:sample_size]

            diff = x_sample.unsqueeze(1) - y_sample.unsqueeze(0)
            dist_sq = torch.sum(diff ** 2, dim=-1)

            bandwidth_sq = torch.median(dist_sq.view(-1))
            bandwidth = torch.sqrt(bandwidth_sq / 2.0) * self.bandwidth_factor

            self.bandwidth = torch.clamp(
                bandwidth,
                min=self.min_bandwidth,
                max=self.max_bandwidth
            )

    def rbf_kernel(self, x, y):
        if self.training:
            self.update_bandwidth(x,y)

        batch_size = x.size(0)
        kernel_matrix = torch.zeros(batch_size, y.size(0), device=x.device)

        for i in range(0, batch_size, self.chunk_size):
            end_i = min(i + self.chunk_size, batch_size)
            chunk_x = x[i:end_i]

            for j in range(0, y.size(0), self.chunk_size):
                end_j = min(j+self.chunk_size, batch_size)
                chunk_y = y[j:end_j]

                diff = chunk_x.unsqueeze(1) - chunk_y.unsqueeze(0)
                dist_sq = torch.sum(diff ** 2, dim=-1)

                if self.bandwidth is None:
                    bandwidth_sq = torch.median(dist_sq.view(-1))
                    bandwidth = torch.sqrt(bandwidth_sq / 2.0) * self.bandwidth_factor
                    self.bandwidth = torch.clamp(bandwidth, self.min_bandwidth, self.max_bandwidth)

                kernel_matrix[i:end_i, j:end_j] = -dist_sq / ( 2 * self.bandwidth ** 2)

        return kernel_matrix

    def score_kernel(self, x, score_x, y, score_y):
        """
        Args:
            x: [B, D]
            score_x: [B, D]
            y: [B, D]
            score_y: [B, D]
        Returns:
            kernel_matrix: [B, B]
        """
        if self.training:
            self.update_bandwidth(x, y)

        diff = x.unsqueeze(1) - y.unsqueeze(0)
        dist_sq = torch.sum(diff ** 2, dim=-1)
        kernel_mat = torch.exp(-dist_sq / (2 * self.bandwidth ** 2))

        term1 = kernel_mat.unsqueeze(-1) * score_x.unsqueeze(1)
        term1 = torch.sum(term1 * score_y.unsqueeze(0), dim=-1)

        term2 = torch.sum(diff * score_y.unsqueeze(0), dim=-1)
        term2 = term2 * kernel_mat / (self.bandwidth ** 2)

        term3 = torch.sum(diff ** 2, dim=-1) * kernel_mat / (self.bandwidth ** 4)
        term3 = term3 - kernel_mat * x.size(-1) / (self.bandwidth ** 2)

        return (term1 + term2 + term3)


class Alignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = PairKernel()

    def compare(self, K1, K2, eps=1e-8):

        K1 = K1.clone()
        K2 = K2.clone()
        K1.fill_diagonal_(0)
        K2.fill_diagonal_(0)
        num = (K1 * K2).sum()
        denom = torch.sqrt((K1 * K1).sum() * (K2 * K2).sum() + eps)

        return 1 - (num / denom) ** 2

    def distribution(self, ecg_z, ecg_score, text_z, text_score):
        gram_ecg = self.kernel.score_kernel(ecg_z, ecg_score, ecg_z, ecg_score)
        gram_text = self.kernel.score_kernel(text_z, text_score, text_z, text_score)
        gram_cross = self.kernel.score_kernel(ecg_z, ecg_score, text_z, text_score)

        alignment_loss =  self.compare(gram_ecg, gram_text)
        cross_loss = self.compare(gram_ecg, gram_cross) \
            + self.compare(gram_text, gram_cross)

        return (alignment_loss + cross_loss)

    def evaluate(self, x, y):
        # Paired rows in physical z units
        logits = self.kernel.rbf_kernel(x, y) / 0.045
        labels = torch.arange(len(x))
        ce = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        a, b = [F.normalize(F.pad(u, (0, 1), value=2.0), dim=1) for u in (x, y)]
        return logits, ce, self.distribution(a, -a, b, -b)


# Editable projection layer
class Projector(Alignment):
    def forward(self, beats, reports):
        raise NotImplementedError("Implement both projections")
