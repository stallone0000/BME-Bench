# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT
from pathlib import Path

import timm
import torch
from torch import nn
import torch.nn.functional as F


class Normalization:
    def __init__(self, order: int = 1, channel_dim: int = -1, **kwargs):
        self.order = order
        self.channel_dim = channel_dim

    def __call__(self, batch: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor | dict[str, torch.Tensor]:
        if type(batch) == dict:
            features = batch["features"]
        else:
            features = batch

        features = features / torch.linalg.norm(features, ord=self.order, dim=self.channel_dim, keepdim=True)
        features.nan_to_num_()

        if type(batch) == dict:
            batch["features"] = features
        else:
            batch = features

        return batch



class DatasetSuperpixelImage:
    def __init__(self, cube, mask):
        self.config = {"input/resize_shape": (224, 224)}
        self.sample = {"features": Normalization()(cube), "spxs": mask}

    def __getitem__(self, index):
        sample_img = self.sample
        features = []
        spxs_sizes = []
        spxs_indices_rows = []
        spxs_indices_cols = []
        for spx_id in [True]:
            img_spx_mask = sample_img["spxs"] == spx_id

            # Extract superpixel in image
            spx_indices_rows, spx_indices_cols = torch.nonzero(img_spx_mask, as_tuple=True)
            assert spx_indices_rows.shape[0] == spx_indices_cols.shape[0], (
                "row and col index must be available for pixels"
            )
            spxs_sizes.append(spx_indices_rows.shape[0])

            spxs_indices_rows.append(spx_indices_rows)
            spxs_indices_cols.append(spx_indices_cols)
            min_row, max_row = spx_indices_rows.min(), spx_indices_rows.max()
            min_col, max_col = spx_indices_cols.min(), spx_indices_cols.max()

            # Calculate resized feature vector
            x_image = sample_img["features"][min_row : max_row + 1, min_col : max_col + 1, :].clone()
            spx_mask = img_spx_mask[min_row : max_row + 1, min_col : max_col + 1]
            x_image[~spx_mask, :] = 0
            x_image = x_image.permute(2, 0, 1).unsqueeze(dim=0)
            x_image = F.interpolate(
                x_image.float(), size=self.config["input/resize_shape"], mode="bilinear", align_corners=False
            ).squeeze(dim=0)

            features.append(x_image)
        return torch.stack(features).permute(0, 2, 3, 1)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        m = self.model
        x = m.maxpool(m.act1(m.bn1(m.conv1(x))))
        features = []
        for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
            x = layer(x)
            features.append(x)
        return features


class UNetClassification(nn.Module):
    def __init__(self):
        super().__init__()
        model = timm.create_model("resnest14d", pretrained=False, in_chans=100, num_classes=2)
        with Path(__file__).with_name("frozen.bin").open("rb") as f:
            for tensor in model.state_dict().values():
                data = bytearray(f.read(tensor.numel() * tensor.element_size()))
                tensor.copy_(torch.frombuffer(data, dtype=tensor.dtype).reshape_as(tensor))
            assert f.read() == b""
        self.encoder = Encoder(model)
        self.classification_head = nn.Sequential(model.global_pool, model.fc)

    def forward(self, x):
        features = self.encoder(x)
        labels = self.classification_head(features[-1])
        return features, labels


class ModelSuperpixelClassification(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel_preprocessing = nn.Identity()
        self.architecture = UNetClassification()

    def forward(self, x: torch.Tensor):
        x = self.channel_preprocessing(x)
        x = self.architecture(x)
        return x


class ImageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ModelSuperpixelClassification()

    def forward(self, batch: dict[str, torch.Tensor]):
        x = batch["features"].permute(0, 3, 1, 2)
        return self.model(x)
