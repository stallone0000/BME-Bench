import os
import torch
from torch.utils.data import Dataset


class DictDataset(Dataset):
    def __init__(self, path: str):
        self.data_dict = torch.load(path, map_location="cpu", weights_only=False)
        self.keys = list(self.data_dict.keys())

    def __len__(self):
        return len(self.data_dict)

    def __getitem__(self, idx):
        key = self.keys[idx]
        latent_dict = self.data_dict[key]
        return latent_dict["data"], latent_dict["label"]


class VAE_ECG_Latent_Dataset(Dataset):
    def __init__(self, path: str):
        self.path = path
        self.file_list = sorted(os.listdir(path))

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        latent_file = self.file_list[index]
        latent_dict = torch.load(os.path.join(self.path, latent_file), map_location="cpu", weights_only=False)
        return latent_dict["data"], latent_dict["label"]
