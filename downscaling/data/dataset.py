import torch
from torch.utils.data import Dataset


class PrecipitationDataset(Dataset):

    def __init__(self, high_res_patches, low_res_patches):
        self.high_res = torch.FloatTensor(high_res_patches).unsqueeze(1)
        self.low_res = torch.FloatTensor(low_res_patches).unsqueeze(1)

    def __len__(self):
        return len(self.high_res)

    def __getitem__(self, idx):
        return self.low_res[idx], self.high_res[idx]
