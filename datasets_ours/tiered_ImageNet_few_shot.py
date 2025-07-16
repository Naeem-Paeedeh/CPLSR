# This code is modified from https://github.com/facebookresearch/low-shot-shrink-hallucinate

# import configs
import sys
import torch
from PIL import Image
import numpy as np
import pandas as pd
from datasets_ours.shared import TransformLoader, EpisodicBatchSampler, DataManager, Identity, construct_subset
from abc import abstractmethod
from torchvision.datasets import ImageFolder
from configs.configs import Configuration
from new_types import AugmentationType
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


class SetDataset:
    def __init__(self, configs: Configuration, batch_size, transform, split=None):
        self.d = ImageFolder(configs.tiered_ImageNet_path, transform=transform)
        self.split = split
        if split is not None:
            print("Using Split: ", split)
            self.d = construct_subset(self.d, split)
        self.cl_list = range(len(self.d.classes))

        self.sub_dataloader = []
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,
                                      pin_memory=False)
        for cl in self.cl_list:
            ind = np.where(np.array(self.d.targets) == cl)[0].tolist()
            sub_dataset = torch.utils.data.Subset(self.d, ind)
            self.sub_dataloader.append(torch.utils.data.DataLoader(
                sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        return next(iter(self.sub_dataloader[i]))

    def __len__(self):
        return len(self.sub_dataloader)


class SetDataManager(DataManager):
    def __init__(self, configs: Configuration, image_size, n_way=5, n_support=5, n_query=16, n_eposide=100, split=None):
        super(SetDataManager, self).__init__()
        self.configs = configs
        self.image_size = image_size
        self.n_way = n_way
        self.batch_size = n_support + n_query
        self.n_eposide = n_eposide

        self.trans_loader = TransformLoader(image_size)
        self.split = split

    # parameters that would change on train/val set
    def get_data_loader(self, aug: AugmentationType, num_workers=12):
        transform = self.trans_loader.get_composed_transform(aug)
        dataset = SetDataset(configs=self.configs, batch_size=self.batch_size, transform=transform, split=self.split)
        sampler = EpisodicBatchSampler(
            len(dataset), self.n_way, self.n_eposide)
        data_loader_params = dict(
            batch_sampler=sampler, num_workers=num_workers, pin_memory=True)
        data_loader = torch.utils.data.DataLoader(
            dataset, **data_loader_params)
        return data_loader


if __name__ == '__main__':
    pass
