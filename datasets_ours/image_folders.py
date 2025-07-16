# This code is modified from https://github.com/facebookresearch/low-shot-shrink-hallucinate

import torch
import numpy as np
from datasets_ours.shared import TransformLoader, EpisodicBatchSampler, DataManager, Identity, construct_subset, TarImageFolder
from torchvision.datasets import ImageFolder
import os
from new_types import AugmentationType
from configs.configs import Configuration

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


class SetDataset:
    def __init__(self, configs: Configuration, batch_size, transform, sub_directory: str = 'train', split: str = None):
        """
            Split the dataset into sub dataset (each dataset belongs to the same class)
        """
        
        self.sub_directory = sub_directory
        
        path = os.path.join(configs.dataset_path, sub_directory)
        
        if sub_directory.lower().endswith('.tar'):
            self.d = TarImageFolder(path_tar_file=path, transform=transform)
        else:
            self.d = ImageFolder(root=path, transform=transform)
        
        self.split = split
        
        if split is not None:
            print("Using Split: ", split)
            self.d = construct_subset(dataset=self.d, split=split)
        
        self.cl_list = range(len(self.d.classes))
        
        self.sub_dataloader = []
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,
                                      pin_memory=False)
        for cl in self.cl_list:
            ind = np.where(np.array(self.d.targets) == cl)[0].tolist()
            sub_dataset = torch.utils.data.Subset(dataset=self.d, indices=ind)
            self.sub_dataloader.append(torch.utils.data.DataLoader(dataset=sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        images, labels = next(iter(self.sub_dataloader[i]))
        
        return images, labels

    def __len__(self):
        return len(self.sub_dataloader)


class SetDataManager(DataManager):
    def __init__(self, configs: Configuration, image_size, n_way=5, n_support=5, n_query=16, n_episode=100, sub_directory: str = 'train', split=None):
        """_summary_

        Args:
            image_size (_type_): _description_
            n_way (int, optional): _description_. Defaults to 5.
            n_support (int, optional): _description_. Defaults to 5.
            n_query (int, optional): _description_. Defaults to 16.
            n_episode (int, optional): _description_. Defaults to 100.
            sub_directory (str, optional): The subdirectory that contains images (train, test, or val). Defaults to 'train'.
            split (_type_, optional): CSV file. Defaults to None.
        """
        super().__init__()
        self.configs = configs
        self.image_size = image_size
        self.n_way = n_way
        self.batch_size = n_support + n_query
        self.n_episode = n_episode
        
        self.sub_directory = sub_directory
        self.split = split

        self.trans_loader = TransformLoader(image_size)

    def get_data_loader(self, aug: AugmentationType, num_workers=2):  # parameters that would change on train/val set
        transform = self.trans_loader.get_composed_transform(aug)
        dataset = SetDataset(configs=self.configs, batch_size=self.batch_size, transform=transform, sub_directory=self.sub_directory, split=self.split)
        sampler = EpisodicBatchSampler(n_classes=len(dataset), n_way=self.n_way, n_episodes=self.n_episode)
        data_loader_params = dict(batch_sampler=sampler, num_workers=num_workers, pin_memory=self.configs.pin_mem)
        data_loader = torch.utils.data.DataLoader(dataset, **data_loader_params)
        return data_loader


if __name__ == '__main__':
    pass
