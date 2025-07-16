import torch
from PIL import Image
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from datasets_ours.shared import TransformLoader, EpisodicBatchSampler, DataManager, Identity, TarFileManager
from torchvision.transforms import InterpolationMode
from PIL import ImageFile
from new_types import AugmentationType
from configs.configs import Configuration
import os

ImageFile.LOAD_TRUNCATED_IMAGES = True
BICUBIC = InterpolationMode.BICUBIC


class CustomDatasetFromImages(Dataset):
    def __init__(self,
                 configs: Configuration,
                 transform,
                 target_transform=Identity,
                 sub_directory: str = 'train',
                 split=None
                 ):
        """
        Args:
            csv_path (string): path to csv file
            img_path (string): path to the folder where images are
            transform: pytorch transforms for transforms and tensor conversion
            target_transform: pytorch transforms for targets
            split: the filename of a csv containing a split for the data to be used.
                    If None, then the full dataset is used. (Default: None)
        """
        
        self.sub_directory = sub_directory
        
        # If it is a tar file
        
        self._is_tar_file = sub_directory.lower().endswith('.tar')
        self.tar_file_manager: TarFileManager = None
        if self._is_tar_file:
            path = os.path.join(configs.dataset_path, sub_directory)
            self.tar_file_manager = TarFileManager(path)
            self.img_path = "images"
            self.csv_path = 'Data_Entry_2017.csv'
        else:
            self.img_path = os.path.join(configs.dataset_path, 'images')
            self.csv_path = os.path.join(configs.dataset_path, 'Data_Entry_2017.csv')
        self.used_labels = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumothorax"]
        
        self.labels_maps = {}
        
        for i, name in enumerate(self.used_labels):
            self.labels_maps[name] = i
            self.labels_maps[i] = name

        # Transforms
        self.transform = transform
        self.target_transform = target_transform
        # Read the csv file
        if self._is_tar_file:
            csv_path = self.tar_file_manager.load_file_from_a_tar_file(path=self.csv_path)
        else:
            csv_path = self.csv_path
            
        self.data_info = pd.read_csv(csv_path, skiprows=[0], header=None)

        # First column contains the image paths
        self.image_name_all = np.asarray(self.data_info.iloc[:, 0])
        self.labels_all = np.asarray(self.data_info.iloc[:, 1])

        self.image_name  = []
        self.labels = []

        self.split = split

        for name, label in zip(self.image_name_all, self.labels_all):
            label = label.split("|")
            
            if len(label) != 1:
                continue

            label_name = label[0]
            if label_name != "No Finding" and label_name in self.used_labels:
                self.labels.append(self.labels_maps[label_name])
                self.image_name.append(name)

        self.data_len = len(self.image_name)
        self.image_name = np.asarray(self.image_name)
        self.labels = np.asarray(self.labels)

        if split is not None and isinstance(split, str):
            print("Using Split: ", split)
            split = pd.read_csv(split)['img_path'].values
            # construct the index
            ind = np.concatenate([np.where(self.image_name == j)[0] for j in split])
            self.image_name = self.image_name[ind]
            self.labels = self.labels[ind]
            self.data_len = len(self.labels)

    def __getitem__(self, index):
        # Get image name from the pandas df
        single_image_name = self.image_name[index]

        path_image = os.path.join(self.img_path, single_image_name)
        
        if self._is_tar_file:
            path_image = self.tar_file_manager.load_file_from_a_tar_file(path_image)
        
        img_as_img = Image.open(path_image).convert('RGB')
        img_as_img.load()

        # Get label(class) of the image based on the cropped pandas column
        single_image_label = self.labels[index]
        
        image = self.transform(img_as_img)
        label = self.target_transform(single_image_label)

        return image, label

    def __len__(self):
        return self.data_len


class SetDataset:
    def __init__(self, configs: Configuration, batch_size, transform, sub_directory: str = 'train', split=None):
        self.transform = transform
        self.sub_directory = sub_directory
        self.split = split
        self.d = CustomDatasetFromImages(configs=configs, transform=self.transform, sub_directory=sub_directory, split=split)

        self.cl_list = sorted(np.unique(self.d.labels).tolist())

        self.sub_dataloader = []
        sub_data_loader_params = dict(batch_size=batch_size,
                                      shuffle=True,
                                      num_workers=0,
                                      pin_memory=False)
        for cl in self.cl_list:
            ind = np.where(np.array(self.d.labels) == cl)[0].tolist()
            sub_dataset = torch.utils.data.Subset(self.d, ind)
            self.sub_dataloader.append(torch.utils.data.DataLoader(
                sub_dataset, **sub_data_loader_params))

    def __getitem__(self, i):
        return next(iter(self.sub_dataloader[i]))

    def __len__(self):
        return len(self.sub_dataloader)


class SetDataManager(DataManager):
    def __init__(self, configs: Configuration, image_size, n_way=5, n_support=5, n_query=16, n_episode=100, sub_directory: str = 'train', split=None):
        super(SetDataManager, self).__init__()
        self.configs = configs
        self.image_size = image_size
        self.n_way = n_way
        self.batch_size = n_support + n_query
        self.n_episode = n_episode

        self.trans_loader = TransformLoader(image_size)
        self.sub_directory = sub_directory
        self.split = split

    # parameters that would change on train/val set
    def get_data_loader(self, aug: AugmentationType, num_workers=2):
        transform = self.trans_loader.get_composed_transform(aug)
        dataset = SetDataset(configs=self.configs, batch_size=self.batch_size, transform=transform, sub_directory=self.sub_directory, split=self.split)
        sampler = EpisodicBatchSampler(n_classes=len(dataset), n_way=self.n_way, n_episodes=self.n_episode)
        data_loader_params = dict(batch_sampler=sampler, num_workers=num_workers, pin_memory=self.configs.pin_mem)
        data_loader = torch.utils.data.DataLoader(dataset, **data_loader_params)
        return data_loader


if __name__ == '__main__':
    base_datamgr = SetDataManager(224, n_query=16, n_support=5)
    base_loader = base_datamgr.get_data_loader(aug=True)
