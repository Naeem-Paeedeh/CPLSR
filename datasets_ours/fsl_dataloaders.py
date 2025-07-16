import torch
from configs.configs import Configuration
import datasets_ours.Chest_few_shot as Chest_few_shot
import datasets_ours.ISIC_few_shot as ISIC_few_shot
import datasets_ours.image_folders as image_folders
from torch.utils.data import Subset, DataLoader
from new_types import DatasetNames, AugmentationType, Split
from datasets_ours.shared import TransformLoader, TarImageFolder, Identity
from torchvision.datasets import ImageFolder
import os
import copy


class DatasetImageFolderImproved:
    def __init__(self, root: str, transform, target_transform=None):
        self.root = root
        self.transform = transform
        
        if root.lower().endswith('.tar'):
            self.dataset = TarImageFolder(path_tar_file=root, transform=transform, target_transform=target_transform)
        else:
            self.dataset = ImageFolder(root=root, transform=transform, target_transform=target_transform)
        
        self.index_to_class = {cl: name for name, cl in self.dataset.class_to_idx.items()}
    
    def __getitem__(self, i):
        image, label = self.dataset[i]
        return image, label

    def __len__(self):
        return len(self.dataset)


def load_dataset(configs: Configuration,
                 split: Split,
                 batch_size: int,
                 augmentation: AugmentationType,
                 split_to_train_val: bool = False,
                 drop_last: bool = True,     # It only affects the train loader
                 shuffle: bool = True
                 ):
    dataset_name = configs.dataset_name
    
    subset_directory = configs.split_to_tar_file[configs.dataset_name.name][split]
    
    transform_validation = TransformLoader(configs.image_size).get_composed_transform(aug=AugmentationType.Default_Test)
    
    transform = TransformLoader(configs.image_size).get_composed_transform(aug=augmentation)
    
    # Create the base dataset
    if dataset_name in [DatasetNames.MiniImageNet, DatasetNames.TieredImageNet, DatasetNames.EuroSAT, DatasetNames.CropDiseases]:
        path = os.path.join(configs.dataset_path, subset_directory)
        
        dataset = DatasetImageFolderImproved(root=path, transform=transform)
    elif dataset_name in [DatasetNames.ChestX]:
        
        path = os.path.join(configs.dataset_path, subset_directory)
        
        dataset = Chest_few_shot.CustomDatasetFromImages(configs=configs, transform=transform, target_transform=Identity, split=split)
    else:
        msg = 'Unknown dataset!'
        configs.logger.exception(msg)
        raise ValueError(msg)
    
    if split_to_train_val:
        # Generate train_set and val_set for base dataset
        ind_source = torch.randperm(len(dataset))

        base_train_ind = ind_source[:int((1 - configs.validation_ratio) * len(ind_source))]
        base_val_ind = ind_source[int((1 - configs.validation_ratio) * len(ind_source)):]

        base_dataset_val = copy.deepcopy(dataset)
        base_dataset_val.transform = transform_validation

        dataset_train = Subset(dataset, base_train_ind)
        dataset_validation = Subset(base_dataset_val, base_val_ind)

        configs.logger.info("Size of the train set", len(dataset_train))
        configs.logger.info("Size of the validation set", len(dataset_validation))

        loader_train = DataLoader(
            dataset=dataset_train, batch_size=batch_size,
            num_workers=configs.num_workers,
            shuffle=shuffle, drop_last=drop_last
        )

        loader_validation = DataLoader(
            dataset=dataset_validation, batch_size=batch_size,
            num_workers=configs.num_workers,
            shuffle=False, drop_last=False
        )

        return loader_train, dataset_train, loader_validation, dataset_validation
    
    loader_source = DataLoader(dataset=dataset, batch_size=batch_size, num_workers=configs.num_workers, shuffle=shuffle, drop_last=drop_last)
    
    return loader_source, dataset


def loader_episodic(
    configs: Configuration,
    split: Split.TRAIN,  # Only for the Mini-ImageNet
    n_episodes: int,
    augmentation: AugmentationType,
):
    
    sub_directory = configs.split_to_tar_file[configs.dataset_name.name][split]
    dataset_name = configs.dataset_name
    
    if dataset_name in [DatasetNames.MiniImageNet, DatasetNames.TieredImageNet, DatasetNames.EuroSAT, DatasetNames.CropDiseases]:
        data_manager = image_folders
    elif dataset_name == DatasetNames.ChestX:
        data_manager = Chest_few_shot
    elif dataset_name == DatasetNames.ISIC:
        data_manager = ISIC_few_shot
    else:
        raise ValueError("Invalid Dataset!")

    dm = data_manager.SetDataManager(
        configs=configs,
        image_size=configs.image_size,
        n_episode=n_episodes,
        n_support=configs.num_support,
        n_query=configs.num_query,
        n_way=configs.num_ways,
        sub_directory=sub_directory,
        split=None
    )
    
    novel_loader = dm.get_data_loader(aug=augmentation, num_workers=configs.num_workers)
    return novel_loader
