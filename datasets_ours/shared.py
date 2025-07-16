import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset
import datasets_ours.additional_transforms as add_transforms
from torchvision.transforms import InterpolationMode
from abc import abstractmethod
import tarfile
import mmap
import os
import copy
import pandas as pd
import io
from PIL import Image
from typing import Tuple, Any
from new_types import AugmentationType
from torch import Tensor as T
from models.shared import MiniBatchContent


def Identity(x):
    return x


class DatasetFromTensors(Dataset):
    def __init__(self, *tensors):
        super().__init__()
        
        self.tensors = tensors
        
        assert len(tensors) > 0
        
        for i in range(len(tensors)):
            for j in range(i + 1, len(tensors)):
                if i != j and len(tensors[i]) != len(tensors[j]):
                    raise "Error: The tensors have have different number of elements!"
            
        self.num_samples = len(self.tensors[0])
        self.index = 0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        
        result = []
        
        for t in self.tensors:
            result.append(t[index])
        
        return result
    
    
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class EpisodicBatchSampler(object):
    def __init__(self, n_classes, n_way, n_episodes):
        self.num_classes = n_classes
        self.n_way = n_way
        self.n_episodes = n_episodes

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for i in range(self.n_episodes):
            yield torch.randperm(self.num_classes)[:self.n_way]
            
            
class DataManager(object):
    @abstractmethod
    def get_data_loader(self, data_file, aug):
        pass


def construct_subset(dataset, split):
    split = pd.read_csv(split)['img_path'].values
    root = dataset.root

    class_to_idx = dataset.class_to_idx
    
    # create targets
    targets = [class_to_idx[os.path.dirname(i)] for i in split]

    image_names = [os.path.join(root, j) for j in split]
    dataset_subset = copy.deepcopy(dataset)

    dataset_subset.samples = [j for j in zip(image_names, targets)]
    dataset_subset.imgs = dataset_subset.samples
    dataset_subset.targets = targets
    return dataset_subset


class TarFileManager:
    def __init__(self, path_tar_file: str):
        file_obj = open(path_tar_file, 'rb')
        my_mmap = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        self.tar: tarfile.TarFile = tarfile.open(fileobj=my_mmap, mode="r")
    
    def load_file_from_a_tar_file(self, path):
        member = self.tar.getmember(path)
        file_ = self.tar.extractfile(member)
        file_data = file_.read()
        path_as_BytesIO = io.BytesIO(file_data)
        return path_as_BytesIO


class TarImageFolder(Dataset):
    def __init__(
        self,
        path_tar_file: str,
        transform=None,
        target_transform=None
    ):
        self.path_tar_file = path_tar_file
        self.transform = transform
        self.target_transform = target_transform
        
        self.tar_file_manager = TarFileManager(path_tar_file=path_tar_file)
        
        self.samples = []
        self.class_to_idx = {}
        self.classes = []
        self.targets = []
        
        for member in self.tar_file_manager.tar.getmembers():
            if member.isfile() and self._is_image_file(member.name):
                class_name = os.path.basename(os.path.dirname(member.name))
                if class_name not in self.class_to_idx.keys():
                    self.class_to_idx[class_name] = len(self.classes)
                    self.classes.append(class_name)
            
                self.samples.append(member.name)
                self.targets.append(self.class_to_idx[class_name])
        
    def _is_image_file(self, file_name: str) -> bool:
        IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')
        return file_name.lower().endswith(IMG_EXTENSIONS)

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        path = self.samples[index]
        target = self.targets[index]
        
        path_as_BytesIO = self.tar_file_manager.load_file_from_a_tar_file( path=path)
        
        try:
            image = Image.open(path_as_BytesIO).convert('RGB')
        except:
            print(f"\'{path}\' file cannot be loaded!")
        
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
            
        return image, target

    def __len__(self) -> int:
        return len(self.targets)


class TransformLoader:
    def __init__(
        self,
        image_size,
    ):

        self.image_size = image_size

    def _parse_transform(
        self,
        transform_name: str,
        normalize_param: dict,
        jitter_param: dict,
        crops_scale,
    ):
        if transform_name == 'ImageJitter':
            return add_transforms.ImageJitter(jitter_param)
        if transform_name in ['Scale_original', 'Resize_original']:
            return transforms.Resize([int(self.image_size), int(self.image_size)])
        
        if transform_name in ['RandomSizedCrop', 'RandomResizedCrop']:
            return transforms.RandomResizedCrop(size=self.image_size, scale=crops_scale, interpolation=InterpolationMode.BICUBIC)     # We conform to the CLIP's implementation.
        elif transform_name == 'CenterCrop':
            return transforms.CenterCrop(self.image_size)
        elif transform_name in ['Scale', 'Resize']:
            return transforms.Resize([int(self.image_size * 1.15), int(self.image_size * 1.15)], interpolation=InterpolationMode.BICUBIC)
        elif transform_name == 'ResizeToImageSize':
            return transforms.Resize([int(self.image_size), int(self.image_size)], interpolation=InterpolationMode.BICUBIC)
        elif transform_name == 'Normalize':
            return transforms.Normalize(**normalize_param)
        elif transform_name == 'RandAugment':
            return transforms.RandAugment(),
        elif transform_name == 'RandomRotation':
            transforms.RandomRotation(degrees=(-15, 15), interpolation=transforms.InterpolationMode.BILINEAR)
        elif transform_name == 'ToPILImage':
            return transforms.ToPILImage(),
        else:
            method = getattr(transforms, transform_name)
            return method()

    def get_composed_transform(
        self,
        aug: AugmentationType,
        inputs_are_tensors: bool = False,
        normalize_param=dict(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)),
        jitter_param=dict(
            Brightness=0.4,
            Contrast=0.4,
            Color=0.4),
        crops_scale=(0.08, 1.0)
    ):
        
        transform_list = []
        
        if inputs_are_tensors:
            transform_list += ['ToPILImage']
        
        if aug in [AugmentationType.Default_Train, AugmentationType.MiniImageNet, AugmentationType.TieredImageNet]:
            transform_list += ['RandomResizedCrop', 'ImageJitter', 'RandomHorizontalFlip', 'ToTensor', 'Normalize']
        elif aug == AugmentationType.Default_Test:
            transform_list += ['Resize', 'CenterCrop', 'ToTensor', 'Normalize']
        elif aug == AugmentationType.Resize:
            transform_list += ['ResizeToImageSize', 'ToTensor']
        elif aug == AugmentationType.ToTensor:
            transform_list += ['ToTensor']
        else:
            raise NotImplementedError

        transform_functions_list = [self._parse_transform(transform_name=transform_name, normalize_param=normalize_param, jitter_param=jitter_param, crops_scale=crops_scale) for transform_name in transform_list]
        transform = transforms.Compose(transform_functions_list)
        return transform


class DataAugmentationOnDemand(nn.Module):
    def __init__(self,
                 image_size: int,
                 augmentation_type: AugmentationType,
                 ):
        
        self.image_size = image_size
        self.augmentation_type = augmentation_type
        
        self.transform_loader = TransformLoader(image_size=image_size)
        self.transform = self.transform_loader.get_composed_transform(augmentation_type, inputs_are_tensors=True)
        
    def forward(self, images: T, labels: T = None, num_augmentations: int = 1, with_the_input_images: bool = False):
        
        assert num_augmentations >= 1
        
        images_list = []
        labels_are_given = labels is not None
        
        labels_list = []
        
        if with_the_input_images:
            if labels_are_given:
                labels_list.append(labels)
            
            for i in range(images.shape[0]):
                augmented_image = self.transform(images[i])
                images_list.append(augmented_image)
        
        for i in range(images.shape[0]):
            current_image = images[i]
            if labels_are_given:
                current_label = labels[i]
            
            for _ in range(num_augmentations):
                augmented_image = self.transform(current_image)
                images_list.append(augmented_image)
                if labels_are_given:
                    labels_list.append(current_label.unsqueeze(0))
        
        images_augmented = torch.stack(images_list, dim=0)
        if labels_are_given:
            labels_final = torch.cat(labels_list)
        
        if labels_are_given:
            return images_augmented, labels_final
        else:
            return images_augmented
        
        
class DataloaderIterator:
    def __init__(self, dataloader: torch.utils.data.DataLoader):
        self.my_dataloader = dataloader
        self.my_iterator = iter(dataloader)
        
    def next(self):
        try:
            data = next(self.my_iterator)
        except StopIteration:
            self.my_iterator = iter(self.my_dataloader)
            data = next(self.my_iterator)
            
        return data


def create_pseudo_episodes_loader_from_an_augmented_episode(mini_batch: MiniBatchContent, num_ways: int):
    
    # When we have more than num_ways classes, we only choose num_ways classes for every episode.
    
    labels_unique = torch.unique(mini_batch.labels_support)
    
    num_classes_augmented = len(labels_unique)
    
    if num_classes_augmented == num_ways:
        yield mini_batch.images_support, mini_batch.labels_support, mini_batch.images_query, mini_batch.labels_query
        return
    
    device = mini_batch.labels_support.device
    
    classes_permuted = torch.randperm(len(labels_unique), device=device)
    
    for i in range(num_classes_augmented // num_ways):
        
        # We choose the next num_ways of classes from both support and query set.
        chosen_classes = classes_permuted[i * num_ways: (i + 1) * num_ways]
        
        indices_support_chosen = torch.isin(mini_batch.labels_support, chosen_classes)
        indices_query_chosen = torch.isin(mini_batch.labels_query, chosen_classes)
        
        images_support_final = mini_batch.images_support[indices_support_chosen]
        images_query_final = mini_batch.images_query[indices_query_chosen]
        
        labels_support_temp = mini_batch.labels_support[indices_support_chosen]
        labels_query_temp = mini_batch.labels_query[indices_query_chosen]
        
        num_shots_support = len(labels_support_temp) // num_ways
        num_shots_query = len(labels_query_temp) // num_ways
        
        labels_support_remapped = torch.arange(num_ways, device=device).repeat_interleave(num_shots_support)
        labels_query_remapped = torch.arange(num_ways, device=device).repeat_interleave(num_shots_query)
        
        yield images_support_final, labels_support_remapped, images_query_final, labels_query_remapped
