import os
import torch
from pathlib import Path
# import sys
from our_utils import (is_main_process, get_time_str)
import our_utils as our_utils
import logging
from new_types import (LossFunctionType, PromptType, Phase, DatasetNames, ModelType, AugmentationType, ChosenLayersType, DistanceFunction, InitializationType, TemperatureVariableForCosineDistance, Split)
import GPUtil
import torchvision
import json
import platform


class Configuration:
    def __init__(self, args, dir_script: str, current_working_directory: str):
        
        self.args = args
        self.dir_script = dir_script
        self.current_working_directory = current_working_directory
        self.settings_file = args.settings_file
        
        # TODO: Set the paths to the datasets. You can set the absolute paths.
        self._dataset_paths_dict = {
            DatasetNames.MiniImageNet: os.path.join(dir_script, "data/BSCD-FSL/Mini-ImageNet"),
            DatasetNames.TieredImageNet: os.path.join(dir_script, "data/BSCD-FSL/tiered_imagenet"),
            DatasetNames.ChestX: os.path.join(dir_script, "data/BSCD-FSL/ChestX"),
            DatasetNames.ISIC: os.path.join(dir_script, "data/BSCD-FSL/ISIC"),
            DatasetNames.EuroSAT: os.path.join(dir_script, "data/BSCD-FSL/EuroSAT"),
            DatasetNames.CropDiseases: os.path.join(dir_script, "data/BSCD-FSL/PlantDisease"),
        }
        
        # TODO: If you do not use tar archive, just remove the ".tar" suffixes.
        self.split_to_tar_file = {
            'MiniImageNet': {
                Split.TRAIN: "train.tar",
                Split.VALID: "val.tar",
                Split.TEST: "test.tar",
                Split.ALL: "all.tar",
            },
            'TieredImageNet': {
                Split.TRAIN: "train.tar",
                Split.VALID: "val.tar",
                Split.TEST: "test.tar",
                Split.ALL: "all.tar",
            },
            'ISIC': {
                Split.TRAIN: "ISIC.tar",
                Split.VALID: "ISIC.tar",
                Split.TEST: "ISIC.tar",
                Split.ALL: "ISIC.tar"
            },
            'EuroSAT': {
                Split.TRAIN: "EuroSAT.tar",     # or "2750"
                Split.VALID: "EuroSAT.tar",     # or "2750"
                Split.TEST: "EuroSAT.tar",      # or "2750"
                Split.ALL: "EuroSAT.tar"        # or "2750"
            },
            'CropDiseases': {
                Split.TRAIN: "CropDisease.tar",             # or "/dataset/train/"
                Split.VALID: "CropDisease.tar",             # or "/dataset/train/"
                Split.TEST: "CropDisease.tar",              # or "/dataset/train/"
                Split.ALL: "CropDisease.tar"                # or "/dataset/train/"
            },
            'ChestX': {
                Split.TRAIN: "ChestX.tar",
                Split.VALID: "ChestX.tar",
                Split.TEST: "ChestX.tar",
                Split.ALL: "ChestX.tar"
            },
        }
        
        self.printable_types_of_attributes = {int, float, str, list, bool, tuple, dict, torch.device, LossFunctionType, PromptType, Phase, Path, DatasetNames, AugmentationType, ChosenLayersType, ModelType, InitializationType, DistanceFunction, TemperatureVariableForCosineDistance}
        
        self.seed: int = 10
        self.gpu_id: int = -1
        self.additional_description = ""
        self.phase: Phase = None
        self.prompt_type: PromptType = PromptType.Disabled
        
        self.attention_map_size_list = []
        self.num_layers_visual_encoder = -1
        
        self.temperature_variable_source: TemperatureVariableForCosineDistance = TemperatureVariableForCosineDistance.NotDefined
        
        self.plain_prompt_length = -1
        self.context_prompt_length = -1
        
        self.dataset_name: DatasetNames = DatasetNames.Nothing
        self.use_rotation_based_novel_classes: bool = False
        self.validation_ratio = -1
        
        self.loss_function: LossFunctionType = None
        self.temperature_cosine_distance = 1.0
        
        self.num_support = None
        self.num_query = None
        self.num_ways = None
        self.num_episodes_train = -1
        
        self.num_episodes_validation = -1
        
        self.batch_size = -1
        
        self.num_episodes_test = -1
        self.num_epochs = -1
        self.evaluation_frequency = -1      # This can sometimes be the saving frequency.
        self.gpu_count = -1     # Will be set later!
        self.keep_the_old_best_checkpoints = False
        
        self.checkpoint: str = ''
        self.load_pretrained_backbone: bool = True
        
        self.dir_definitions = ''
        self.dir_templates = ''
        
        self.use_residual_connections_in_the_decoder = True
        self.lr_default = 1e-4
        self.lr_model = 0.0
        self.lr_prompts = 0.0
        self.lr_temperature = 0.0
        
        self.total_pseudo_embedding_episodes = 0
        
        self.optimizer_name: str = None
        self.step_size_lr_scheduler = 1000000
        
        self.momentum: float = 0.9
        self.momentum2: float = 0.999
        self.dampening: float = 0.9
        
        # For pseudo-classes
        self.use_pseudo_embeddings: bool = False     # To generate pseudo episodes with pseudo embeddings.
        self.num_candidates = 100
        self.selection_ratio: float = 2.0
        
        self.weight_decay = 0
        self.output_dir: str = ''
        self.output_dir_time_stamped: str = ''
        
        self.num_workers: int = -1
        
        self.model_type: ModelType = ModelType.Disabled
        
        self.chosen_layers: list = None
        
        self.chosen_layers_type: ChosenLayersType = ChosenLayersType.FirstLayer
        
        self.time_str = get_time_str()
        
        self.image_size = 224
        
        self.split_to_train_and_test = False
            
        self.logger = None
            
        self.shuffle = True
        self.distributed = False
        self.pin_mem = False
        
        self.choose_the_best_model_with_validation_set = True
        
        # We can override the default values in the JSON file.
        self.load_json_file()
        
        # self.train_validation_ratio = 0.9
        
        self.dtype = torch.float32
        
        # Set load_path to none to start from scratch
        self.save_root = os.path.expanduser('saves')
        self.keep_old_best_models = True
        self.load_path = None

        # Should be set in when loading a pre-trained model.
        self.embed_dim_model_output = -1
        self.embed_dim_internal = -1
        
        self.windows_size_list = []
        
        self.num_heads_list = None
        self.seq_length_vision_list = None
        self.attention_map_sizes_list = None    # For scales parameter for attention map in our prompts.
        self.num_heads_visual = -1
        self.num_layers_model = -1
        
        self.prepare_logger()
        self.validate_the_settings()
        
    def set_remaining_variables_automatically(self):
        self._prompts_enabled: bool = False
        
        self.subdir_name = f"Time={self.time_str},num_support={self.num_support},num_query={self.num_query},{self.phase},{self.prompt_type},seed={self.seed}"
        
        self.output_dir_time_stamped = Path(self.output_dir) / self.subdir_name
        if is_main_process():
            self.output_dir_time_stamped.mkdir(parents=True, exist_ok=True)
            
        if not torch.cuda.is_available():
            raise Exception("Error: Cuda is not available!")
        
        self.gpu_count = torch.cuda.device_count()
        if self.gpu_count == 1:
            self.gpu_id = 0
            
        self.device = torch.device(f"cuda:{self.gpu_id}")
            
        self._prompts_enabled = self.prompt_type in [PromptType.Plain, PromptType.CoalescentProjectionsPrompts, PromptType.AttnScale]
        
        self.dataset_path = self._dataset_paths_dict[self.dataset_name]
        
        self.pseudo_embeddings_dataset_path = os.path.join(self.dir_script, f'Pseudo-embeddings dataset,{self.model_type.name},{self.dataset_name.name},with_rotations={self.use_rotation_based_novel_classes}.pth')
        
        self.path_statistics_file = os.path.join(self.dir_script, f'statistics,{self.model_type.name},{self.dataset_name.name},with_rotations={self.use_rotation_based_novel_classes}.pth')
        
        pass
            
    def gpu_memory_usage_string(self):
        """
        Returns the memory usage and total memory of the GPU
        """
        gpus = GPUtil.getGPUs()
        current_gpu = gpus[self.gpu_id]
        return f"GPU memory usage: {current_gpu.memoryUsed} MB / {current_gpu.memoryTotal} MB"
    
    def validate_the_settings(self):
        assert self.optimizer_name is None or self.optimizer_name in ['SGD', 'Adam', 'AdamW']
        
    def prepare_logger(self):
        output_dir = self.output_dir_time_stamped
        
        logger_name = 'logger'

        os.makedirs(output_dir, exist_ok=True)
        self.log_file = os.path.join(output_dir, "log.log")

        self.logger = our_utils.get_root_logger(logger_name=logger_name, log_level=logging.INFO, log_file=self.log_file)

    def print_arguments(self):
        
        # GPU
        self.logger.info(our_utils.highlighted_message('GPU'))
        gpus = GPUtil.getGPUs()
        current_gpu = gpus[self.gpu_id]
        # self.logger.info(f"ID: {current_gpu.id}")
        self.logger.info(f'Python version: {platform.python_version()}')
        self.logger.info(f'PyTorch version: {torch.__version__},TorchVision version: {torchvision.__version__}')
        self.logger.info(f"GPU Name: {current_gpu.name}")
        self.logger.info(f"Driver: {current_gpu.driver}")
        self.logger.info('-' * 80)
        
        attributes = self.__dict__
        ignore_set = {'args', 'log_file', 'split_to_tar_file'}

        self.logger.info(our_utils.highlighted_message("The given arguments"))
        
        wait_list = ['device']
        
        def print_name_and_values(name, value):
            if name == 'device':
                self.logger.info(f"{name} = \"%s\"", str(value))
            elif type_attr is not str:
                self.logger.info("%s = %s" % (name, str(value)))
            else:
                self.logger.info('%s = "%s"' % (name, value))

        for name in attributes.keys():
            value = getattr(self, name)
            type_attr = type(value)
            if name.startswith("_") or name in ignore_set or name in wait_list or type_attr not in self.printable_types_of_attributes:        # or value is None
                continue
            
            print_name_and_values(name, value)

        # We show these settings at last.
        for name in wait_list:
            value = getattr(self, name)
            print_name_and_values(name, value)
            
        self.logger.info('-' * 80)
        
    def load_json_file(self):
        with open(self.settings_file, 'r') as file:
            data = json.load(file)
            
        for k, v in data.items():
            flag = True
            
            if isinstance(v, str):
                if '.' in v and len(v.split('.')) == 2:    # Enums
                    enum_name_str, enum_value_str = v.split('.')
                    enum_class = globals().get(enum_name_str)
                    
                    if enum_class is not None:
                        setattr(self, k, enum_class[enum_value_str])
                        flag = False
            
            if flag:
                setattr(self, k, v)
                
        self.set_remaining_variables_automatically()
                