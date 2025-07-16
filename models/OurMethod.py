import torch
import torch.nn as nn
import torch.optim
from torch.optim.optimizer import Optimizer
import our_utils as our_utils
from configs.configs import Configuration
from new_types import (LossFunctionType, PromptType, Phase, ModelType, AugmentationType, ChosenLayersType, DistanceFunction, Split)
from models.mlp import MLP_V
from datasets_ours.fsl_dataloaders import loader_episodic, load_dataset
from datasets_ours.shared import create_pseudo_episodes_loader_from_an_augmented_episode
from models.FewTURE.vision_transformer import VisionTransformer, vit_small
from torch import Tensor as T
import os
from copy import deepcopy
import numpy as np
import random
from typing import Union, List
from models.shared import Prompt, CoalescentProjectionsPrompts, PrototypicalClassifier, MiniBatchContent, LearnableClassNames, PromptsTransfer
from typing import Iterable, Dict, Any, List
import gc
import time


class CacheStates(nn.Module):
    def __init__(
        self,
        configs: Configuration,
        **kwargs
    ) -> None:
        super().__init__()
        
        self.configs = configs
        
        self.data = {}
        
        with torch.no_grad():
            for attribute_name, model_or_parameter in kwargs.items():
                if model_or_parameter is None:
                    continue
                elif isinstance(model_or_parameter, nn.Parameter):
                    # self.data[attribute_name] = deepcopy(model_or_parameter.data)
                    clone = model_or_parameter.clone().detach()
                    clone.grad = None
                    self.data[attribute_name] = clone
                elif isinstance(model_or_parameter, nn.Module):
                    model_or_parameter.zero_grad()
                    self.data[attribute_name] = deepcopy(model_or_parameter.state_dict())
                pass
        
        pass
                
    def __getattr__(self, attribute_name):
        if attribute_name in self.data.keys():
            return self.data[attribute_name]
        return None


class OurMethod(nn.Module):
    def __init__(self,
                 configs: Configuration):
        super().__init__()
        self.configs = configs
        
        self._list_of_datatypes_to_be_saved_or_loaded = [Prompt, CoalescentProjectionsPrompts, nn.ParameterDict, MLP_V, nn.MultiheadAttention, nn.Linear, nn.Module, nn.ModuleList, nn.ModuleDict, nn.Embedding, LearnableClassNames, nn.Parameter]
        
        self.model = None
        self.prompts_plain: Prompt = None
        self.prompts_coalescent_projection: CoalescentProjectionsPrompts = None
        self._previous_mode: bool = True
        
        if configs.phase == Phase.CreatingThePseudoSamplesDataset and os.path.exists(configs.path_statistics_file):
            configs.device = 'cpu'
            
        self.temperature = nn.Parameter(torch.tensor(1.0, device=configs.device, dtype=configs.dtype), requires_grad=False)
        
        self._self_check_definitions_are_loaded = False
        
        self.load_backbone()
    
        self._update_the_configs()
        
        # For pseduo class generation {
        self.means_base: T = None
        self.covariances_base: T = None
        self.num_classes_base = -1
        
        configs.print_arguments()
        
        self._initalize_the_promtps()
        
        self._model_is_modified = False
        self._temperature_is_modified = False
        
        self.pseudo_embeddings_dataset: dict = {}
        
        self._load()
        
        self._freeze_or_unfreeze_the_required_components()
        
        self.initial_states: CacheStates = None
        self.save_this_state()
        
        self.optimizer = None
        
        self.flag_number_of_parameters_is_shown = False
        
        distance_function = DistanceFunction.CosineSimilarity
        
        self.prototypical_classifier = PrototypicalClassifier(distance_function=distance_function)
        
    def forward(self):
        configs = self.configs
        
        if configs.phase == Phase.EpisodicTrainingOnTheSourceDomain:
            self.train_episodic()
        elif configs.phase == Phase.Evaluation:
            self.evaluation()
        elif configs.phase == Phase.CreatingThePseudoSamplesDataset:
            self.create_pseudo_embeddings_dataset()
        else:
            msg = "Error: This phase is not defined yet!"
            configs.logger.exception(msg)
            raise Exception(msg)
    
    def save_this_state(self):
        configs: Configuration = self.configs
        
        data_to_save = dict(configs=configs, prompts_plain=self.prompts_plain, prompts_coalescent_projection=self.prompts_coalescent_projection, model=self.model, temperature=self.temperature)
        
        self.initial_states = CacheStates(**data_to_save)
    
    def load_backbone(self):
        configs = self.configs
        
        self.model = None
        
        if configs.phase == Phase.CreatingThePseudoSamplesDataset and os.path.exists(configs.path_statistics_file):
            return
        
        def prepare_the_state_dict(state_dict):
            state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
            for k in list(state_dict.keys()):
                if k.startswith('head.') or k == 'masked_embed':
                    state_dict.pop(k)
                    
            return state_dict
        
        if configs.model_type in [ModelType.ViTSmall_DINO]:
            self.model: VisionTransformer = vit_small()
            
            # self.model = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
            model_path = os.path.join(configs.dir_script, 'checkpoints/dino_deitsmall16_pretrain.pth')
            
            state_dict = torch.load(model_path, weights_only=False)
            
            state_dict = prepare_the_state_dict(state_dict)
            
            self.model.load_state_dict(state_dict)
            
            configs.logger.info("The pre-trained model is loaded.")
        else:
            raise NotImplementedError
        
        if self.model is not None:
            self.model = self.model.to(configs.device)
    
    @torch.no_grad()
    @our_utils.train_mode_temporary(desired_mode=False)
    def _calculate_all_embeddings(self, loader) -> Dict:
        total_tasks = len(loader)  # + len(loader_validation)
        eta = our_utils.ETA(total_tasks=total_tasks)
        
        num_finished_tasks = 0
        embeddings_list_for_each_class_dict = {}
        
        for index_progress, batch in enumerate(loader):
            configs = self.configs
            
            images, labels = our_utils.to_device(batch, configs.device)
            
            if configs.use_rotation_based_novel_classes:
                images, labels = our_utils.augment_by_rotation(images=images, labels=labels, num_classes=len(loader.dataset.index_to_class))
            
            prompts = PromptsTransfer(prompts_plain_dict=None, prompts_coalescent_projection_dict=None)

            embeddings = self._forward_backbone(images=images, prompts=prompts)
            
            embeddings = embeddings.detach().cpu()
                
            for embedding, lbl in zip(embeddings, labels):
                lbl_integer = lbl.item()
                if lbl_integer not in embeddings_list_for_each_class_dict:
                    embeddings_list_for_each_class_dict[lbl_integer] = []
                embeddings_list_for_each_class_dict[lbl_integer].append(embedding)
                
            num_finished_tasks += 1
            remaining_time_str = eta.calculate(num_finished_tasks=num_finished_tasks)
            
            our_utils.print_overwrite(f"Progress: {num_finished_tasks / total_tasks * 100.0:.2f}%, ETA: {remaining_time_str}, {configs.gpu_memory_usage_string()}")
            
        labels_sorted = list(embeddings_list_for_each_class_dict.keys())
        labels_sorted.sort()
        
        for lbl in labels_sorted:
            embeddings_tensor_current_class = torch.stack(embeddings_list_for_each_class_dict[lbl])
            embeddings_list_for_each_class_dict[lbl] = embeddings_tensor_current_class
        
        return embeddings_list_for_each_class_dict, labels_sorted
    
    @torch.no_grad()
    @our_utils.train_mode_temporary(desired_mode=False)
    def _obtain_statistics(self):
        configs = self.configs
        
        if os.path.exists(configs.path_statistics_file):
            statistics_dict = torch.load(configs.path_statistics_file, weights_only=False)
            
            self.means_base = statistics_dict['means_base']
            self.covariances_base = statistics_dict['covariances_base']
        else:
            # Otherwise, we must calculate them again!
            configs.logger.info("Calculating the statistics ...")
            loader_source_all_samples, dataset_source_all_samples  = load_dataset(configs=configs, split=Split.TRAIN, augmentation=AugmentationType.Default_Test, batch_size=configs.batch_size, drop_last=False)
            
            embeddings_list_for_each_class, labels_sorted = self._calculate_all_embeddings(loader=loader_source_all_samples)
            
            means_list = []     # Prototypes
            covariances_list = []
            
            for cl in labels_sorted:
                embeddings_current_class = embeddings_list_for_each_class[cl]       # [num_samples_in_a_class, dim_embedding]
                mean = embeddings_current_class.mean(0).detach().clone()
                
                means_list.append(mean)
                
                embeddings_centered = embeddings_current_class - mean
                
                num_samples_current_class = embeddings_current_class.shape[0]
                
                if num_samples_current_class > 1:
                    covariance = (1.0 / (num_samples_current_class - 1.0)) * (embeddings_centered.T @ embeddings_centered)
                else:
                    raise NotImplementedError   # Each class should have several samples
                
                covariances_list.append(covariance.detach().clone())
                
            self.means_base = torch.stack(means_list, 0)
            self.covariances_base = torch.stack(covariances_list, 0)      # The covariances of the prototypes.
    
            statistics_dict = {
                'means_base': self.means_base,
                'covariances_base': self.covariances_base,
            }
            
            torch.save(statistics_dict, configs.path_statistics_file)
            
            configs.logger.info(f'Statistics data are saved in the "{configs.path_statistics_file}" file.')
        
        self.num_classes_base = len(self.means_base)
            
        self.means_base, self.covariances_base = our_utils.to_device([self.means_base, self.covariances_base], device=configs.device)
        
    def _sample_pseudo_classes(self):
        configs = self.configs
        
        means_list = []     # Prototypes
        covariances_list = []
        
        for _ in range(configs.num_candidates):
            # The pairwise mixing
            # We randomly choose a pair of samples.
            c_a, c_b = random.sample(range(self.num_classes_base), k=2)
            g_m_mean = self.means_base[c_a]
            g_m_covariance = self.covariances_base[c_a]
            g_n_mean = self.means_base[c_b]
            g_n_covariance = self.covariances_base[c_b]
            
            lambda_coef = torch.rand(1).to(configs.device)
            
            means_generated = lambda_coef * g_m_mean + (1.0 - lambda_coef) * g_n_mean
            covariances_generated = lambda_coef * g_m_covariance + (1.0 - lambda_coef) * g_n_covariance
            means_list.append(means_generated)
            covariances_list.append(covariances_generated)
        
        means_generated = torch.stack(means_list, 0)
        covariances_generated = torch.stack(covariances_list, 0)
        return means_generated, covariances_generated
    
    @torch.no_grad()
    def _novel_novel_filter(self, means_generated: T, covariances_generated: T, num_indices_to_choose: int) -> List[int]:
        configs = self.configs
        
        means_generated = means_generated.to(configs.device)
        
        means_generated, covariances_generated = our_utils.to_device([means_generated, covariances_generated], device=configs.device)
        
        # similarity.shape becomes [num_candidates, num_candidates]
        similarity: T = means_generated @ means_generated.T
        similarity.fill_diagonal_(0.0)              # Removes self-similarities
        score = similarity.sum(dim=1)                  # Smaller is better
        
        _, indices = torch.topk(score, num_indices_to_choose, largest=False)   # We find the smallest values.
        
        means_chosen = means_generated[indices]
        covariances_chosen = covariances_generated[indices]
        return means_chosen, covariances_chosen
        
    @torch.no_grad()
    def _base_novel_filter(self, means_chosen: T, covariances_chosen: T, num_indices_to_choose: int) -> List[int]:
        # configs = self.configs
        
        diversities_list = []
        
        num_samples_candidates = means_chosen.shape[0]
        
        for label_candidate in range(num_samples_candidates):
            mean_candidate = means_chosen[label_candidate]
            covariance_candidate = covariances_chosen[label_candidate]
            
            kl_sum = 0.0
            
            # Calculate the KL divergence with each base class
            for label_base in range(self.num_classes_base):
                mean_base = self.means_base[label_base]
                covariance_base = self.covariances_base[label_base]
                kl_sum += our_utils.kl_divergence(p_mean=mean_base, p_covariance=covariance_base, q_mean=mean_candidate, q_covariance=covariance_candidate)
                
            diversities_list.append(kl_sum)
        
        diversities = torch.stack(diversities_list)
        
        _, indices = torch.topk(diversities, k=num_indices_to_choose, largest=True)
        
        means_chosen = means_chosen[indices]
        covariances_chosen = covariances_chosen[indices]
        return means_chosen, covariances_chosen
    
    def _make_new_pseudo_classes(self):
        
        configs = self.configs
        
        means, covariances = self._sample_pseudo_classes()
        
        # We have now the embeddings candidates.
        
        num_indices_to_choose = min(int(configs.selection_ratio * configs.num_ways), configs.num_candidates)
        
        means, covariances = self._novel_novel_filter(means_generated=means, covariances_generated=covariances, num_indices_to_choose=num_indices_to_choose)
        
        num_indices_to_choose = configs.num_ways
        
        means, covariances = self._base_novel_filter(means_chosen=means, covariances_chosen=covariances, num_indices_to_choose=num_indices_to_choose)
        
        means, covariances = our_utils.to_device([means, covariances], device=configs.device)
        
        assert means.shape[0] == configs.num_ways
        
        # We have now the means and covariances to sample from for the new tasks
        
        # Next, we generate pseudo embeddings and treat them as new embeddings.
        
        pseudo_embeddings_support_list = []
        pseudo_embeddings_query_list = []
        
        # Pseudo novel classes
        for i in range(configs.num_ways):
            pseudo_embedding = our_utils.sample_from_gaussian(mean=means[i], covariance=covariances[i], num_samples=configs.num_support + configs.num_query)
            
            pseudo_embeddings_support_list.append(pseudo_embedding[:configs.num_support].detach().clone())
            pseudo_embeddings_query_list.append(pseudo_embedding[configs.num_support:].detach().clone())
            
        embeddings_support_generated = torch.cat(pseudo_embeddings_support_list, dim=0)
        embeddings_query_generated = torch.cat(pseudo_embeddings_query_list, dim=0)
        
        return embeddings_support_generated, embeddings_query_generated
    
    def _obtain_key_for_pseudo_embeddings_dataset(self):
        configs = self.configs
        
        setting_str = f'num_ways={configs.num_ways},num_support={configs.num_support},num_query={configs.num_query}'
        
        return setting_str
    
    def obtain_pseudo_embeddings_iterator(self):
        configs = self.configs
        
        self.create_pseudo_embeddings_dataset()
        
        setting_str = self._obtain_key_for_pseudo_embeddings_dataset()
        
        embeddings_support_episodes_list = self.pseudo_embeddings_dataset[setting_str]['embeddings_support_episodes'][:configs.total_pseudo_embedding_episodes]
        embeddings_query_episodes_list = self.pseudo_embeddings_dataset[setting_str]['embeddings_qeury_episodes'][:configs.total_pseudo_embedding_episodes]
        labels_support_generated = self.pseudo_embeddings_dataset[setting_str]['labels_support']
        labels_query_generated = self.pseudo_embeddings_dataset[setting_str]['labels_query']
        current_number_of_episodes = len(embeddings_support_episodes_list)
        
        while True:
            indices_shuffled = np.random.permutation(current_number_of_episodes)
            
            for i in indices_shuffled:
                yield embeddings_support_episodes_list[i], labels_support_generated, embeddings_query_episodes_list[i], labels_query_generated
    
    def create_pseudo_embeddings_dataset(self):
        configs = self.configs
        assert configs.use_pseudo_embeddings     # Just to be logically correct!
        self._obtain_statistics()
        
        if configs.phase == Phase.CreatingThePseudoSamplesDataset:
            self.model = None
            self.prompts_coalescent_projection = None
            self.prompts_plain = None
        
        torch.cuda.empty_cache()
        gc.collect()
        
        setting_str = self._obtain_key_for_pseudo_embeddings_dataset()
        
        embeddings_support_episodes_list = []
        embeddings_query_episodes_list = []
        
        current_number_of_episodes = 0
        
        labels_support_list = []
        labels_query_list = []
        
        for i in range(configs.num_ways):
            labels_support_list += [i] * configs.num_support
            labels_query_list += [i] * configs.num_query
            
        labels_support_generated = torch.tensor(labels_support_list, device='cpu', dtype=torch.long)
        labels_query_generated = torch.tensor(labels_query_list, device='cpu', dtype=torch.long)
        
        def save_current_satate(embeddings_support_episodes_list,
                                embeddings_query_episodes_list,
                                labels_support_generated,
                                labels_query_generated
                                ):
            self.pseudo_embeddings_dataset[setting_str] = {
                'embeddings_support_episodes': embeddings_support_episodes_list,
                'embeddings_qeury_episodes': embeddings_query_episodes_list,
                'labels_support': labels_support_generated,
                'labels_query': labels_query_generated
            }
            
            torch.save(self.pseudo_embeddings_dataset, configs.pseudo_embeddings_dataset_path)
        
        if os.path.exists(configs.pseudo_embeddings_dataset_path):  # We can resume the process.
            self.pseudo_embeddings_dataset = torch.load(configs.pseudo_embeddings_dataset_path, weights_only=False)
            
            if setting_str in self.pseudo_embeddings_dataset:
                embeddings_support_episodes_list = self.pseudo_embeddings_dataset[setting_str]['embeddings_support_episodes']
                current_number_of_episodes = len(embeddings_support_episodes_list)
                
                if current_number_of_episodes >= configs.total_pseudo_embedding_episodes:
                    configs.logger.info('Pseudo-embeddings dataset is loaded.')
                    return
                # Otherwise, we resume the process.
                embeddings_query_episodes_list = self.pseudo_embeddings_dataset[setting_str]['embeddings_qeury_episodes']
                
        configs.logger.info('Continuing to create the pseudo-embeddings dataset ...')
        
        configs.logger.info(f'{current_number_of_episodes}/{configs.total_pseudo_embedding_episodes}')
        
        our_utils.set_seed(configs.seed + current_number_of_episodes)
            
        remaining_tasks = configs.total_pseudo_embedding_episodes - current_number_of_episodes
        
        eta = our_utils.ETA(total_tasks=remaining_tasks)
        
        save_frequency = min(configs.evaluation_frequency, 50)
        
        for i in range(remaining_tasks):
            temp = self._make_new_pseudo_classes()
            
            embeddings_support_generated, embeddings_query_generated = our_utils.to_device(temp, device='cpu')
                    
            embeddings_support_episodes_list.append(embeddings_support_generated)
            embeddings_query_episodes_list.append(embeddings_query_generated)
            
            remaining_time_str = eta.calculate(num_finished_tasks=i)
            
            print_string = f'{current_number_of_episodes + i + 1}/{configs.total_pseudo_embedding_episodes}, {remaining_time_str}'
            
            our_utils.print_overwrite(print_string)
            
            if len(embeddings_support_episodes_list) % save_frequency == 0:
                save_current_satate(embeddings_support_episodes_list, embeddings_query_episodes_list, labels_support_generated, labels_query_generated)
                print()
                configs.logger.info(f'Pseudo-Embeddings_dataset wit {len(embeddings_support_episodes_list)} episodes is saved in "{configs.pseudo_embeddings_dataset_path}"')
                
        save_current_satate(embeddings_support_episodes_list, embeddings_query_episodes_list, labels_support_generated, labels_query_generated)
            
    # On the source domain
    def train_episodic(self):
        configs = self.configs
        
        if configs.loss_function in [LossFunctionType.ProtoNet]:
            flag_evaluate_on_the_query_set_or_validation_split = False
        else:
            raise NotImplementedError
        
        aug = AugmentationType.Default_Train
            
        dataloader_episodic_train = loader_episodic(configs=configs, split=Split.TRAIN, n_episodes=configs.num_episodes_train, augmentation=aug)
            
        if configs.use_pseudo_embeddings:
            self._obtain_statistics()
        
        dataloader_episodic_validation = None
        
        if not flag_evaluate_on_the_query_set_or_validation_split:
            dataloader_episodic_validation = loader_episodic(configs=configs, split=Split.VALID, n_episodes=configs.num_episodes_validation, augmentation=AugmentationType.Default_Test)
        
        self.train(mode=True)
        
        ma = our_utils.MovingAverageDict(capacity=configs.evaluation_frequency, logger=configs.logger)
        
        eta = our_utils.ETA(total_tasks=configs.num_episodes_train)
        
        best_mean_average_accuracy = our_utils.BestResult(max_or_min_mode='max', worst_case_value=0.0, episode=0)
        best_validation_accuracy = our_utils.BestResult(max_or_min_mode='max', worst_case_value=0.0, episode=0)
        
        optimizer = self._obtain_the_optimizer()
        
        num_episodes = len(dataloader_episodic_train)
        
        save_data_additional = dict()
        
        iterator_pseudo_embeddings = None
        
        if configs.use_pseudo_embeddings:
            iterator_pseudo_embeddings = self.obtain_pseudo_embeddings_iterator()
        
        for ep, data_episode_train in enumerate(dataloader_episodic_train):
            mini_batch_train = self._obtain_subsets(data_episode=data_episode_train)
            
            mini_batch_train = self._add_novel_classes_by_rotation_if_required(mini_batch=mini_batch_train)
            
            loss = self._train_one_episode(mini_batch=mini_batch_train, optimizer=optimizer, iterator_pseudo_embeddings=iterator_pseudo_embeddings)
            
            ma.update(loss=loss)
            
            # We show the messages at the end
            messages_queue = []
            
            remaining_time_str = eta.calculate(num_finished_tasks=ep)
            
            flag_we_found_a_better_model = False
            
            trigger_report = ep != 0 and (ep % configs.evaluation_frequency == 0 or ep == configs.num_episodes_train - 1)
            
            report_string = ""
            
            # In this scenario, we can use the query set as we have not used it and consider the moving average accuracy of the query set to find the best model.
            accuracy_query_set = 0
            
            accuracy_string = ''
            coef_str = ''
            
            best_value_string = ''
            
            if configs.choose_the_best_model_with_validation_set:
                if flag_evaluate_on_the_query_set_or_validation_split:
                    accuracy_query_set = self._evaluate_a_single_query_set(mini_batch=mini_batch_train)
                    ma.update(accuracy_query_set=accuracy_query_set)
                    accuracy_string = f"M.A. Acc.: {ma['accuracy_query_set']:.2f}%"
                
                    flag_we_found_a_better_model = best_mean_average_accuracy.update(current_value_for_criterion=ma['accuracy_query_set'], episode=ep) and ep != 0
                    
                    best_value_string = f"best M.A. acc: {best_mean_average_accuracy.extremum:.2f}, best ep.: {best_mean_average_accuracy.episode}"
                else:
                    # In this case, we do not calculate the accuracy for each episode. Instead, we calculate the accuracy on the validation split for many episodes after a specific number of episodes.
                    
                    if trigger_report:
                        acc_validation, _ = self.evaluation(dataloader_episodic_validation)
                    
                        flag_we_found_a_better_model = best_validation_accuracy.update(current_value_for_criterion=acc_validation, episode=ep) and ep != 0
                    
                        accuracy_string: str = f", Val. Acc.: {acc_validation:.2f}%"
                        
                    best_value_string = f"best val. acc: {best_validation_accuracy.extremum:.2f}, best val. ep.: {best_validation_accuracy.episode}"
                
                report_string = f"Episode: {ep}/{num_episodes}{coef_str}{accuracy_string}, {best_value_string}, {configs.gpu_memory_usage_string()}, {remaining_time_str}"
            else:
                report_string = f"Episode: {ep}/{num_episodes}{coef_str}, {configs.gpu_memory_usage_string()}, {remaining_time_str}"
            
            trigger_report = trigger_report or flag_we_found_a_better_model
                
            messages_queue.append(report_string)
            
            need_to_be_saved_with_episode_number = True
            
            if flag_we_found_a_better_model:
                if configs.keep_the_old_best_checkpoints:
                    self._save(file_name=f'checkpoint,best,episode={ep}.pth', **save_data_additional)
                    need_to_be_saved_with_episode_number = False
                self._save(file_name='checkpoint,best.pth', **save_data_additional)
                    
                messages_queue.append(f'The parameters are saved at training episode {ep}.')
            
            # We always keep the last model.
            if trigger_report and need_to_be_saved_with_episode_number:
                self._save(file_name=f'checkpoint,episode={ep}.pth', **save_data_additional)
            
            remaining_time_str = eta.calculate(num_finished_tasks=ep)
                
            if trigger_report:
                for msg in messages_queue:
                    configs.logger.info(msg)
            
            our_utils.print_overwrite(report_string)
            
        self._save(file_name='checkpoint,last.pth', **save_data_additional)
            
    def _train_one_episode(
        self,
        mini_batch: MiniBatchContent,
        optimizer: Optimizer = None,
        iterator_pseudo_embeddings: Iterable = None,
    ):
        """
        support_images's shape: [num_support, in_channels, height, width]
        support_labels's shape: [num_support]
        query_images: [num_query, in_channels, height, width]
        """
        # The whole procedure:
        # We generate the prompt with the support set and use them for the query set when they are available.
        
        configs = self.configs
        
        if configs.num_epochs == 0:
            return
        
        self.train(True)
        
        if optimizer is None:       # If we need a new optimizer for each episode.
            optimizer = self._obtain_the_optimizer()
            
            if optimizer is None:       # If there is no learnable parameter.
                return
        
        loader_pseudo_episodes = create_pseudo_episodes_loader_from_an_augmented_episode(mini_batch=mini_batch, num_ways=configs.num_ways)
        
        if configs.loss_function == LossFunctionType.ProtoNet:
            
            for epoch in range(configs.num_epochs):
                for batch in loader_pseudo_episodes:
                    
                    images_support, labels_support, images_query, labels_query = batch
                    
                    images_all = torch.cat([images_support, images_query], dim=0)
                    prompts_all = self._obtain_prompts(num_samples=images_all.shape[0])
                    embeddings_all = self._forward_backbone(images_all, prompts=prompts_all)
                    
                    embeddings_support = embeddings_all[: images_support.shape[0]]
                    embeddings_query = embeddings_all[images_support.shape[0]:]
                    
                    # We consider pseudo novel classes here
                    if configs.use_pseudo_embeddings:
                        results = next(iterator_pseudo_embeddings)
                        
                        results = our_utils.to_device(results, device=configs.device)
                        
                        embeddings_support_generated, labels_support_generated, embeddings_query_generated, labels_query_generated = results
                        
                        labels_support_generated = labels_support_generated.clone() + configs.num_ways
                        labels_query_generated = labels_query_generated.clone() + configs.num_ways
                        
                        embeddings_support_final = torch.cat([embeddings_support, embeddings_support_generated], dim=0)
                        embeddings_query_final = torch.cat([embeddings_query, embeddings_query_generated], dim=0)
                        
                        labels_support_final = torch.cat([labels_support, labels_support_generated], dim=0)
                        labels_query_final = torch.cat([labels_query, labels_query_generated], dim=0)
                    else:
                        embeddings_support_final = embeddings_support
                        embeddings_query_final = embeddings_query
                        labels_support_final = labels_support
                        labels_query_final = labels_query
                    
                    prototypes = self.prototypical_classifier.calculate_prototypes(embeddings=embeddings_support_final, labels=labels_support_final)
                
                    loss = self.prototypical_classifier.calculate_loss(embeddings_query=embeddings_query_final, prototypes=prototypes, labels_query=labels_query_final, temperature=self.temperature)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
        else:
            raise NotImplementedError
        
        optimizer.zero_grad()
        return loss.item()
    
    @torch.no_grad()
    def _evaluate_a_single_query_set(
            self,
            mini_batch: MiniBatchContent,
    ) -> float:
        
        configs = self.configs
        
        self.train(mode=False)
        
        if configs.loss_function == LossFunctionType.ProtoNet:
            # We require all embeddings for evaluation.
            
            prompts = self._obtain_prompts(num_samples=mini_batch.len_all_samples)
            
            image_features = self._forward_backbone(mini_batch.get_all_images(), prompts=prompts)
            
            image_features_support = image_features[:mini_batch.len_support]
            image_features_query = image_features[mini_batch.len_support:]
            
            acc = self.prototypical_classifier.calculate_accuracy(embeddings_support=image_features_support, labels_support=mini_batch.labels_support, embeddings_query=image_features_query, labels_query=mini_batch.labels_query, temperature=self.temperature)
        else:
            raise NotImplementedError
        pass
        
        return acc
    
    def _add_novel_classes_by_rotation_if_required(self, mini_batch: MiniBatchContent):
        configs = self.configs
        
        if configs.use_rotation_based_novel_classes:
            images_support, labels_support = our_utils.augment_by_rotation(images=mini_batch.images_support, labels=mini_batch.labels_support, num_classes=configs.num_ways)
            images_query, labels_query = our_utils.augment_by_rotation(images=mini_batch.images_query, labels=mini_batch.labels_query, num_classes=configs.num_ways)
            
            mini_batch_result = MiniBatchContent(images_support=images_support, labels_support=labels_support, images_query=images_query, labels_query=labels_query)
            
            return mini_batch_result
        else:
            return mini_batch
    
    def evaluation(self, dataloader_episodic=None):
        configs = self.configs
        
        assert configs.phase == Phase.Evaluation or dataloader_episodic is not None
        
        called_directly = dataloader_episodic is None
        
        if called_directly:
            aug = AugmentationType.Default_Test
            dataloader_episodic = loader_episodic(configs=configs, split=Split.TEST, n_episodes=configs.num_episodes_test, augmentation=aug)
        
        accuracy_episodes_list = []
        
        num_episodes = len(dataloader_episodic)
        
        eta = our_utils.ETA(total_tasks=configs.num_episodes_test)
        
        self.save_this_state()
        
        # Training loop
        for ep, data_episode in enumerate(dataloader_episodic):
            mb: MiniBatchContent = self._obtain_subsets(data_episode)
            
            self.train(True)
            
            if called_directly:
                self._reset_learnable_parameters()
                
            else:
                if configs.phase == Phase.EpisodicTrainingOnTheSourceDomain:
                    mb = self._add_novel_classes_by_rotation_if_required(mini_batch=mb)
            
            # Evaluation on the query set
            acc = self._evaluate_a_single_query_set(mini_batch=mb)
            
            accuracy_episodes_list.append(acc)
            
            acc_mean, interval = our_utils.calculate_mean_accuracy_and_confidence_interval(accuracy_episodes_list)
            
            remaining_time_str = eta.calculate(num_finished_tasks=ep)
            
            num_images_and_num_ways_string = ""
            
            if called_directly and (ep % 10 == 0 or ep == configs.num_episodes_test - 1):
                configs.logger.info(f"Episode: {ep}{num_images_and_num_ways_string}, Mean accuracy: {acc_mean:.2f}% ± {interval:.2f}%, {remaining_time_str}, {configs.gpu_memory_usage_string()}")
                
            our_utils.print_overwrite(f"Episode: {ep}/{num_episodes}{num_images_and_num_ways_string}, Mean accuracy: {acc_mean:.2f}% ± {interval:.2f}%, {remaining_time_str}, {configs.gpu_memory_usage_string()}")
        
        self._reset_learnable_parameters()
        self._freeze_or_unfreeze_the_required_components()
        
        return acc_mean, interval
    
    def _initalize_the_promtps(self):
        configs = self.configs
        
        if configs.phase == Phase.CreatingThePseudoSamplesDataset:
            return
        
        if configs._prompts_enabled:
            # prompt_tokens_task_adapted_vision.shape = [num_layers, prompt_length, number_of_all_samples, embed_dim_vision]
            if configs.prompt_type == PromptType.Plain:
                self.prompts_plain = Prompt(chosen_layers=configs.chosen_layers, num_tokens=configs.plain_prompt_length, embed_dim_list=configs.embed_dim_internal, dtype=self.configs.dtype, device=configs.device)
            elif configs.prompt_type in [PromptType.CoalescentProjectionsPrompts, PromptType.AttnScale]:
                use_coalescent_projection = configs.prompt_type == PromptType.CoalescentProjectionsPrompts
                use_scales = configs.prompt_type == PromptType.AttnScale
                
                self.prompts_coalescent_projection = CoalescentProjectionsPrompts(num_heads_list=configs.num_heads_list, embed_dim_list=configs.embed_dim_internal, chosen_layers=configs.chosen_layers, dtype=self.configs.dtype, device=configs.device, use_coalescent_projection=use_coalescent_projection, use_scales=use_scales, attention_map_size_list=configs.attention_map_size_list)
            else:
                raise NotImplementedError
        
    def _obtain_subsets(self, data_episode: tuple | list, remap_classes: bool = True):
        # Mini-Batch's shape = (num_ways, num_support + num_query, num_channels, image_size, image_size)
        
        configs = self.configs
        
        data_episode = our_utils.to_device(data_episode, configs.device)
        
        x_episode, y_episode = data_episode
        
        x_episode = x_episode.to(configs.dtype)
        y_episode = y_episode.to(configs.dtype)
        
        # x_support.shape is (n_ways * n_shots, n_channels, image_size, image_size)
        images_support = x_episode[:, :configs.num_support, :, :, :].contiguous().view(configs.num_ways * configs.num_support,
                                                                            *x_episode.size()[2:])
        # x_query.shape is (n_ways * n_queries, n_channels, image_size, image_size)
        images_query = x_episode[:, configs.num_support:, :, :, :].contiguous().view(configs.num_ways * configs.num_query,
                                                                        *x_episode.size()[2:])
        
        if remap_classes:
            labels_support = torch.arange(configs.num_ways, device=configs.device).repeat_interleave(configs.num_support)
            labels_query = torch.arange(configs.num_ways, device=configs.device).repeat_interleave(configs.num_query)
        else:
            labels_support = y_episode[:, :configs.num_support]
            labels_query = y_episode[:, configs.num_support:]
            
        mini_batch = MiniBatchContent(images_support=images_support, labels_support=labels_support, images_query=images_query, labels_query=labels_query)
        
        return mini_batch
    
    def _forward_backbone(self, images, prompts: PromptsTransfer = None, return_local_features=False):
        # image.shape: [num_samples, in_channels, height, width]
        
        configs = self.configs
        
        if configs.model_type in [ModelType.ViTSmall_DINO]:
            results = self.model.forward(images, prompts_plain_for_chosen_layers=prompts.prompts_plain_dict, prompts_coalescent_projection_for_chosen_layers=prompts.prompts_coalescent_projection_dict, return_local_features=return_local_features)
            
            if return_local_features:
                image_features, local_features = results
            else:
                image_features = results
        else:
            raise NotImplementedError
        
        # image_features.shape = [num_samples, configs.embed_dim_model]
        
        if return_local_features:
            return image_features, local_features
        else:
            return image_features       # image_features.shape = [num_samples, configs.embed_dim_model]
    
    def _obtain_prompts(
        self,
        num_samples: int,
    ):
        
        configs = self.configs
        
        prompts_plain_dict = None
        prompts_coalescent_projection_dict = None
        
        if self.configs._prompts_enabled:
            if configs.prompt_type == PromptType.Plain:
                prompts_plain_dict = self.prompts_plain.expand(number_of_all_samples=num_samples)
            elif configs.prompt_type in [PromptType.CoalescentProjectionsPrompts, PromptType.AttnScale]:
                prompts_coalescent_projection_dict = self.prompts_coalescent_projection.prompts_dict
        
        prompts = PromptsTransfer(prompts_plain_dict=prompts_plain_dict, prompts_coalescent_projection_dict=prompts_coalescent_projection_dict)
        
        return prompts
    
    def _update_the_configs(self):
        """Updates the configurations from the settings of the loaded backbone
        """
        configs = self.configs
        
        configs.chosen_layers = None
        configs.num_heads_list = None
        
        if configs.phase == Phase.CreatingThePseudoSamplesDataset:
            return
        
        if configs.model_type in [ModelType.ViTSmall_DINO]:
            configs.num_layers_model = len(self.model.blocks)
            configs.num_heads_visual = self.model.blocks[0].attn.num_heads
            configs.embed_dim_model_output = self.model.norm.weight.shape[0]   # 384
            configs.embed_dim_internal = [self.model.norm.weight.shape[0]] * configs.num_layers_model   # 384
            configs.num_heads_list = [configs.num_heads_visual] * configs.num_layers_model
            configs.num_layers_visual_encoder = len(self.model.blocks)
            configs.attention_map_size_list = [self.model.pos_embed.shape[1]] * configs.num_layers_visual_encoder
        else:
            raise NotImplementedError
        
        def chosen_layer_type_to_list(chosen_layer_type: ChosenLayersType, num_layers: int):
            if chosen_layer_type == ChosenLayersType.AllLayers:
                result = [i for i in range(num_layers)]
            elif chosen_layer_type == ChosenLayersType.FirstLayer:
                result = [0]
            else:
                raise NotImplementedError
                
            return result
                
        configs.chosen_layers = chosen_layer_type_to_list(chosen_layer_type=configs.chosen_layers_type, num_layers=configs.num_layers_model)

    def train(self, mode: bool = True):
        
        super().train(mode)
        
        for attribute_str in dir(self):
            # if hasattr(self, attribute_str):
            component: nn.Module = getattr(self, attribute_str)
            
            if component is not None and isinstance(component, nn.Module):
                component.train(mode=mode)
        
    @torch.no_grad()
    def _reset_learnable_parameters(self):
        for attribute_str in self.initial_states.data.keys():
            attribute: nn.Module = getattr(self, attribute_str)
            
            state = self.initial_states.data[attribute_str]
            
            if attribute is not None and state is not None:
                if type(attribute) is nn.Parameter:
                    attribute.data = deepcopy(state)
                    attribute.grad = None
                else:
                    if attribute_str == 'model' and self.configs.lr_model == 0:
                        continue
                    attribute.load_state_dict(deepcopy(state))
                    attribute.zero_grad()
        
        self._freeze_or_unfreeze_the_required_components()
            
    def _freeze_or_unfreeze_the_required_components(self):
        
        configs = self.configs
        
        def it_is_not_learnable(model):
            return model is None or type(model) in [int, float, list, dict]
        
        def freeze_or_unfreeze_parameters(model, requires_grad: bool):
            if it_is_not_learnable(model):
                return
            if isinstance(model, nn.Parameter):
                model.requires_grad = requires_grad
            else:
                for param in model.parameters():
                    if hasattr(param, 'requires_grad'):
                        param.requires_grad = requires_grad
                
        def freeze_or_unfreeze_with_exceptions(module: nn.Module, requires_grad: bool, excp_substring_list: list):
            if it_is_not_learnable(module):
                return
            for name, param in module.named_parameters():
                for substr in excp_substring_list:
                    if substr not in name and hasattr(param, 'requires_grad'):
                        param.requires_grad = requires_grad
        
        def freeze_or_unfreeze_with_substring(module: nn.Module, requires_grad: bool, substring_list: list):
            if it_is_not_learnable(module):
                return
            for name, param in module.named_parameters():
                for substr in substring_list:
                    if substr in name and hasattr(param, 'requires_grad'):
                        param.requires_grad = requires_grad
                        
        def freeze_or_unfreeze_with_type(model: nn.Module, requires_grad: bool, types_list: list):
            if it_is_not_learnable(model):
                return
            for module in model.modules():
                if type(module) in types_list:
                    for param in module.parameters():
                        if hasattr(param, 'requires_grad'):
                            param.requires_grad = requires_grad

        freeze_or_unfreeze_parameters(model=self.model, requires_grad=configs.lr_model > 0.0)
        
        freeze_or_unfreeze_parameters(model=self.prompts_plain, requires_grad=configs.lr_prompts > 0.0)
        
        freeze_or_unfreeze_parameters(model=self.prompts_coalescent_projection, requires_grad=configs.lr_prompts > 0.0)
        
        freeze_or_unfreeze_parameters(model=self.temperature, requires_grad=configs.lr_temperature > 0.0)
        
    def _obtain_the_optimizer(self, **other_temporary_components):
        
        configs = self.configs
        
        def get_params_groups(model: nn.Module, name_model: str, lr=-1, force_considering_as_non_reqularized=False):
            if model is None or lr == 0:
                return []
            regularized = []
            not_regularized = []
            
            if isinstance(model, nn.Parameter):
                not_regularized.append(model)
            else:
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    # we do not regularize biases nor Norm parameters
                    if name.endswith(".bias") or len(param.shape) == 1 or param.numel() or force_considering_as_non_reqularized:
                        not_regularized.append(param)
                    else:
                        regularized.append(param)
            
            regularized_dict = {'params': regularized, 'name': name_model + ' regularized'}
            not_regularized_dict = {'params': not_regularized, 'weight_decay': 0., 'name': name_model + ' not_regularized'}
            
            if lr != -1:
                regularized_dict['lr'] = lr
                not_regularized_dict['lr'] = lr
            else:
                raise NotImplementedError
                
            result = []
            if len(regularized_dict['params']) > 0:
                result.append(regularized_dict)
            
            if len(not_regularized_dict['params']) > 0:
                result.append(not_regularized_dict)
            
            return result
        
        params_all = []
        
        if configs.lr_model > 0.0:
            params_all += get_params_groups(self.model, lr=configs.lr_model, name_model='vision_encoder', force_considering_as_non_reqularized=False)
            
            self._model_is_modified = True
        
        if configs._prompts_enabled:
            if configs.prompt_type == PromptType.Plain:
                params_all += get_params_groups(self.prompts_plain, lr=configs.lr_prompts, name_model='prompts_plain', force_considering_as_non_reqularized=True)
            if configs.prompt_type in [PromptType.CoalescentProjectionsPrompts, PromptType.AttnScale]:
                params_all += get_params_groups(self.prompts_coalescent_projection, lr=configs.lr_prompts, name_model='prompts_coalescent_projection', force_considering_as_non_reqularized=True)      # force_considering_as_non_reqularized=False
        
        if configs.lr_temperature > 0.0:
            params_all += get_params_groups(self.temperature, lr=configs.lr_temperature, name_model='temperature', force_considering_as_non_reqularized=True)
            self._temperature_is_modified = True        # Its state must be saved!
        
        for component_name, component in other_temporary_components.items():
            params_all += get_params_groups(component, lr=configs.lr_default, name_model=component_name)
            
        if not self.flag_number_of_parameters_is_shown:
            num_parameters = 0
            
            for param_list1 in params_all:
                num_parameters_comp = 0
                
                for p in param_list1['params']:
                    if p.requires_grad:
                        num_parameters_comp += p.numel()
            
                num_parameters += num_parameters_comp
                configs.logger.info(f"Number of learnable parameters of {param_list1['name']}: {num_parameters_comp}")
            
            configs.logger.info(f'Total number of learnable parameters: {num_parameters}')
        
        self.flag_number_of_parameters_is_shown = True
            
        optimizer = None
        
        if len(params_all) > 0:
        
            if configs.optimizer_name == 'SGD':
                optimizer = torch.optim.SGD(
                    lr=configs.lr_default,
                    params=params_all,
                    momentum=configs.momentum,
                    dampening=configs.dampening,
                    weight_decay=configs.weight_decay
                )
            elif configs.optimizer_name == 'Adam':
                optimizer = torch.optim.Adam(
                    lr=configs.lr_default,
                    params=params_all,
                    betas=(configs.momentum, configs.momentum2),
                    weight_decay=configs.weight_decay,
                    eps=1e-4,
                )
            elif configs.optimizer_name == 'AdamW':
                optimizer = torch.optim.AdamW(
                    lr=configs.lr_default,
                    params=params_all,
                    betas=(configs.momentum, configs.momentum2),
                    weight_decay=configs.weight_decay,
                    eps=1e-4,
                )
            else:
                raise NotImplementedError
        
        return optimizer
    
    def _save(self, file_name: str, **kwargs):
        configs = self.configs
        states = {}
        
        for attribute_str in dir(self):
            if hasattr(self, attribute_str):
                component: nn.Module = getattr(self, attribute_str)
                
                if component is not None and (isinstance(component, nn.Module) or isinstance(component, nn.Parameter)) and type(component) in self._list_of_datatypes_to_be_saved_or_loaded:
                    if type(component) is nn.Parameter:
                        states[attribute_str] = component.data.detach().clone()
                    else:
                        states[attribute_str] = component.state_dict()
        
        for k, v in kwargs.items():
            states[k] = v
        
        if self._temperature_is_modified:
            states['temperature'] = self.temperature
            
        if configs.lr_model > 0.0:
            states['model'] = self.model.state_dict()
            
        torch.save(states, os.path.join(configs.output_dir_time_stamped, file_name))
    
    def _load(self):
        configs = self.configs
        
        path = os.path.join(configs.current_working_directory, configs.checkpoint)
        
        if configs.checkpoint is not None and os.path.isfile(path):
            if os.path.exists(path):
                states = torch.load(path, map_location=configs.device, weights_only=False)
                
                for attribute_str in states.keys():
                    if hasattr(self, attribute_str):
                        component: nn.Module = getattr(self, attribute_str)
                        
                        flag = True
                        
                        if component is not None and (isinstance(component, nn.Module) or isinstance(component, nn.Parameter)) and type(component) in self._list_of_datatypes_to_be_saved_or_loaded + [VisionTransformer] and attribute_str in states:
                            
                            if type(component) is nn.Parameter:
                                component.data = deepcopy(states[attribute_str].data)
                                if component.numel() == 1:
                                    configs.logger.info(f'{attribute_str} = {component.item()} is loaded.')
                                    flag = False
                            else:
                                component.load_state_dict(states[attribute_str], strict=True)
                            
                            if flag:
                                configs.logger.info(f'{attribute_str} is loaded.')
                                
                if 'temperature' in states:
                    self._temperature_is_modified = True
            else:
                configs.logger.info(f'Error: The checkpoint file "{configs.checkpoint}" cannot be loaded!')
                exit(1)
        else:
            configs.logger.info('No checkpoint is provided!')
            time.sleep(3)
