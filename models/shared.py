import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import Tensor as T
from our_utils import calculate_accuracy
from new_types import InitializationType, DistanceFunction
from torch.nn.init import trunc_normal_
import our_utils as our_utils


def initialize_a_tensor(dimensions: list | tuple, initialization: InitializationType, device, dtype, std: float = 0.02):
    var = torch.zeros(*dimensions, dtype=dtype, device=device)
            
    if initialization == InitializationType.Normal:
        var = trunc_normal_(var, std=std)
    elif initialization == InitializationType.Kaiming:
        var = nn.init.kaiming_normal_(var)
    elif initialization == InitializationType.Uniform:
        var = nn.init.uniform_(var, -0.08, 0.08)
    elif initialization in [InitializationType.AlmostDiagonal, InitializationType.Diagonal]:
        if initialization == InitializationType.AlmostDiagonal:
            var = trunc_normal_(var, std=std)
        
        if len(dimensions) == 2:
            var.fill_diagonal_(1.0)
        elif len(dimensions) == 3:
            for head_id in range(dimensions[0]):
                var[head_id].fill_diagonal_(1)
    else:
        raise NotImplementedError
        
    var = nn.Parameter(var)
        
    return var


class Prompt(nn.Module):
    def __init__(self,
                 num_tokens: int,
                 chosen_layers: list | tuple,
                 embed_dim_list: list | tuple,
                 dtype,
                 device,
                 initialization: InitializationType = InitializationType.Normal,
                 std: float = 0.02
                 ):
        super().__init__()
        
        assert num_tokens > 0 and len(chosen_layers) > 0 and len(embed_dim_list) > 0
        
        self.num_tokens = num_tokens
        self.chosen_layers = chosen_layers
        self.dtype = dtype
        self.device = device
        self.initialization = initialization
        self.std = std
        self.embed_dim_list = embed_dim_list
        
        assert type(embed_dim_list) in [list, tuple]
        
        self.prompt_tokens = nn.ParameterDict()
        
        for layer_number in chosen_layers:
            
            prompts_this_layer = initialize_a_tensor([num_tokens, 1, embed_dim_list[layer_number]], dtype=dtype, device=device, std=std, initialization=initialization)
            
            self.prompt_tokens[str(layer_number)] = prompts_this_layer
            
        self.mean_prompt_tokens: nn.Parameter = None
        
    def expand(self, number_of_all_samples):
        prompts_dict = {}
        
        for layer_number in self.chosen_layers:
            prompts_dict[str(layer_number)] = self.prompt_tokens[str(layer_number)].expand(-1, number_of_all_samples, -1)
        
        return prompts_dict
    
    
def obtain_prompts_with_layer_id(prompts_dict: dict, layer_id: int):
    key_coalescent_projection = 'c,' + str(layer_id)
    key_scales = 's,' + str(layer_id)
    
    coalescent_projections_current_layer = None
    scales_current_layer = None
    
    if prompts_dict is not None:
        if key_coalescent_projection in prompts_dict.keys():
            coalescent_projections_current_layer = prompts_dict[key_coalescent_projection]     # [num_heads, dim_head, dim_head]
        
        if key_scales in prompts_dict.keys():
            scales_current_layer = prompts_dict[key_scales]   # [num_heads, window_size, window_size]
            
    return coalescent_projections_current_layer, scales_current_layer
    

class CoalescentProjectionsPrompts(nn.Module):
    def __init__(self,
                 num_heads_list: list | tuple,
                 embed_dim_list: list | tuple,
                 chosen_layers: list | tuple,
                 dtype,
                 device,
                 std: float = 0.02,
                 use_coalescent_projection: bool = True,
                 use_scales: bool = False,
                 attention_map_size_list: list = [],
                 initialization: InitializationType = InitializationType.AlmostDiagonal,
                 ):
        super().__init__()
        
        self.num_heads_list = num_heads_list
        self.chosen_layers = chosen_layers
        self.dtype = dtype
        self.device = device
        self.std = std
        self.embed_dim_list = embed_dim_list
        self.initialization = initialization
        self.use_coalescent_projection = use_coalescent_projection
        self.use_scales = use_scales
        self.attention_map_size_list = attention_map_size_list
        
        assert type(embed_dim_list) in [list, tuple]
        assert not use_scales or (len(attention_map_size_list) > 0)
        
        self.prompts_dict = nn.ParameterDict()
        
        for layer_number in chosen_layers:
            
            num_heads = num_heads_list[layer_number]
            dim_head = embed_dim_list[layer_number] // num_heads
            attention_map_size = attention_map_size_list[layer_number]
            
            if use_coalescent_projection:
                self.prompts_dict['c,' + str(layer_number)] = initialize_a_tensor([num_heads, dim_head, dim_head], std=std, initialization=initialization, dtype=dtype, device=device)
            
            if use_scales:
                self.prompts_dict['s,' + str(layer_number)] = nn.Parameter(torch.ones(num_heads, attention_map_size, attention_map_size, dtype=dtype, device=device))
                
        assert len(self.prompts_dict) > 0
        

class PromptsTransfer:
    def __init__(self, prompts_plain_dict: dict, prompts_coalescent_projection_dict: dict):
        
        """This object is just to facilitate the transfer of all prompts
        """
        
        self.prompts_plain_dict = prompts_plain_dict
        self.prompts_coalescent_projection_dict = prompts_coalescent_projection_dict


class LearnableClassNames(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        embed_dim: int,
        all_class_names_list: list,
        dtype,
        device,
        initialization: InitializationType = InitializationType.Normal,
        std: float = 0.02,
    ):
        super().__init__()
        
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.all_class_names_list = all_class_names_list
        self.std = std
        self.dtype = dtype
        self.device = device
        self.initialization = initialization
        
        if num_tokens == 0:
            return
        
        self.content = nn.ParameterDict()
        
        self.positional_embeddings = initialize_a_tensor([num_tokens, 1, embed_dim], dtype=dtype, device=device, std=std, initialization=initialization)
    
        for name in all_class_names_list:
            self.content[name] = initialize_a_tensor([num_tokens, 1, embed_dim], dtype=dtype, device=device, std=std, initialization=initialization)
            
    def get_class_names_prompts_from_names(self, class_names_list: list[str]):
        if self.num_tokens == 0:
            return None
        
        class_names_tensors_list = []
        
        for names in class_names_list:
            class_names_tensors_list.append(self.content[names])
            
        class_names_tensor = torch.cat(class_names_tensors_list, dim=1)
        
        number_of_samples = len(class_names_list)
        
        result = class_names_tensor + self.positional_embeddings.expand(-1, number_of_samples, -1)
        
        return result

    
class MiniBatchContent:
    def __init__(self,
                 images_support: T,
                 labels_support: T,
                 images_query: T,
                 labels_query: T,
                 ):
        
        self.images_support = images_support.clone()
        self.labels_support = labels_support.clone()
        self.images_query = images_query
        self.labels_query = labels_query
        
        self.len_support = self.images_support.shape[0]
        self.len_query = self.images_query.shape[0]
        self.len_all_samples = self.len_support + self.len_query
        
    def get_all_images(self):
        return torch.cat([self.images_support, self.images_query], dim=0)
    
    def get_all_labels(self):
        return torch.cat([self.labels_support, self.labels_query], dim=0)
    
    def get_num_ways(self):
        return self.labels_support.max() + 1
    
    
class IdentityAsAModule(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, x):
        return x


class PrototypicalClassifier(nn.Module):
    def __init__(
        self,
        distance_function: DistanceFunction = DistanceFunction.CosineSimilarity
    ):
        super().__init__()
        self.distance_function = distance_function

    def calculate_loss(
        self,
        embeddings_query: T,
        prototypes: T,
        labels_query: torch.LongTensor,
        temperature,
    ):
        """
        embeddings_support: [num_support, embed_dim]
        labels_support: [num_support]
        embeddings_query: [num_query, embed_dim]
        labels_query: [num_query]
        """

        # prototypes = self.calculate_prototypes(embeddings=embeddings_support, labels=labels_support)
        
        labels_query_remapped = our_utils.remap_the_labels_from_zeros(labels_query)
        
        if self.distance_function == DistanceFunction.CosineSimilarity:
            cosine_similarities, _ = self.cosine_similarity(embeddings_query, prototypes, temperature=temperature)   # One means the most similarity
            
            # Labels are remapped to the range of from zero to (number_of_classes - 1) for cross-entropy loss
            loss = F.cross_entropy(cosine_similarities, labels_query_remapped)
        
        elif self.distance_function != DistanceFunction.Euclidean:
            distances = torch.cdist(embeddings_query, prototypes, p=2.0)
            
            logits = -distances
            
            loss = F.cross_entropy(logits, labels_query_remapped)
        
        return loss
    
    def calculate_loss_aligned_prototypes(
        self,
        embeddings_support: T,
        embeddings_support_aligned: T,
        labels_support: torch.LongTensor,
        embeddings_query: T,
        labels_query: torch.LongTensor,
        alignment_coef: float,
        temperature
    ):
        """
        embeddings_support: [num_support, embed_dim]
        labels_support: [num_support]
        embeddings_query: [num_query, embed_dim]
        labels_query: [num_query]
        """
        
        prototypes = self.calculate_prototypes(embeddings=embeddings_support, labels=labels_support)
            
        prototypes_aligned = self.calculate_prototypes(embeddings=embeddings_support_aligned, labels=labels_support)
        
        prototypes_final = self.calculate_weighted_prototypes(prototypes=prototypes, prototypes_aligned=prototypes_aligned, coef=alignment_coef)
            
        if self.distance_function == DistanceFunction.CosineSimilarity:
            
            cosine_similarity, _ = self.cosine_similarity(embeddings_query, prototypes_final, temperature=temperature)   # One means the most similarity
            
            # Labels are remapped to the range of from zero to (number_of_classes - 1) for cross-entropy loss
            labels_query_remapped = our_utils.remap_the_labels_from_zeros(labels_query)
            
            logits = cosine_similarity - 1.0
            loss = F.cross_entropy(logits, labels_query_remapped)
        else:
            distances = torch.cdist(embeddings_query, prototypes, p=2.0)
            
            log_p_y = F.log_softmax(-distances, dim=1)
            
            loss = -log_p_y.gather(1, labels_query.unsqueeze(1)).mean()
        
        return loss
    
    def accuracy_weighted_prototypes(self, prototypes: T, prototypes_aligned: T, features_query: T, labels_query: T, coef: float, temperature):
        prototypes_final = self.calculate_weighted_prototypes(prototypes=prototypes, prototypes_aligned=prototypes_aligned, coef=coef)
        
        predictions = self.predict(features=features_query, prototypes=prototypes_final, temperature=temperature)
        
        acc = calculate_accuracy(predictions=predictions, real_labels=labels_query)
        
        return acc
    
    def calculate_weighted_prototypes(self, prototypes: T, prototypes_aligned: T, coef: float):
        prototypes_final = coef * prototypes + (1.0 - coef) * prototypes_aligned
        return prototypes_final
    
    @staticmethod
    def calculate_prototypes(embeddings: T, labels: T):
        unique_labels = torch.unique(labels)
        num_classes = unique_labels.max() + 1
        
        assert len(unique_labels) == num_classes
        
        labels_one_hot_transposed = F.one_hot(labels, num_classes=num_classes).T.to(embeddings.dtype)
        prototypes = (labels_one_hot_transposed @ embeddings) / labels_one_hot_transposed.sum(dim=1, keepdim=True)
        return prototypes   # [num_classes, dim_embed]
    
    def calculate_accuracy(
        self,
        embeddings_support: T,
        labels_support: torch.LongTensor,
        embeddings_query: T,
        labels_query: torch.LongTensor,
        temperature
    ):
        
        prototypes = self.calculate_prototypes(embeddings=embeddings_support, labels=labels_support)
        
        return self.calculate_accuracy_given_prototypes(prototypes=prototypes, embeddings_query=embeddings_query, labels_query=labels_query, temperature=temperature)
        
    def calculate_accuracy_given_prototypes(
        self,
        prototypes: T,
        embeddings_query: T,
        labels_query: torch.LongTensor,
        temperature
    ):
        labels_query_predicted = self.predict(embeddings_query, prototypes, temperature=temperature)
        
        labels_query_remapped = our_utils.remap_the_labels_from_zeros(labels_query)
        
        acc = calculate_accuracy(predictions=labels_query_predicted, real_labels=labels_query_remapped)
        
        return acc
    
    def predict(self, features: T, prototypes: T, temperature, normalize: bool = True):
        if self.distance_function == DistanceFunction.CosineSimilarity:
            logits, _ = self.cosine_similarity(features, prototypes, normalize=normalize, temperature=temperature)
            predictions = torch.argmax(logits, dim=-1)
        elif self.distance_function == DistanceFunction.Euclidean:
            distances = torch.cdist(features, prototypes)
            predictions = torch.argmin(distances, dim=-1)
        elif self.distance_function == DistanceFunction.L1:
            distances = torch.cdist(features, prototypes, p=1.0)
            predictions = torch.argmin(distances, dim=-1)
        
        return predictions
    
    def cosine_similarity(self, features_1: T, features_2: T, temperature, normalize: bool = True):
        
        # Be careful at modifying this method because the calculations of our method depends on it.
        assert 1 <= len(features_1.shape) <= 2 and 1 <= len(features_2.shape) <= 2
        
        if len(features_1.shape) == 1:
            features_1.unsqueeze(0)
            
        if len(features_2.shape) == 1:
            features_2.unsqueeze(0)
        
        if isinstance(temperature, T):
            temperature_exp = temperature.exp()
        else:
            temperature_exp = np.exp(temperature)
        
        if normalize:
            features_1_norm = F.normalize(features_1, dim=-1)
            features_2_norm = F.normalize(features_2, dim=-1)
            logits_features_1_per_feature_2 = temperature_exp * features_1_norm @ features_2_norm.t()
        else:
            logits_features_1_per_feature_2 = temperature_exp * features_1 @ features_2.t()
        
        logits_features_2_per_feature_1 = logits_features_1_per_feature_2.t()
        return logits_features_1_per_feature_2, logits_features_2_per_feature_1
    
    # Symmetric InfoNCE loss
    def contrastive_loss(self, features_1: T, features_2: T, temperature, normalize: True):
        logits_features_1_per_feature_2, logits_features_2_per_feature_1 = self.cosine_similarity(features_1, features_2, normalize=normalize, temperature=temperature)
        
        assert features_1.shape[0] == features_2.shape[0]
        
        num_samples = features_1.shape[0]
        
        labels_constrastive = torch.arange(num_samples, device=features_1.device, dtype=torch.long)
                    
        loss = (F.cross_entropy(logits_features_1_per_feature_2, labels_constrastive) + F.cross_entropy(logits_features_2_per_feature_1, labels_constrastive)) / 2.0
        
        return loss
