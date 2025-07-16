from enum import Enum


class ModelType(Enum):
    Disabled = 1
    ViTSmall_DINO = 2
    

class Phase(Enum):
    EpisodicTrainingOnTheSourceDomain = 1
    Evaluation = 2
    CreatingThePseudoSamplesDataset = 3


class LossFunctionType(Enum):
    ProtoNet = 1
    
    
class PromptType(Enum):
    Disabled = 1
    Plain = 2
    CoalescentProjectionsPrompts = 3
    AttnScale = 4
    
    
class TemperatureVariableForCosineDistance(Enum):
    NotDefined = 1
    One = 2
    NewTensor = 3    # When it is available.
    
    
class DatasetNames(Enum):
    Nothing = 1
    MiniImageNet = 2
    TieredImageNet = 3
    ChestX = 4
    ISIC = 5
    EuroSAT = 6
    CropDiseases = 7


class AugmentationType(Enum):
    # Equivalent of each dataset
    Nothing = 1
    MiniImageNet = 2
    TieredImageNet = 3
    
    Default_Train = 10
    Default_Test = 11
    Resize = 13
    ToTensor = 14
    

class ChosenLayersType(Enum):
    FirstLayer = 1
    AllLayers = 2


class DistanceFunction(Enum):
    Euclidean = 1
    CosineSimilarity = 2
    L1 = 3


class InitializationType(Enum):
    Normal = 1
    Zeros = 2
    Uniform = 3
    Kaiming = 4
    AlmostDiagonal = 5
    Diagonal = 6


class Split(Enum):
    TRAIN = 1
    VALID = 3
    TEST = 4
    ALL = 5
