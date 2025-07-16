import torch
import random
import torch.nn as nn
import numpy as np
import time
import torch.distributed as dist
import collections
import datetime
from collections import defaultdict, deque
import logging
from torch import Tensor as T
import argparse
import shutil
import inspect
from contextlib import ContextDecorator
from types import FrameType
from typing import Iterable, Dict, Any, List
from torch.distributions import MultivariateNormal
import einops


def make_pair(x):
    if not isinstance(x, tuple) and not isinstance(x, list):
        x = [x, x]
    return x


def print_overwrite(text):
    print(" " * shutil.get_terminal_size().columns, end='\r')
    print(text, end='\r')


class Stopwatch:
    """
    Stopwatch computes the time between start and stop.
    Then we can add time to the total_elapsed_time dictionary by watch name.
    """
    def __init__(self, keys: list = None):
        if keys is None:
            keys = []
        self._start_time = {k: time.time() for k in keys}

    def reset(self, key):
        self._start_time[key] = time.time()

    def elapsed_time(self, key):
        if key in self._start_time:
            return time.time() - self._start_time[key]

        self.reset(key)
        return 0.0

    @staticmethod
    def convert_to_hours_minutes(time_in_seconds: float) -> str:
        time_in_seconds = int(time_in_seconds)
        days = time_in_seconds // (24 * 3600)
        hours = (time_in_seconds % (24 * 3600)) // 3600
        minutes = (time_in_seconds % 3600) // 60
        seconds = time_in_seconds % 60

        def plural(x):
            if x != 1:
                return 's'
            return ''

        res_list = []

        if days > 0:
            res_list.append(f"{days} day{plural(days)}")
        if hours > 0:
            res_list.append(f"{hours} hour{plural(hours)}")
        if minutes > 0:
            res_list.append(f"{minutes} minute{plural(minutes)}")
        res_list.append(f"{seconds} second{plural(seconds)}")

        if len(res_list) == 1:
            return res_list[0]
        elif len(res_list) == 2:
            return ' and '.join(res_list)
        else:
            res = ', '.join(res_list[:-1]) + f', and {res_list[-1]}'
            
        return res

    def elapsed_time_in_hours_minutes(self, key):
        return self.convert_to_hours_minutes(self.elapsed_time(key))
    
    def calculate_estimate_remaining_time(self, key, total_tasks, num_finished_tasks):
        total_time = self.elapsed_time(key)
        remaining_time_str = estimated_remaining_time_string(total_time=total_time, total_tasks=total_tasks, num_finished_tasks=num_finished_tasks)
        return remaining_time_str

    def __getitem__(self, name):
        return self.elapsed_time(name)

    def __getattr__(self, name: str):
        return self.elapsed_time(name)


class MovingAverageDict:
    def __init__(self, capacity, logger=None):
        self.capacity = capacity
        self.meters: dict[str, _MovingAverage] = {}
        self.logger = logger
        self.logging_method = print if logger is None else logger.info

    def __getitem__(self, key):
        if key in self.meters:
            return self.meters[key].calculate()
        msg = f"Error: You didn't define or add a value to the {key} key!"
        if self.logger is not None:
            self.logger.exception(msg)
        raise Exception(msg)

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))

            if k not in self.meters:
                self.meters[k] = _MovingAverage(self.capacity)
            self.meters[k].update(v)

    def reset_all(self):
        for meter in self.meters.values():
            meter.reset()

    def display(self, logger=None):
        for key, val in self.meters.items():
            output = f"Average {key} for the last {val.count} iterations: {val.calculate()}"
            self.logging_method(output)


class _MovingAverage:
    def __init__(self, capacity):
        self.capacity = capacity
        self.array = np.zeros(self.capacity)
        self.ind = 0
        self.count = 0
        self.sum = 0.0

    def update(self, x):
        self.sum += x - self.array[self.ind]
        self.array[self.ind] = x
        self.ind = (self.ind + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def calculate(self):
        return self.sum / self.count

    def reset(self):
        self.array = np.zeros(self.capacity)
        self.ind = 0
        self.count = 0
        self.sum = 0

    
class AverageAccuracyCalculator:
    def __init__(self):
        self.count = 0
        self.sum = 0.0

    def update(self, labels_inferenced: T, labels_real: T):
        self.sum += ((labels_inferenced == labels_real).float()).sum().item()
        self.count += len(labels_real) * 1.0

    def calculate(self):
        return 100.0 * self.sum / self.count

    
def estimated_remaining_time_string(total_time, total_tasks, num_finished_tasks: float):
    num_finished_tasks_from_one = num_finished_tasks + 1.0
    ert = (total_tasks - num_finished_tasks_from_one) * total_time / num_finished_tasks_from_one
    res = "ETA: %s" % Stopwatch.convert_to_hours_minutes(ert)
    return res


def set_seed(seed):
    """Sets the seed of random number generators to the predefined seed number for reproducibility.
    """
    # torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)


def get_root_logger(logger_name='FSCIL',
                    log_level=logging.INFO,
                    log_file=None):
   
    logger = logging.getLogger(logger_name)
    # if the logger has been initialized, just return it
    if logger.hasHandlers():
        return logger

    format_str = '%(asctime)s:%(levelname)s:%(name)s:%(lineno)d: %(message)s'
    logging.basicConfig(format=format_str, level=log_level)
    rank, _ = 0, 1
    if rank != 0:
        logger.setLevel('ERROR')
    elif log_file is not None:
        file_handler = logging.FileHandler(log_file, 'w')
        file_handler.setFormatter(logging.Formatter(format_str))
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)

    return logger


class BestResult:
    def __init__(self, max_or_min_mode: str, worst_case_value: float = None, **other_attributes_worse_case_values) -> None:       # patience=-1
        assert max_or_min_mode in ['max', 'min']
        self.max_or_min = max_or_min_mode
        
        if worst_case_value is None:
            self.extremum  = -1e6 if self.max_or_min else 1e-6
        else:
            self.extremum = worst_case_value
            
        self.all_new_attributes = set()
        
        for k, v in other_attributes_worse_case_values.items():
            setattr(self, k, v)
            self.all_new_attributes.add(k)
            
    def update(self, current_value_for_criterion: float, **other_attributes_and_their_values):
        
        updated = False
        
        if self.extremum is None:
            updated = True
        elif self.max_or_min == 'max' and current_value_for_criterion >= self.extremum:
            updated = True
        elif self.max_or_min == 'min' and current_value_for_criterion <= self.extremum:
            updated = True
            
        if updated:
            self.extremum = current_value_for_criterion
            
            for k, v in other_attributes_and_their_values.items():
                setattr(self, k, v)
                self.all_new_attributes.add(k)
        
        return updated
    
    def best_values(self) -> dict[str, float]:
        results: dict[str, float] = {'extremum': self.extremum}
        
        for k in self.all_new_attributes:
            results[k] = getattr(self, k)
            
        return results


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    
    def __init__(self, patience: int = 300, verbose: bool = False, delta: float = 0.0, checkpoint_prefix: str = '.pt'):
        """
        Args:
            patience (int): How many epochs to wait after last time validation loss improved.
                            Default: 300
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                           Default: 0.0
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.checkpoint_prefix = checkpoint_prefix

    def __call__(self, val_loss: float, model, epoch):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss=val_loss, model=model, epoch=epoch)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, epoch: int):
        '''Saves model when validation loss decreases.'''
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), f"{self.path},epoch={epoch}.pt")
        self.val_loss_min = val_loss


def print_attributes(an_object):
        
    print('-' * 50)
    print('Settings:')
    
    attributes = dir(an_object)
    k: str = ''
    for k in attributes:
        if k.startswith('_'):
            continue
        v = getattr(an_object, k)
        printable = False
        
        for t in [str, int, float, bool, list, dict, set]:
            if isinstance(v, t):
                printable = True
        
        if printable:
            print(f"{k}: {v}")
    
    print('-' * 50)
    pass


# From the P>M>F repository {
def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def to_device(input: list | tuple | str | int | float, device):
    if torch.is_tensor(input):
        return input.to(device=device, non_blocking=True)
    elif isinstance(input, str) or isinstance(input, int) or isinstance(input, float) or input is None:
        return input
    elif isinstance(input, collections.abc.Mapping):
        return {k: to_device(sample, device=device) for k, sample in input.items()}
    elif isinstance(input, collections.abc.Sequence):
        return [to_device(sample, device=device) for sample in input]
    else:
        raise TypeError("Input must contain tensor, dict or list, found {type(input)}")
    

class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, T):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))
        
# From the P>M>F repository }


def get_time_str(add_time: bool = True):
    my_str = 'Date_%Y-%m-%d'
    if add_time:
        my_str += ',Time_%H-%M-%S'
    return time.strftime(my_str, time.localtime())


def highlighted_message(message: str, max_length: int = 60):
    assert len(message) < max_length - 4
    margin = max_length - 4 - len(message) // 2   # :)
    result = '-' * margin + ' ' + message + ' ' + '-' * margin
    return result


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--settings_file', type=str, default='', required=True,
                        help='The path to the JSON file for settings.')

    args = parser.parse_args()
    return args


class ETA:
    def __init__(self, total_tasks: int):
        """Estimated remaining time

        Args:
            total_tasks (int): Total tasks to be performed
        """
        self.stopwatch = Stopwatch(['total'])
        self.total_tasks = total_tasks
        
    def calculate(self, num_finished_tasks: int) -> str:
        
        result = self.stopwatch.calculate_estimate_remaining_time(key='total', total_tasks=self.total_tasks, num_finished_tasks=num_finished_tasks)
        
        return result
    
    def reset(self):
        self.stopwatch.reset('total')


@torch.no_grad
def calculate_mean_accuracy_and_confidence_interval(accuracies_list: list):
    accuracies_tensor = torch.tensor(accuracies_list)
    acc_mean = accuracies_tensor.mean()
    acc_std = accuracies_tensor.std() if len(accuracies_list) > 1 else 0.0
    # num_episodes = len(accuracy_episodes_list_np)
    count = len(accuracies_list)
    confidence_interval = 1.96 * acc_std / np.sqrt(count)
    return acc_mean.item(), confidence_interval.item()


def calculate_accuracy(predictions: T, real_labels: T):
    return ((predictions == real_labels).float()).mean().item() * 100.0


def calculate_unique_class_names(label_names: list[str]):
    num_unique_classes = len(list(set(label_names)))
    unique_class_names = []
    # class_name_to_class_id: dict[str, int] = {}
    seen_classes = set()
    
    for i in range(len(label_names)):
        name = label_names[i]
        
        if name not in seen_classes:
            unique_class_names.append(name)
        seen_classes.add(name)
        
        # class_name_to_class_id[name] = label_names[i]
        if len(seen_classes) == num_unique_classes:
            break
        
    return unique_class_names


def get_object_name(obj):
    for name, value in globals().items():
        if value is obj:
            return name
    
    
def _collect_modules(frame: FrameType) -> List[nn.Module]:
    
    def obtain_nn_modules_recursively(obj, depth=0):
        if obj is None or depth > 5:
            return []
        elif isinstance(obj, nn.Module):
            return [obj]
        elif isinstance(obj, Iterable):
            modules_list = []
            
            for obj_sub in obj:
                modules_list += obtain_nn_modules_recursively(obj=obj_sub, depth=depth + 1)
                
            return modules_list
        else:
            return []
    
    modules_list = []
    
    for obj in frame.f_locals.values():
        modules_list += obtain_nn_modules_recursively(obj)
    
    return modules_list


class train_mode_temporary(ContextDecorator):
    def __init__(self, desired_mode: bool):
        super().__init__()
        
        self._desired_mode = desired_mode
        self._previous: Dict[nn.Module, bool] = {}
        
    def __enter__(self):
        caller = inspect.currentframe().f_back
        modules = _collect_modules(caller)
        
        for m in modules:
            self._previous[m] = m.training
            m.train(self._desired_mode)
        
        return self
    
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any):
        
        for m, prev in self._previous.items():
            m.train(prev)
        return False        # For exceptions
    
    def __call__(self, func):
        # return super().__call__(func)
        def wrapper(*args, **kwargs):
            with self.__class__(desired_mode=self._desired_mode):
                return func(*args, **kwargs)
        
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        
        return wrapper


def sample_from_gaussian(mean: T, covariance: T, num_samples: int, epsilon: float = 1e-3):
    # mean.shape:       [1, dim_embed]
    # covariance.shape: [dim_embed, dim_embed]
    jitter = epsilon + torch.eye(covariance.shape[0], device=mean.device)     # for the non-positive-definite case
    mvn = MultivariateNormal(mean, covariance_matrix=covariance + jitter)
    
    return mvn.rsample((num_samples,))


def kl_divergence(p_mean: T, p_covariance: T, q_mean: T, q_covariance: T, epsilon=1e-3) -> T:
    assert p_mean.numel() == q_mean.numel()
    assert p_covariance.shape[0] == q_covariance.shape[0]
    
    d = p_covariance.shape[0]
    p_covariance = p_covariance.detach().clone()
    q_covariance = q_covariance.detach().clone()
    p_covariance = p_covariance + epsilon * torch.eye(d, device=p_covariance.device)
    q_covariance = q_covariance + epsilon * torch.eye(d, device=q_covariance.device)
    q_covariance_inverse = torch.pinverse(q_covariance, rcond=1e-3)      # q_covariance + epsilon
    ratio = q_covariance.logdet() - p_covariance.logdet()
    
    trace = torch.trace(q_covariance_inverse @ p_covariance)
    diff_mean = p_mean - q_mean
    mahalanobis_distance: T = diff_mean.unsqueeze(0) @ q_covariance_inverse @ diff_mean.unsqueeze(1)
    
    kl = 0.5 * (ratio - d + trace + mahalanobis_distance.squeeze())     # eq. (7) has a small mistake.
    
    return kl


def mirror_augmentation(x: T, dim: int = 2, reflection: bool = True):
    size = x.shape[dim]
    half_size = size // 2
    
    indices_source = [slice(None)] * x.dim()
    indices_dst = [slice(None)] * x.dim()
    
    indices_source[dim] = slice(0, half_size)
    indices_dst[dim] = slice(half_size, size)
    
    x_clone = x.clone().detach()
    
    if reflection:
        # With reflection
        x_clone[indices_dst] = torch.flip(x_clone[indices_source], dims=[dim])
    else:
        # Without reflection
        x_clone[indices_dst] = x_clone[indices_source]
    
    return x_clone


def augment_by_rotation(images: T, labels: T, num_classes: int):
    # We assume that these labels are a subset of labels from range [0, num_classes)
    assert labels.max() < num_classes
    assert images.dim() == 4
    images_list = []
    
    labels_list = []
    
    for k in range(4):
        images_rotated = torch.rot90(images, k=k, dims=(2, 3))
        images_list.append(images_rotated)
        labels_list.append(labels + k * num_classes)
    
    images = torch.stack(images_list, dim=1)
    images = einops.rearrange(images, 'b r c h w -> (b r) c h w')
    labels = torch.stack(labels_list, dim=1).view(-1)
    
    return images, labels


def remap_the_labels_from_zeros(labels_input: T):
    """Remaps the labels from zero to the max number of unique labels.
    """
    unique_labels_list = torch.unique(labels_input).tolist()
    
    labels: T = torch.zeros_like(labels_input)
    for i, c in enumerate(unique_labels_list):
        labels[labels_input == c] = i
    labels = labels.long()
    
    assert len(torch.unique(labels)) > 2
    
    return labels
