import os
import enum
import math
import warnings
from copy import deepcopy
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import sklearn.preprocessing
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from category_encoders import LeaveOneOutEncoder
from torch.utils.data import Dataset as TorchDataset

# Cell 6: exact port of src/data.py's preprocessing pipeline (Dataset dataclass, NaN policies,
# normalization, integer de-quantizer, categorical encoding, target scaling, Transformations).
# The dataclass is renamed Dataset -> DatasetSplit purely to avoid colliding with
# torch.utils.data.Dataset in this notebook's flat namespace; behavior is unchanged.

class TaskType(enum.Enum):
    BINCLASS = 'binclass'
    MULTICLASS = 'multiclass'
    REGRESSION = 'regression'
    def __str__(self):
        return self.value


def raise_unknown(unknown_what, unknown_value):
    raise ValueError(f'Unknown {unknown_what}: {unknown_value}')


CAT_MISSING_VALUE = 'nan'
CAT_RARE_VALUE = '__rare__'


class StandardScaler1d(StandardScaler):
    def partial_fit(self, X, *args, **kwargs):
        assert X.ndim == 1
        return super().partial_fit(X[:, None], *args, **kwargs)
    def transform(self, X, *args, **kwargs):
        assert X.ndim == 1
        return super().transform(X[:, None], *args, **kwargs).squeeze(1)
    def inverse_transform(self, X, *args, **kwargs):
        assert X.ndim == 1
        return super().inverse_transform(X[:, None], *args, **kwargs).squeeze(1)


def get_category_sizes(X):
    XT = X.T.cpu().tolist() if isinstance(X, torch.Tensor) else X.T.tolist()
    return [len(set(x)) for x in XT]


def get_categories(X_train_cat):
    return None if X_train_cat is None else [len(set(X_train_cat[:, i])) for i in range(X_train_cat.shape[1])]


@dataclass(frozen=False)
class DatasetSplit:
    X_num: Optional[dict]
    X_cat: Optional[dict]
    y: dict
    int_col_idx_wrt_num: list
    y_info: dict
    task_type: TaskType
    n_classes: Optional[int]


def num_process_nans(dataset, policy):
    assert dataset.X_num is not None
    nan_masks = {k: np.isnan(v) for k, v in dataset.X_num.items()}
    if not any(x.any() for x in nan_masks.values()):
        print('No NaNs in numerical features, skipping')
        return dataset
    assert policy is not None
    if policy == 'drop-rows':
        valid_masks = {k: ~v.any(1) for k, v in nan_masks.items()}
        assert valid_masks['test'].all(), 'Cannot drop test rows, since this will affect the final metrics.'
        new_data = {}
        for data_name in ['X_num', 'X_cat', 'y']:
            data_dict = getattr(dataset, data_name)
            if data_dict is not None:
                new_data[data_name] = {k: v[valid_masks[k]] for k, v in data_dict.items()}
        dataset = replace(dataset, **new_data)
    elif policy == 'mean':
        new_values = np.nanmean(dataset.X_num['train'], axis=0)
        X_num = deepcopy(dataset.X_num)
        for k, v in X_num.items():
            num_nan_indices = np.where(nan_masks[k])
            v[num_nan_indices] = np.take(new_values, num_nan_indices[1])
        dataset = replace(dataset, X_num=X_num)
    else:
        raise_unknown('policy', policy)
    return dataset


def normalize(X, normalization, seed, return_normalizer=False):
    X_train = X['train']
    if normalization == 'standard':
        normalizer = sklearn.preprocessing.StandardScaler()
    elif normalization == 'minmax':
        normalizer = sklearn.preprocessing.MinMaxScaler()
    elif normalization == 'quantile':
        normalizer = sklearn.preprocessing.QuantileTransformer(
            output_distribution='normal',
            n_quantiles=max(min(X['train'].shape[0] // 30, 1000), 10),
            subsample=int(1e9),
            random_state=seed,
        )
    else:
        raise_unknown('normalization', normalization)
    normalizer.fit(X_train)
    if return_normalizer:
        return {k: normalizer.transform(v) for k, v in X.items()}, normalizer
    return {k: normalizer.transform(v) for k, v in X.items()}


class dequantizer:
    def __init__(self, dequant_dist, int_col_idx_wrt_num, int_dequant_factor):
        self.dequant_dist = dequant_dist
        self.int_col_idx_wrt_num = int_col_idx_wrt_num
        self.int_dequant_factor = int_dequant_factor
    def transform(self, X):
        X_int = X[:, self.int_col_idx_wrt_num]
        if self.dequant_dist == 'uniform':
            X[:, self.int_col_idx_wrt_num] = X_int + np.random.uniform(size=X_int.shape) * self.int_dequant_factor
        elif self.dequant_dist == 'beta':
            X[:, self.int_col_idx_wrt_num] = X_int + np.random.beta(self.int_dequant_factor, self.int_dequant_factor, size=X_int.shape) - 0.5
        elif self.dequant_dist in ['round', 'none']:
            pass
        return X
    def inverse_transform(self, X):
        X_int = X[:, self.int_col_idx_wrt_num]
        if self.dequant_dist == 'uniform':
            X[:, self.int_col_idx_wrt_num] = np.floor(X_int)
        elif self.dequant_dist == 'beta':
            X[:, self.int_col_idx_wrt_num] = np.rint(X_int)
        elif self.dequant_dist == 'round':
            X[:, self.int_col_idx_wrt_num] = np.rint(X_int)
        elif self.dequant_dist == 'none':
            pass
        return X


def cat_process_nans(X, policy):
    assert X is not None
    nan_masks = {k: v == CAT_MISSING_VALUE for k, v in X.items()}
    if any(x.any() for x in nan_masks.values()):
        if policy is None:
            X_new = X
        elif policy == 'most_frequent':
            imputer = SimpleImputer(missing_values=CAT_MISSING_VALUE, strategy=policy)
            imputer.fit(X['train'])
            X_new = {k: imputer.transform(v) for k, v in X.items()}
        else:
            raise_unknown('categorical NaN policy', policy)
    else:
        assert policy is None
        X_new = X
    return X_new


def cat_drop_rare(X, min_frequency):
    assert 0.0 < min_frequency < 1.0
    min_count = round(len(X['train']) * min_frequency)
    X_new = {x: [] for x in X}
    for column_idx in range(X['train'].shape[1]):
        counter = Counter(X['train'][:, column_idx].tolist())
        popular_categories = {k for k, v in counter.items() if v >= min_count}
        for part in X_new:
            X_new[part].append([(x if x in popular_categories else CAT_RARE_VALUE) for x in X[part][:, column_idx].tolist()])
    return {k: np.array(v).T for k, v in X_new.items()}


def cat_encode(X, encoding, y_train, seed, return_encoder=False):
    if encoding != 'counter':
        y_train = None

    if encoding is None:
        unknown_value = np.iinfo('int64').max - 3
        oe = sklearn.preprocessing.OrdinalEncoder(
            handle_unknown='use_encoded_value', unknown_value=unknown_value, dtype='int64',
        ).fit(X['train'])
        encoder = make_pipeline(oe)
        encoder.fit(X['train'])
        X = {k: encoder.transform(v) for k, v in X.items()}
        max_values = X['train'].max(axis=0)
        for part in X.keys():
            if part == 'train':
                continue
            for column_idx in range(X[part].shape[1]):
                X[part][X[part][:, column_idx] == unknown_value, column_idx] = max_values[column_idx] + 1
        if return_encoder:
            return (X, False, encoder)
        return (X, False)

    elif encoding == 'one-hot':
        ohe = sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
        encoder = make_pipeline(ohe)
        encoder.fit(X['train'])
        X = {k: encoder.transform(v) for k, v in X.items()}

    elif encoding == 'counter':
        from category_encoders import LeaveOneOutEncoder
        assert y_train is not None and seed is not None
        loe = LeaveOneOutEncoder(sigma=0.1, random_state=seed, return_df=False)
        encoder.steps.append(('loe', loe))
        encoder.fit(X['train'], y_train)
        X = {k: encoder.transform(v).astype('float32') for k, v in X.items()}
        if not isinstance(X['train'], pd.DataFrame):
            X = {k: v.values for k, v in X.items()}
    else:
        raise_unknown('encoding', encoding)

    if return_encoder:
        return X, True, encoder
    return (X, True)


def build_target(y, policy, task_type):
    info_ = {'policy': policy}
    if policy is None:
        pass
    elif policy == 'default':
        if task_type == TaskType.REGRESSION:
            mean, std = float(y['train'].mean()), float(y['train'].std())
            y = {k: (v - mean) / std for k, v in y.items()}
            info_['mean'] = mean
            info_['std'] = std
    else:
        raise_unknown('policy', policy)
    return y, info_


@dataclass(frozen=True)
class Transformations:
    seed: int = 0
    normalization: Optional[str] = None
    num_nan_policy: Optional[str] = None
    cat_nan_policy: Optional[str] = None
    cat_min_frequency: Optional[float] = None
    cat_encoding: Optional[str] = None
    y_policy: Optional[str] = 'default'
    dequant_dist: Optional[str] = None
    int_dequant_factor: Optional[float] = 0.0


def transform_dataset(dataset, transformations, cache_dir=None):
    if dataset.X_num is not None:
        dataset = num_process_nans(dataset, transformations.num_nan_policy)

    num_transform = None
    int_transform = None
    cat_transform = None
    X_num = dataset.X_num

    int_col_idx_wrt_num = dataset.int_col_idx_wrt_num
    if X_num is not None and int_col_idx_wrt_num and transformations.dequant_dist is not None:
        int_transform = dequantizer(transformations.dequant_dist, int_col_idx_wrt_num, transformations.int_dequant_factor)
        X_num = {k: int_transform.transform(v) for k, v in X_num.items()}

    if X_num is not None and transformations.normalization is not None:
        has_num = all(x.shape[1] > 0 for x in dataset.X_num.values())
        if has_num:
            X_num, num_transform = normalize(X_num, transformations.normalization, transformations.seed, return_normalizer=True)

    if dataset.X_cat is None:
        X_cat = None
    else:
        has_cat = all(x.shape[1] > 0 for x in dataset.X_cat.values())
        if not has_cat:
            X_cat = dataset.X_cat
            for split in X_cat.keys():
                X_cat[split] = X_cat[split].astype(np.int64)
        else:
            X_cat = cat_process_nans(dataset.X_cat, transformations.cat_nan_policy)
            if transformations.cat_min_frequency is not None:
                X_cat = cat_drop_rare(X_cat, transformations.cat_min_frequency)
            X_cat, is_num, cat_transform = cat_encode(
                X_cat, transformations.cat_encoding, dataset.y['train'], transformations.seed, return_encoder=True
            )
            if is_num:
                X_num = X_cat if X_num is None else {x: np.hstack([X_num[x], X_cat[x]]) for x in X_num}
                X_cat = None

    y, y_info = build_target(dataset.y, transformations.y_policy, dataset.task_type)

    dataset = replace(dataset, X_num=X_num, X_cat=X_cat, y=y, y_info=y_info)
    dataset.num_transform = num_transform
    dataset.int_transform = int_transform
    dataset.cat_transform = cat_transform
    return dataset


def read_pure_data(path, split='train'):
    y = np.load(os.path.join(path, f'y_{split}.npy'), allow_pickle=True)
    X_num = None
    X_cat = None
    if os.path.exists(os.path.join(path, f'X_num_{split}.npy')):
        X_num = np.load(os.path.join(path, f'X_num_{split}.npy'), allow_pickle=True)
    if os.path.exists(os.path.join(path, f'X_cat_{split}.npy')):
        X_cat = np.load(os.path.join(path, f'X_cat_{split}.npy'), allow_pickle=True)
    return X_num, X_cat, y


# Cell 7: exact port of utils_train.py.
#
# RESTORED: the previous pass of this notebook only ported the classification branch of
# make_dataset() (target column concatenated into X_cat). The original also has a *regression*
# branch (target concatenated into X_num instead) that's exercised by the 'beijing' and 'news'
# datasets. Both branches are ported here now, matching utils_train.py::make_dataset exactly.

def concat_y_to_X(X, y):
    if X is None:
        return y.reshape(-1, 1)
    return np.concatenate([y.reshape(-1, 1), X], axis=1)


def make_dataset(data_path, T, task_type, concat=True, y_only=False):
    import json
    info_path = os.path.join(data_path, 'info.json')
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            info = json.load(f)
    else:
        info = {}

    X_cat = {} if os.path.exists(os.path.join(data_path, 'X_cat_train.npy')) else None
    X_num = {} if os.path.exists(os.path.join(data_path, 'X_num_train.npy')) else None
    y = {} if os.path.exists(os.path.join(data_path, 'y_train.npy')) else None

    if task_type == 'binclass' or task_type == 'multiclass':
        # classification: y is concatenated into X_cat
        for split in ['train', 'test']:
            X_num_t, X_cat_t, y_t = read_pure_data(data_path, split)
            if y_only:
                X_num_t = X_num_t[:, :0]
                X_cat_t = X_cat_t[:, :0]
            if X_num is not None:
                X_num[split] = X_num_t
            if X_cat is not None:
                if concat:
                    X_cat_t = concat_y_to_X(X_cat_t, y_t)
                X_cat[split] = X_cat_t
            if y is not None:
                y[split] = y_t
    else:
        # regression: y is concatenated into X_num instead
        for split in ['train', 'test']:
            X_num_t, X_cat_t, y_t = read_pure_data(data_path, split)
            if y_only:
                X_num_t = X_num_t[:, :0]
                X_cat_t = X_cat_t[:, :0]
            if X_num is not None:
                if concat:
                    X_num_t = concat_y_to_X(X_num_t, y_t)
                X_num[split] = X_num_t
            if X_cat is not None:
                X_cat[split] = X_cat_t
            if y is not None:
                y[split] = y_t

    int_col_idx_wrt_num = [] if y_only else info.get('int_col_idx_wrt_num', [])
    D = DatasetSplit(
        X_num, X_cat, y, int_col_idx_wrt_num, y_info={},
        task_type=TaskType(task_type), n_classes=info.get('n_classes'),
    )
    return transform_dataset(D, T, None)


def preprocess(dataset_path, y_only=False, dequant_dist='none', int_dequant_factor=0.0, task_type='binclass'):
    T = Transformations(
        normalization='quantile', num_nan_policy='mean', cat_nan_policy=None,
        cat_min_frequency=None, cat_encoding=None, y_policy='default',
        dequant_dist=dequant_dist, int_dequant_factor=int_dequant_factor,
    )
    dataset = make_dataset(dataset_path, T, task_type=task_type, concat=True, y_only=y_only)

    X_num, X_cat = dataset.X_num, dataset.X_cat
    X_train_num, X_test_num = X_num['train'], X_num['test']
    X_train_cat, X_test_cat = X_cat['train'], X_cat['test']

    categories = get_categories(X_train_cat)
    d_numerical = X_train_num.shape[1]

    num_inverse = dataset.num_transform.inverse_transform if dataset.num_transform is not None else (lambda x: x)
    int_inverse = dataset.int_transform.inverse_transform if dataset.int_transform is not None else (lambda x: x)
    cat_inverse = dataset.cat_transform.inverse_transform if dataset.cat_transform is not None else (lambda x: x)

    return (X_train_num, X_test_num), (X_train_cat, X_test_cat), categories, d_numerical, num_inverse, int_inverse, cat_inverse


class TabDiffDataset(TorchDataset):
    def __init__(self, dataname, data_dir, info, isTrain=True, y_only=False, dequant_dist='none', int_dequant_factor=0.0):
        self.dataname = dataname
        self.data_dir = data_dir
        self.info = info
        self.isTrain = isTrain

        X_num, X_cat, categories, d_numerical, num_inverse, int_inverse, cat_inverse = preprocess(
            data_dir, y_only, dequant_dist, int_dequant_factor, task_type=info['task_type']
        )
        categories = np.array(categories)

        X_train_num, X_test_num = X_num
        X_train_cat, X_test_cat = X_cat
        X_train_num, X_test_num = torch.tensor(X_train_num).float(), torch.tensor(X_test_num).float()
        X_train_cat, X_test_cat = torch.tensor(X_train_cat), torch.tensor(X_test_cat)

        self.X = torch.cat((X_train_num, X_train_cat), dim=1) if isTrain else torch.cat((X_test_num, X_test_cat), dim=1)
        self.num_inverse = num_inverse
        self.int_inverse = int_inverse
        self.cat_inverse = cat_inverse
        self.d_numerical = d_numerical
        self.categories = categories

    def __getitem__(self, index):
        return self.X[index]

    def __len__(self):
        return self.X.shape[0]


def update_ema(target_params, source_params, rate=0.999):
    for target, source in zip(target_params, source_params):
        target.detach().mul_(rate).add_(source.detach(), alpha=1 - rate)
Dataset = DatasetSplit
