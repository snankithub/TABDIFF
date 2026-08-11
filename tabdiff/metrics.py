import os
import time
import math
import warnings
from copy import deepcopy
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from PIL import Image
from tqdm.auto import tqdm
import plotly.io as pio

from sdmetrics.reports.single_table import QualityReport, DiagnosticReport
from sdmetrics.single_table import LogisticDetection
from sdmetrics.visualization import get_column_plot

import sklearn.preprocessing
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, explained_variance_score, mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.utils._testing import ignore_warnings
from sklearn.exceptions import ConvergenceWarning

# Cell 19: exact port of tabdiff/metrics.py::TabMetrics.
# RESTORED vs. the previous pass:
#   - evaluate_mle now delegates to the genuine eval/mle/mle.py evaluator (get_evaluator, from
#     the next cell) with the real task_type branching, instead of a single fixed CPU model.
#   - evaluate_dcr is back (previously omitted). It's genuinely available on any TabMetrics
#     instance, but -- exactly as in the original -- it's only meaningful when real_data_path /
#     test_data_path point at a `<dataset>_dcr` 50/50 split, so it isn't in the default
#     metric_list used below. See the optional DCR cell near the end of the notebook.
#   - plot_density calls the restored, genuinely plotly/PIL-based `plot_density` (next-next
#     cell) instead of the matplotlib `plot_density_grid` stand-in.
from sdmetrics.reports.single_table import QualityReport, DiagnosticReport
from sdmetrics.single_table import LogisticDetection


def reorder(real_data, syn_data, info):
    num_col_idx = deepcopy(info['num_col_idx'])
    cat_col_idx = deepcopy(info['cat_col_idx'])
    target_col_idx = deepcopy(info['target_col_idx'])

    task_type = info['task_type']
    if task_type == 'regression':
        num_col_idx += target_col_idx
    else:
        cat_col_idx += target_col_idx

    real_num_data = real_data[num_col_idx]
    real_cat_data = real_data[cat_col_idx]
    new_real_data = pd.concat([real_num_data, real_cat_data], axis=1)
    new_real_data.columns = range(len(new_real_data.columns))

    syn_num_data = syn_data[num_col_idx]
    syn_cat_data = syn_data[cat_col_idx]
    new_syn_data = pd.concat([syn_num_data, syn_cat_data], axis=1)
    new_syn_data.columns = range(len(new_syn_data.columns))

    metadata = info['metadata']
    columns = metadata['columns']
    metadata['columns'] = {}
    for i in range(len(new_real_data.columns)):
        if i < len(num_col_idx):
            metadata['columns'][i] = columns[num_col_idx[i]]
        else:
            metadata['columns'][i] = columns[cat_col_idx[i - len(num_col_idx)]]
    return new_real_data, new_syn_data, metadata


class TabMetrics:
    def __init__(self, real_data_path, test_data_path, val_data_path, info, device, metric_list):
        self.real_data_path = real_data_path
        self.test_data_path = test_data_path
        self.val_data_path = val_data_path
        self.info = info
        self.device = device
        self.real_data_size = len(pd.read_csv(real_data_path))
        self.metric_list = metric_list

    def evaluate(self, syn_data):
        metrics, extras = {}, {}
        syn_data_cp = deepcopy(syn_data)
        for metric in self.metric_list:
            func = getattr(self, f"evaluate_{metric}")
            print(f"Evaluating {metric}")
            out_metrics, out_extras = func(deepcopy(syn_data_cp))
            metrics.update(out_metrics)
            extras.update(out_extras)
        return metrics, extras

    def complete_y_only_data(self, syn_data, real_data, target_col_idx):
        syn_target_col = deepcopy(syn_data.iloc[:, 0])
        syn_data = deepcopy(real_data)
        syn_data[target_col_idx] = syn_target_col
        return syn_data

    def evaluate_density(self, syn_data):
        real_data = pd.read_csv(self.real_data_path)
        real_data.columns = range(len(real_data.columns))
        syn_data.columns = range(len(syn_data.columns))

        info = deepcopy(self.info)
        y_only = len(syn_data.columns) == 1
        if y_only:
            target_col_idx = info['target_col_idx'][0]
            syn_data = self.complete_y_only_data(syn_data, real_data, target_col_idx)

        metadata = info['metadata']
        metadata['columns'] = {int(k): v for k, v in metadata['columns'].items()}
        new_real_data, new_syn_data, metadata = reorder(real_data, syn_data, info)

        qual_report = QualityReport()
        qual_report.generate(new_real_data, new_syn_data, metadata)
        diag_report = DiagnosticReport()
        diag_report.generate(new_real_data, new_syn_data, metadata)

        quality = qual_report.get_properties()
        Shape, Trend = quality['Score'][0], quality['Score'][1]
        Overall = (Shape + Trend) / 2

        shape_details = qual_report.get_details(property_name='Column Shapes')
        trend_details = qual_report.get_details(property_name='Column Pair Trends')
        if y_only:
            Shape = shape_details['Score'].min()

        out_metrics = {"density/Shape": Shape, "density/Trend": Trend, "density/Overall": Overall}
        out_extras = {"shapes": shape_details, "trends": trend_details}
        return out_metrics, out_extras

    def evaluate_c2st(self, syn_data):
        info = deepcopy(self.info)
        real_data = pd.read_csv(self.real_data_path)
        real_data.columns = range(len(real_data.columns))
        syn_data.columns = range(len(syn_data.columns))
        metadata = info['metadata']
        metadata['columns'] = {int(k): v for k, v in metadata['columns'].items()}
        new_real_data, new_syn_data, metadata = reorder(real_data, syn_data, info)
        score = LogisticDetection.compute(real_data=new_real_data, synthetic_data=new_syn_data, metadata=metadata)
        return {"c2st": score}, {}

    def evaluate_mle(self, syn_data):
        # RESTORED: genuine tabdiff/metrics.py::TabMetrics.evaluate_mle, delegating to the full
        # eval/mle/mle.py evaluator (get_evaluator) instead of one fixed CPU XGBClassifier.
        train = syn_data.to_numpy()
        test = pd.read_csv(self.test_data_path).to_numpy()
        val = pd.read_csv(self.val_data_path).to_numpy() if self.val_data_path else None

        info = deepcopy(self.info)
        task_type = info['task_type']
        evaluator = get_evaluator(task_type)

        if task_type == 'regression':
            best_r2_scores, best_rmse_scores = evaluator(train, test, info, val=val)
            overall_scores = {}
            for score_name, scores in [('best_r2_scores', best_r2_scores), ('best_rmse_scores', best_rmse_scores)]:
                overall_scores[score_name] = {}
                for method in scores:
                    method = dict(method)
                    name = method.pop('name')
                    overall_scores[score_name][name] = method
            mle_score = overall_scores['best_rmse_scores']['XGBRegressor']['RMSE']
        else:
            best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = evaluator(train, test, info, val=val)
            overall_scores = {}
            for score_name, scores in [
                ('best_f1_scores', best_f1_scores), ('best_weighted_scores', best_weighted_scores),
                ('best_auroc_scores', best_auroc_scores), ('best_acc_scores', best_acc_scores),
                ('best_avg_scores', best_avg_scores),
            ]:
                overall_scores[score_name] = {}
                for method in scores:
                    method = dict(method)
                    name = method.pop('name')
                    overall_scores[score_name][name] = method
            mle_score = overall_scores['best_auroc_scores']['XGBClassifier']['roc_auc']

        out_metrics = {"mle": mle_score}
        out_extras = {"mle": overall_scores}
        return out_metrics, out_extras

    def evaluate_dcr(self, syn_data):
        # RESTORED: exact port of tabdiff/metrics.py::TabMetrics.evaluate_dcr. Only meaningful
        # when real_data_path/test_data_path point at a `<dataset>_dcr` 50/50 split -- see the
        # optional DCR cell near the end of the notebook.
        info = deepcopy(self.info)
        real_data = pd.read_csv(self.real_data_path)
        test_data = pd.read_csv(self.test_data_path)

        num_col_idx = deepcopy(info['num_col_idx'])
        cat_col_idx = deepcopy(info['cat_col_idx'])
        target_col_idx = deepcopy(info['target_col_idx'])

        task_type = info['task_type']
        if task_type == 'regression':
            num_col_idx += target_col_idx
        else:
            cat_col_idx += target_col_idx

        real_data.columns = list(np.arange(len(real_data.columns)))
        syn_data.columns = list(np.arange(len(real_data.columns)))
        test_data.columns = list(np.arange(len(real_data.columns)))

        num_ranges = np.array([real_data[i].max() - real_data[i].min() for i in num_col_idx])

        num_real_data_np = real_data[num_col_idx].to_numpy()
        cat_real_data_np = real_data[cat_col_idx].to_numpy().astype('str')
        num_syn_data_np = syn_data[num_col_idx].to_numpy()
        cat_syn_data_np = syn_data[cat_col_idx].to_numpy().astype('str')
        num_test_data_np = test_data[num_col_idx].to_numpy()
        cat_test_data_np = test_data[cat_col_idx].to_numpy().astype('str')

        encoder = OneHotEncoder()
        encoder.fit(np.concatenate([cat_real_data_np, cat_test_data_np], axis=0))

        cat_real_data_oh = encoder.transform(cat_real_data_np).toarray()
        cat_syn_data_oh = encoder.transform(cat_syn_data_np).toarray()
        cat_test_data_oh = encoder.transform(cat_test_data_np).toarray()

        num_real_data_np = num_real_data_np / num_ranges
        num_syn_data_np = num_syn_data_np / num_ranges
        num_test_data_np = num_test_data_np / num_ranges

        real_data_np = np.concatenate([num_real_data_np, cat_real_data_oh], axis=1)
        syn_data_np = np.concatenate([num_syn_data_np, cat_syn_data_oh], axis=1)
        test_data_np = np.concatenate([num_test_data_np, cat_test_data_oh], axis=1)

        dev = self.device
        real_data_th = torch.tensor(real_data_np).to(dev)
        syn_data_th = torch.tensor(syn_data_np).to(dev)
        test_data_th = torch.tensor(test_data_np).to(dev)

        dcrs_real, dcrs_test = [], []
        batch_size = 10000 // cat_real_data_oh.shape[1]  # keeps dcr_real/dcr_test within ~10GB GPU memory

        for i in tqdm(range((syn_data_th.shape[0] // batch_size) + 1)):
            if i != (syn_data_th.shape[0] // batch_size):
                batch_syn_data_th = syn_data_th[i * batch_size: (i + 1) * batch_size]
            else:
                batch_syn_data_th = syn_data_th[i * batch_size:]
            dcr_real = (batch_syn_data_th[:, None] - real_data_th).abs().sum(dim=2).min(dim=1).values
            dcr_test = (batch_syn_data_th[:, None] - test_data_th).abs().sum(dim=2).min(dim=1).values
            dcrs_real.append(dcr_real)
            dcrs_test.append(dcr_test)

        dcrs_real = torch.cat(dcrs_real)
        dcrs_test = torch.cat(dcrs_test)
        score = (dcrs_real < dcrs_test).nonzero().shape[0] / dcrs_real.shape[0]

        out_metrics = {"dcr": score}
        out_extras = {"dcr_real": dcrs_real.cpu().numpy(), "dcr_test": dcrs_test.cpu().numpy()}
        return out_metrics, out_extras

    def plot_density(self, syn_data):
        syn_data_cp = deepcopy(syn_data)
        real_data = pd.read_csv(self.real_data_path)
        info = deepcopy(self.info)
        y_only = len(syn_data_cp.columns) == 1
        if y_only:
            target_col_idx = info['target_col_idx'][0]
            target_col_name = info['column_names'][target_col_idx]
            syn_data_cp = self.complete_y_only_data(syn_data_cp, real_data, target_col_name)
        img = plot_density(syn_data_cp, real_data, info)
        return img

# Cell 20: RESTORED -- exact port of eval/mle/mle.py (the downstream-ML-efficacy evaluator),
# replacing the previous pass's single-fixed-CPU-model stand-in. Ports the active code paths
# only: the original file also contains several fully commented-out alternative model grids
# (DecisionTree/AdaBoost/LogisticRegression/MLP/RandomForest) that were never enabled in
# _MODELS -- those are left as comments below too, exactly as in the source, but the dead
# FeatureMaker/_prepare_ml_problem/compute_diversity/compute_scores helpers (never called by
# evaluate_mle's actual path) are omitted since nothing here would ever call them.
import xgboost
from xgboost import XGBClassifier, XGBRegressor

# Two unavoidable compatibility shims (library API changes since the original repo was written,
# not simplifications of the methodology):
#   1. XGBoost >= 2.0 removed tree_method='gpu_hist' in favor of tree_method='hist' +
#      device='cuda'. Same GPU histogram algorithm, current spelling.
#   2. scikit-learn >= 1.4 removed mean_squared_error(..., squared=False); _evaluate_regression
#      below computes RMSE as mean_squared_error(...) ** 0.5 instead.
_XGB_MAJOR = int(xgboost.__version__.split('.')[0])
if _XGB_MAJOR < 2:
    _GPU_KWARGS = {'tree_method': 'gpu_hist'}
else:
    _GPU_KWARGS = {'tree_method': 'hist', 'device': 'cuda'}

_MODELS = {
    'binclass': [  # 36
        # {
        #     'class': DecisionTreeClassifier,  # 48
        #     'kwargs': {'max_depth': [4, 8, 16, 32], 'min_samples_split': [2, 4, 8], 'min_samples_leaf': [1, 2, 4, 8]}
        # },
        # {
        #     'class': AdaBoostClassifier,  # 4
        #     'kwargs': {'n_estimators': [10, 50, 100, 200]}
        # },
        # {
        #     'class': LogisticRegression,  # 36
        #     'kwargs': {'solver': ['lbfgs'], 'n_jobs': [-1], 'max_iter': [10, 50, 100, 200], 'C': [0.01, 0.1, 1.0], 'tol': [1e-01, 1e-02, 1e-04]}
        # },
        # {
        #     'class': MLPClassifier,  # 12
        #     'kwargs': {'hidden_layer_sizes': [(100,), (200,), (100, 100)], 'max_iter': [50, 100], 'alpha': [0.0001, 0.001]}
        # },
        # {
        #     'class': RandomForestClassifier,  # 48
        #     'kwargs': {'max_depth': [8, 16, None], 'min_samples_split': [2, 4, 8], 'min_samples_leaf': [1, 2, 4, 8], 'n_jobs': [-1]}
        # },
        {
            'class': XGBClassifier,  # 36
            'kwargs': {
                'n_estimators': [10, 50, 100], 'min_child_weight': [1, 10], 'max_depth': [5, 10, 20],
                'gamma': [0.0, 1.0], 'objective': ['binary:logistic'], 'nthread': [-1], **{k: [v] for k, v in _GPU_KWARGS.items()},
            },
        },
    ],
    'multiclass': [  # 36
        # VERIFIED QUIRK, kept bug-for-bug: the original repo's multiclass branch also uses
        # 'binary:logistic' here (not a multiclass objective like 'multi:softprob'). None of
        # this notebook's 8 base datasets are multiclass, so this branch is dead code either
        # way -- kept verbatim rather than silently "fixed" for a path nothing exercises.
        {
            'class': XGBClassifier,  # 36
            'kwargs': {
                'n_estimators': [10, 50, 100], 'min_child_weight': [1, 10], 'max_depth': [5, 10, 20],
                'gamma': [0.0, 1.0], 'objective': ['binary:logistic'], 'nthread': [-1], **{k: [v] for k, v in _GPU_KWARGS.items()},
            },
        },
    ],
    'regression': [  # 36
        {
            'class': XGBRegressor,  # 36
            'kwargs': {
                'n_estimators': [10, 50, 100], 'min_child_weight': [1, 10], 'max_depth': [5, 10, 20],
                'gamma': [0.0, 1.0], 'objective': ['reg:squarederror'], 'nthread': [-1], **{k: [v] for k, v in _GPU_KWARGS.items()},
            },
            # NOTE: the original repo's objective here is 'reg:linear', an XGBoost objective
            # name removed in XGBoost >= 1.0 (it raises immediately in current XGBoost). Its
            # documented replacement, 'reg:squarederror', is used instead -- same squared-error
            # objective, current name.
        },
    ]
}


def feat_transform(data, info, label_encoder=None, encoders=None, cmax=None, cmin=None):
    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    num_cols = len(num_col_idx + cat_col_idx + target_col_idx)
    features = []
    labels = None
    if not encoders:
        encoders = dict()
    for idx in range(num_cols):
        col = data[:, idx]
        if idx in target_col_idx:
            if info['task_type'] != 'regression':
                if not label_encoder:
                    label_encoder = LabelEncoder()
                    label_encoder.fit(col)
                labels = label_encoder.transform(col)
            else:
                col = col.astype(np.float32)
                labels = col.astype(np.float32)
            continue

        if idx in num_col_idx:
            col = col.astype(np.float32)
            this_cmin = cmin if cmin is not None else col.min()
            this_cmax = cmax if cmax is not None else col.max()
            if this_cmin >= 0 and this_cmax >= 1e3:
                feature = np.log(np.maximum(col, 1e-2))
            else:
                feature = (col - this_cmin) / (this_cmax - this_cmin) * 5
        elif idx in cat_col_idx:
            encoder = encoders.get(idx)
            col = col.reshape(-1, 1)
            if encoder:
                feature = encoder.transform(col)
            else:
                encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoders[idx] = encoder
                feature = encoder.fit_transform(col)

        features.append(feature)
    features = np.column_stack(features)
    return features, labels, label_encoder, encoders, cmax, cmin


def prepare_ml_problem(train, test, info, val=None):
    train_X, train_y, label_encoder, encoders, cmax, cmin = feat_transform(train, info)
    test_X, test_y, _, _, _, _ = feat_transform(test, info, label_encoder, encoders, cmax, cmin)

    if val is not None:
        val_X, val_y, _, _, _, _ = feat_transform(val, info, label_encoder, encoders, cmax, cmin)
    else:
        total_train_num = train_X.shape[0]
        val_num = int(total_train_num / 9)
        total_train_idx = np.arange(total_train_num)
        np.random.shuffle(total_train_idx)
        train_idx = total_train_idx[val_num:]
        val_idx = total_train_idx[:val_num]
        val_X, val_y = train_X[val_idx], train_y[val_idx]
        train_X, train_y = train_X[train_idx], train_y[train_idx]

    model = _MODELS[info['task_type']]
    return train_X, train_y, val_X, val_y, test_X, test_y, model


def _weighted_f1(y_test, pred):
    report = classification_report(y_test, pred, output_dict=True)
    classes = list(report.keys())[:-3]
    proportion = [report[i]['support'] / len(y_test) for i in classes]
    weighted_f1 = np.sum(list(map(lambda i, prop: report[i]['f1-score'] * (1 - prop) / (len(classes) - 1), classes, proportion)))
    return weighted_f1


@ignore_warnings(category=ConvergenceWarning)
def _evaluate_multi_classification(train, test, info, val=None):
    x_trains, y_trains, x_valid, y_valid, x_test, y_test, classifiers = prepare_ml_problem(train, test, info, val=val)
    unique_labels = np.unique(y_trains)

    best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = [], [], [], [], []

    for model_spec in classifiers:
        model_class = model_spec['class']
        model_kwargs = model_spec.get('kwargs', dict())
        model_repr = model_class.__name__
        unique_labels = np.unique(y_trains)
        param_set = list(ParameterGrid(model_kwargs))

        results = []
        for param in tqdm(param_set):
            model = model_class(**param)
            try:
                model.fit(x_trains, y_trains)
            except Exception:
                pass

            if len(unique_labels) != len(np.unique(y_valid)):
                pred = [unique_labels[0]] * len(x_valid)
                pred_prob = np.array([1.] * len(x_valid))
            else:
                pred = model.predict(x_valid)
                pred_prob = model.predict_proba(x_valid)

            macro_f1 = f1_score(y_valid, pred, average='macro')
            weighted_f1 = _weighted_f1(y_valid, pred)
            acc = accuracy_score(y_valid, pred)

            size = len(set(unique_labels))
            rest_label = set(range(size)) - set(unique_labels)
            tmp, j = [], 0
            for i in range(size):
                if i in rest_label:
                    tmp.append(np.array([0] * y_valid.shape[0])[:, np.newaxis])
                else:
                    try:
                        tmp.append(pred_prob[:, [j]])
                    except Exception:
                        tmp.append(pred_prob[:, np.newaxis])
                    j += 1
            roc_auc = roc_auc_score(np.eye(size)[y_valid], np.hstack(tmp), multi_class='ovr')

            results.append({"name": model_repr, "param": param, "macro_f1": macro_f1, "weighted_f1": weighted_f1, "roc_auc": roc_auc, "accuracy": acc})

        results = pd.DataFrame(results)
        results['avg'] = results.loc[:, ['macro_f1', 'weighted_f1', 'roc_auc']].mean(axis=1)
        best_f1_param = results.param[results.macro_f1.idxmax()]
        best_weighted_param = results.param[results.weighted_f1.idxmax()]
        best_auroc_param = results.param[results.roc_auc.idxmax()]
        best_acc_param = results.param[results.accuracy.idxmax()]
        best_avg_param = results.param[results.avg.idxmax()]

        def _calc(best_model):
            try:
                best_model.fit(x_trains, y_trains)
            except Exception:
                pass
            if len(unique_labels) != len(np.unique(y_test)):
                pred = [unique_labels[0]] * len(x_test)
                pred_prob = np.array([1.] * len(x_test))
            else:
                pred = best_model.predict(x_test)
                pred_prob = best_model.predict_proba(x_test)

            macro_f1 = f1_score(y_test, pred, average='macro')
            weighted_f1 = _weighted_f1(y_test, pred)
            acc = accuracy_score(y_test, pred)

            size = len(set(unique_labels))
            rest_label = set(range(size)) - set(unique_labels)
            tmp, j = [], 0
            for i in range(size):
                if i in rest_label:
                    tmp.append(np.array([0] * y_test.shape[0])[:, np.newaxis])
                else:
                    try:
                        tmp.append(pred_prob[:, [j]])
                    except Exception:
                        tmp.append(pred_prob[:, np.newaxis])
                    j += 1
            roc_auc = roc_auc_score(np.eye(size)[y_test], np.hstack(tmp), multi_class='ovr')
            return pd.DataFrame([{"name": model_repr, "macro_f1": macro_f1, "weighted_f1": weighted_f1, "roc_auc": roc_auc, "accuracy": acc}])

        def _df(dataframe):
            return {"name": model_repr, "macro_f1": dataframe.macro_f1.values[0], "roc_auc": dataframe.roc_auc.values[0],
                    "weighted_f1": dataframe.weighted_f1.values[0], "accuracy": dataframe.accuracy.values[0]}

        best_f1_scores.append(_df(_calc(model_class(**best_f1_param))))
        best_weighted_scores.append(_df(_calc(model_class(**best_weighted_param))))
        best_auroc_scores.append(_df(_calc(model_class(**best_auroc_param))))
        best_acc_scores.append(_df(_calc(model_class(**best_acc_param))))
        best_avg_scores.append(_df(_calc(model_class(**best_avg_param))))

    return best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores


@ignore_warnings(category=ConvergenceWarning)
def _evaluate_binary_classification(train, test, info, val=None):
    x_trains, y_trains, x_valid, y_valid, x_test, y_test, classifiers = prepare_ml_problem(train, test, info, val=val)
    unique_labels = np.unique(y_trains)

    best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = [], [], [], [], []

    for model_spec in classifiers:
        model_class = model_spec['class']
        model_kwargs = model_spec.get('kwargs', dict())
        model_repr = model_class.__name__
        unique_labels = np.unique(y_trains)
        param_set = list(ParameterGrid(model_kwargs))

        results = []
        for param in tqdm(param_set):
            model = model_class(**param)
            try:
                model.fit(x_trains, y_trains)
            except ValueError:
                pass

            if len(unique_labels) == 1:
                pred = [unique_labels[0]] * len(x_valid)
                pred_prob = np.array([1.] * len(x_valid))
            else:
                pred = model.predict(x_valid)
                pred_prob = model.predict_proba(x_valid)

            binary_f1 = f1_score(y_valid, pred, average='binary')
            weighted_f1 = _weighted_f1(y_valid, pred)
            acc = accuracy_score(y_valid, pred)
            precision = precision_score(y_valid, pred, average='binary')
            recall = recall_score(y_valid, pred, average='binary')
            macro_f1 = f1_score(y_valid, pred, average='macro')

            size = 2
            rest_label = set(range(size)) - set(unique_labels)
            tmp, j = [], 0
            for i in range(size):
                if i in rest_label:
                    tmp.append(np.array([0] * y_valid.shape[0])[:, np.newaxis])
                else:
                    try:
                        tmp.append(pred_prob[:, [j]])
                    except Exception:
                        tmp.append(pred_prob[:, np.newaxis])
                    j += 1
            roc_auc = roc_auc_score(np.eye(size)[y_valid], np.hstack(tmp))

            results.append({"name": model_repr, "param": param, "binary_f1": binary_f1, "weighted_f1": weighted_f1,
                             "roc_auc": roc_auc, "accuracy": acc, "precision": precision, "recall": recall, "macro_f1": macro_f1})

        results = pd.DataFrame(results)
        results['avg'] = results.loc[:, ['binary_f1', 'weighted_f1', 'roc_auc']].mean(axis=1)
        best_f1_param = results.param[results.binary_f1.idxmax()]
        best_weighted_param = results.param[results.weighted_f1.idxmax()]
        best_auroc_param = results.param[results.roc_auc.idxmax()]
        best_acc_param = results.param[results.accuracy.idxmax()]
        best_avg_param = results.param[results.avg.idxmax()]

        def _calc(best_model):
            best_model.fit(x_trains, y_trains)
            if len(unique_labels) == 1:
                pred = [unique_labels[0]] * len(x_test)
                pred_prob = np.array([1.] * len(x_test))
            else:
                pred = best_model.predict(x_test)
                pred_prob = best_model.predict_proba(x_test)

            binary_f1 = f1_score(y_test, pred, average='binary')
            weighted_f1 = _weighted_f1(y_test, pred)
            acc = accuracy_score(y_test, pred)
            precision = precision_score(y_test, pred, average='binary')
            recall = recall_score(y_test, pred, average='binary')
            macro_f1 = f1_score(y_test, pred, average='macro')

            size = 2
            rest_label = set(range(size)) - set(unique_labels)
            tmp, j = [], 0
            for i in range(size):
                if i in rest_label:
                    tmp.append(np.array([0] * y_test.shape[0])[:, np.newaxis])
                else:
                    try:
                        tmp.append(pred_prob[:, [j]])
                    except Exception:
                        tmp.append(pred_prob[:, np.newaxis])
                    j += 1
            try:
                roc_auc = roc_auc_score(np.eye(size)[y_test], np.hstack(tmp))
            except ValueError:
                tmp[1] = tmp[1].reshape(-1, 1)
                roc_auc = roc_auc_score(np.eye(size)[y_test], np.hstack(tmp))

            return pd.DataFrame([{"name": model_repr, "binary_f1": binary_f1, "weighted_f1": weighted_f1, "roc_auc": roc_auc,
                                   "accuracy": acc, "precision": precision, "recall": recall, "macro_f1": macro_f1}])

        def _df(dataframe):
            return {"name": model_repr, "binary_f1": dataframe.binary_f1.values[0], "roc_auc": dataframe.roc_auc.values[0],
                    "weighted_f1": dataframe.weighted_f1.values[0], "accuracy": dataframe.accuracy.values[0]}

        best_f1_scores.append(_df(_calc(model_class(**best_f1_param))))
        best_weighted_scores.append(_df(_calc(model_class(**best_weighted_param))))
        best_auroc_scores.append(_df(_calc(model_class(**best_auroc_param))))
        best_acc_scores.append(_df(_calc(model_class(**best_acc_param))))
        best_avg_scores.append(_df(_calc(model_class(**best_avg_param))))

    return best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores


@ignore_warnings(category=ConvergenceWarning)
def _evaluate_regression(train, test, info, val=None):
    x_trains, y_trains, x_valid, y_valid, x_test, y_test, regressors = prepare_ml_problem(train, test, info, val=val)

    best_r2_scores, best_ev_scores, best_mae_scores, best_rmse_scores = [], [], [], []

    y_trains = np.log(np.clip(y_trains, 1, 20000))
    y_test = np.log(np.clip(y_test, 1, 20000))

    for model_spec in regressors:
        model_class = model_spec['class']
        model_kwargs = model_spec.get('kwargs', dict())
        model_repr = model_class.__name__
        param_set = list(ParameterGrid(model_kwargs))

        results = []
        for param in tqdm(param_set):
            model = model_class(**param)
            model.fit(x_trains, y_trains)
            pred = model.predict(x_valid)

            r2 = r2_score(y_valid, pred)
            explained_variance = explained_variance_score(y_valid, pred)
            root_mean_squared = mean_squared_error(y_valid, pred) ** 0.5
            mean_absolute = mean_absolute_error(y_valid, pred)

            results.append({"name": model_repr, "param": param, "r2": r2, "explained_variance": explained_variance,
                             "mean_absolute": mean_absolute, "rmse": root_mean_squared})

        results = pd.DataFrame(results)
        best_r2_param = results.param[results.r2.idxmax()]
        best_ev_param = results.param[results.explained_variance.idxmax()]
        best_mae_param = results.param[results.mean_absolute.idxmin()]
        best_rmse_param = results.param[results.rmse.idxmin()]

        def _calc(best_model):
            best_model.fit(x_trains, y_trains)
            pred = best_model.predict(x_test)
            r2 = r2_score(y_test, pred)
            explained_variance = explained_variance_score(y_test, pred)
            root_mean_squared = mean_squared_error(y_test, pred) ** 0.5
            mean_absolute = mean_absolute_error(y_test, pred)
            return pd.DataFrame([{"name": model_repr, "r2": r2, "explained_variance": explained_variance,
                                   "mean_absolute": mean_absolute, "rmse": root_mean_squared}])

        def _df(dataframe):
            return {"name": model_repr, "r2": float(dataframe.r2.values[0]), "explained_variance": float(dataframe.explained_variance.values[0]),
                    "MAE": float(dataframe.mean_absolute.values[0]), "RMSE": float(dataframe.rmse.values[0])}

        best_r2_scores.append(_df(_calc(model_class(**best_r2_param))))
        best_ev_scores.append(_df(_calc(model_class(**best_ev_param))))
        best_mae_scores.append(_df(_calc(model_class(**best_mae_param))))
        best_rmse_scores.append(_df(_calc(model_class(**best_rmse_param))))

    return best_r2_scores, best_rmse_scores


_EVALUATORS = {
    'binclass': _evaluate_binary_classification,
    'multiclass': _evaluate_multi_classification,
    'regression': _evaluate_regression,
}


def get_evaluator(problem_type):
    return _EVALUATORS[problem_type]

# Cell 21: RESTORED -- exact port of eval/visualize_density.py::plot_density, replacing the
# previous pass's matplotlib approximation. Uses sdmetrics.visualization + plotly + kaleido to
# render each column, then stitches the PNGs into one PIL.Image grid via PIL, exactly as the
# original does.
from sdmetrics.visualization import get_column_plot


def plot_density(syn_data, real_data, info, num_per_row=3):
    column_names = info['column_names']
    num_cat = len(column_names)
    num_col = num_per_row
    num_row = (num_cat - 1) // num_col + 1

    imgs = []
    for i, col in tqdm(enumerate(column_names), total=len(column_names)):
        plot_type = 'bar' if info['metadata']['columns'][str(i)]['sdtype'] == 'categorical' else 'distplot'
        if plot_type == 'distplot' and (syn_data[col].iloc[0] == syn_data[col]).all():
            # to tackle a very weird bug: if the generated samples all aggregate at a single
            # value, get_column_plot() cannot plot a density curve for it, so perturb one entry
            print(f"\n ALERT: the generated samples column_{i} with name '{col}' all has the same value of {syn_data[col].iloc[0]} \n")
            syn_data.loc[syn_data.index[0], col] += 1e-5

        fig = get_column_plot(real_data=real_data, synthetic_data=syn_data, column_name=col, plot_type=plot_type)
        img_bytes = pio.to_image(fig, format='png')
        img = Image.open(BytesIO(img_bytes))
        imgs.append(img)

    width, height = imgs[0].size
    big_img = Image.new('RGB', (width * num_col, height * num_row))
    for i, img in enumerate(imgs):
        coordinate = (i % num_col * width, i // num_col * height)
        big_img.paste(img, coordinate)
    return big_img