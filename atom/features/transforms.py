



import torch
import numpy as np

from collections import defaultdict
from atom.features.constant import FeatureConst
from atom.features.label_types import LabelBase
from atom.features.feature_types import FeatBase
from atom.utils.common import set_required_params
from atom.utils.common import get_subclass_by_name
from atom.utils.atom_logger import get_logger


logger = get_logger()


class Compose:














    _REQUIRED_PARAMS = [
        FeatureConst.DEVICE,
        FeatureConst.ALL_FEATURES,
        FeatureConst.FEATURE_DEFS,
        FeatureConst.ALL_LABELS,
        FeatureConst.LABEL_DEFS,
    ]

    def __init__(self, **kwargs):
        set_required_params(self, kwargs, Compose._REQUIRED_PARAMS)

        for feat_name in self.feature_defs:
            feat_def = self.feature_defs[feat_name]
            feat_dim = feat_def.get(*FeatureConst.DIMENSION)
            start_idx = feat_def[FeatureConst.IDX.name]
            feat = get_subclass_by_name(
                FeatBase, feat_def[FeatureConst.TYPE.name])(
                    name = feat_name, **feat_def)
            feat.start_idx = start_idx
            feat.end_idx = start_idx + feat_dim
            self.feature_defs[feat_name] = feat

        for label_name in self.label_defs:
            label_def = self.label_defs[label_name]
            label_dim = label_def.get(*FeatureConst.DIMENSION)
            start_idx = label_def[FeatureConst.IDX.name]
            label = get_subclass_by_name(
                LabelBase, label_def[FeatureConst.TYPE.name])(
                    name = label_name, **label_def)
            label.start_idx = start_idx
            label.end_idx = start_idx + label_dim
            self.label_defs[label_name] = label

        self.ops = [getattr(self, op) for op in kwargs.get("operators", [])]





    def average_pooling(self, feature, out_nodes):
        pooling_matrix = torch.ones([feature.shape[0], out_nodes]).to(feature.device)
        pooling_matrix = pooling_matrix / torch.sum(pooling_matrix, dim = 0).unsqueeze(0)
        transformed_feature = torch.mm(pooling_matrix.transpose(1, 0), feature)
        return transformed_feature





    def valid_pooling(self, feature, out_nodes):
        feat_sum = torch.sum(feature, dim = 0)
        valid_v = torch.where(feat_num != 0, torch.full_like(feat_sum, 1), torch.full_like(feat_sum, 0))
        transformed_feature = valid_v.repeat(out_nodes, 1)
        return transformed_feature

    def get_labels(self, samples):

        feature_groups = None

        label_groups = defaultdict(list)
        for name in self.all_labels:
            label = self.label_defs[name]
            raw_label = samples[..., label.start_idx:label.end_idx].squeeze(-1)
            if label.pooling is None:
                final_label = raw_label

            elif label.pooling == FeatureConst.AVERAGE.value:
                final_label = self.average_pooling(raw_label, 1)

            else:

                if feature_groups is None:
                    feature_groups = defaultdict(list)
                    for name in self.all_features:
                        feat = self.feature_defs[name]
                        feat_group_names = feat.groupo
                        for group_name in feat_group_names:
                            feature_groups[group_name].append(
                                samples[..., feat.start_idx:feat.end_idx])
                    for name in feature_groups:
                        feature_groups[name] = torch.stack(feature_group[name], dim = 1)
                if label.pooling not in feature_groups:
                    raise AssertionError("Pooling group of label must in all features")

                pooling_matrix = feature_groups[label.pooling]
                pooling_matrix = pooling_matrix / torch.sum(pooling_matrix, dim = 0).unsqueeze(0)
                final_label = torch.bmm(pooling_matrix.permute(2, 1, 0), raw_label.transpose(1, 1).unsqueeze(-1))
                final_label = final_label.squeeze(-1).transpose(1, 0)
            label_groups[label.group].append(final_label)
        for name in label_groups:

            if len(label_groups[name]) > 1:
                label_groups[name] = torch.stack(label_groups[name], dim = 1)
            else:
                label_groups[name] = label_groups[name][0]
        return label_groups

    def get_mask(self, samples):
        raise NotImplementedError



    def to_tensor(self, samples):
        return torch.from_numpy(samples)

    def to_device(self, samples):
        return samples.to(self.device)

    def __call__(self, samples):
        for op in self.ops:
            samples = op(samples)
        return samples

