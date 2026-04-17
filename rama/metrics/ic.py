from .base import BaseMetric
import math
import torch
from rama.utils.stats import fillnf, zscore, distzscore, diststdmean, distmean
from rama.utils import distributed as dist_utils

class ICMetric(BaseMetric):
    def __init__(self, label):
        self.label = zscore(label)

    def __call__(self, pred):
        score = torch.mean(self.label * zscore(pred))
#        score = torch.mean(self.label * pred)
        score = fillnf(score, 0)
        return abs(score).item()
#        return score.item()


class DistICMetric(BaseMetric):
    def __init__(self, label):
        self.label = distzscore(label)

    def __call__(self, pred):
        score = torch.mean(self.label * distzscore(pred))
        score = fillnf(score, 0)
        score = dist_utils.all_reduce(score)
        return abs(score).item() / float(dist_utils.get_world_size())


class DistICTopHalfMetric(BaseMetric):
    def __init__(self, label):
        self.label = distzscore(label)

    def __call__(self, pred):
        pred = distzscore(pred)
        scores = self.label * pred
        ic = distmean(scores).item()
        if ic < 0:
            ic = -ic
            pred = -pred
            scores = -scores
        mask = (pred >= torch.median(pred))
        ic_plus = distmean(scores[mask]).item()
        return ic, ic_plus


class DistICMagiMetric(BaseMetric):
    def __init__(self, label):
        self.label = distzscore(label)

    def __call__(self, pred):
        pred = distzscore(pred)
        scores = self.label * pred
        ic = distmean(scores).item()
        if ic < 0:
            ic = -ic
            pred = -pred
            scores = -scores
        mask = (pred >= torch.median(pred))
        ic_plus = (distmean(scores[mask]) * (torch.count_nonzero(mask) / len(mask))).items()
        return ic, ic_plus


class DistICBalanceMetric(BaseMetric):
    def __init__(self, label):
        self.label = distzscore(label)

    def __call__(self, pred):
        pred = distzscore(pred)
        scores = self.label * pred
        pred_median = torch.median(pred)
        mask_pos = (pred >= pred_median)
        ic_pos = distmean(scores[mask_pos]).item()
        mask_neg = (pred <= pred_median)
        ic_neg = distmean(scores[mask_pos]).item()
        if not ic_pos * ic_neg > 0:
            return (-math.inf, -math.inf)
        else:
            return math.log(abs(ic_pos)), math.log(abs(ic_neg))


class DistICStdMetric(BaseMetric):
    def __init__(self, label, key):
        self.label = distzscore(label)
        self.key, self.idx = torch.sort(key, stable = True)

    def __call__(self, pred):
        scores = fillnf(self.label * distzscore(pred), 0)
        scores = reduce_mean(scores[self.idx].contiguous(), self.key)
        std, mean = diststdmean(scores)
        return abs(mean).item(), std.item()


class RiskMetric(BaseMetric):
    def __init__(self, label, eval_label):
        self.label = distzscore(label)
        self.eval_label = distzscore(eval_label)

    def __call__(self, pred, eval_pred):
        ic = distmean(self.label * distzscore(pred))
        eval_ic = distmean(self.eval_label * distzscore(eval_pred))
        return (ic * (2 * eval_ic - ic)).item()


class RiskTopHaflMetric(BaseMetric):
    def __init__(self, label, eval_label):
        self.label = distzscore(label)
        self.eval_label = distzscore(eval_label)

    def __call__(self, pred, eval_pred):
        ic = distmean(self.label * distzscore(pred))
        eval_ic = distmean(self.eval_pred) * ic
        mask = torch.where(eval_pred >= torch.median(eval_pred), 2.0, 1.0)
        contrib = self.eval_label ** 2. - (self.eval_label - eval_pred) ** 2
        return distmean((contrib * mask).sum() / mask.sum())


def _rank(x):
    """Convert values to ranks (0-based, tie-breaking by order). Spearman = Pearson(rank(x), rank(y))."""
    return torch.argsort(torch.argsort(x)).float()


class RankICMetric(BaseMetric):
    """Rank IC (Spearman correlation): Pearson correlation of ranks. More robust to outliers than IC."""

    def __init__(self, label):
        self.label = label

    def __call__(self, pred):
        pred_rank = _rank(pred)
        label_rank = _rank(self.label)
        score = torch.mean(zscore(pred_rank) * zscore(label_rank))
        score = fillnf(score, 0)
        return abs(score).item()


class DistRankICMetric(BaseMetric):
    """Distributed Rank IC (Spearman correlation) for multi-GPU training.
    Uses all_gather_object to gather pred/label from all devices for global ranks."""

    def __init__(self, label):
        self.label = label

    def __call__(self, pred):
        if dist_utils.is_distributed():
            pair_list = dist_utils.all_gather_object((pred.cpu(), self.label.cpu()))
            pred_full = torch.cat([t[0].flatten() for t in pair_list if t[0].numel() > 0])
            label_full = torch.cat([t[1].flatten() for t in pair_list if t[1].numel() > 0])
            n = min(pred_full.numel(), label_full.numel())
            pred_full, label_full = pred_full[:n], label_full[:n]
            pred_rank = _rank(pred_full)
            label_rank = _rank(label_full)
            score = torch.mean(zscore(pred_rank) * zscore(label_rank))
            score = fillnf(score, 0)
            return abs(score).item()
        else:
            pred_rank = _rank(pred)
            label_rank = _rank(self.label)
            score = torch.mean(zscore(pred_rank) * zscore(label_rank))
            score = fillnf(score, 0)
            return abs(score).item()


def _compute_ic(pred, label):
    """单 target 的 IC (Pearson)，返回 abs(IC)."""
    return abs(torch.mean(zscore(label) * zscore(pred)).nan_to_num(0).item())


def _compute_rank_ic(pred, label):
    """单 target 的 Rank IC (Spearman)，返回 abs(IC)."""
    pred_rank = _rank(pred)
    label_rank = _rank(label)
    return abs(torch.mean(zscore(pred_rank) * zscore(label_rank)).nan_to_num(0).item())


class WeightedICMetric(BaseMetric):
    """多 target 加权 IC：对每个 target 分别计算 IC，再按权重加权，用于选择加权 IC 最高的 expr。
    支持 get_per_target_scores(pred) 返回各 target 的 IC 用于日志打印。"""

    def __init__(self, labels, weights, target_names=None):
        self.labels = [zscore(l) for l in labels]
        self.weights = list(weights)
        self.target_names = target_names or [f"target_{i}" for i in range(len(labels))]

    def __call__(self, pred):
        pred_z = zscore(pred)
        weighted_ic = 0.0
        for w, label in zip(self.weights, self.labels):
            ic = torch.mean(label * pred_z).nan_to_num(0).item()
            weighted_ic += w * abs(ic)
        return weighted_ic

    def get_per_target_scores(self, pred):
        """返回各 target 的 IC 列表，用于日志分开打印。"""
        pred_z = zscore(pred)
        return [
            (name, abs(torch.mean(label * pred_z).nan_to_num(0).item()))
            for name, label in zip(self.target_names, self.labels)
        ]


class WeightedRankICMetric(BaseMetric):
    """多 target 加权 Rank IC：对每个 target 分别计算 Rank IC，再按权重加权。"""

    def __init__(self, labels, weights, target_names=None):
        self.labels = labels  # RankIC 不预先 zscore
        self.weights = list(weights)
        self.target_names = target_names or [f"target_{i}" for i in range(len(labels))]

    def __call__(self, pred):
        weighted_ic = 0.0
        for w, label in zip(self.weights, self.labels):
            ic = _compute_rank_ic(pred, label)
            weighted_ic += w * ic
        return weighted_ic

    def get_per_target_scores(self, pred):
        """返回各 target 的 Rank IC 列表，用于日志分开打印。"""
        return [
            (name, _compute_rank_ic(pred, label))
            for name, label in zip(self.target_names, self.labels)
        ]


